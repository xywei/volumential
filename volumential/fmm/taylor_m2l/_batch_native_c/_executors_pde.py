# SPDX-License-Identifier: MIT
"""Batched PDE-conforming List-1 executors backed by :class:`~loopty.StageBundle`."""

from __future__ import annotations

from functools import lru_cache
from typing import Any

import numpy as np
from loopty import Rows

from volumential._runtime.native_c_backend import (
    keep_pool,
    packed,
    per_box_rescale_native_c,
    temporary_for,
    tensor_contract_nd_native_c,
    zero_array_native_c,
)
from volumential.fmm.taylor_m2l._batch_native_c._bundle import (
    _b_pack_bundle,
    _b_pde_bundle,
    _is_tiled_k,
)


def _tile_k_for(n_rhs: int) -> int | None:
    return int(n_rhs) if _is_tiled_k(n_rhs) else None


def _run_parity_matvec_batch_native_c(
    x: np.ndarray,
    pmat: Any,
    out: np.ndarray,
    *,
    src_idx: np.ndarray,
    dst_idx: np.ndarray,
    box_scale: np.ndarray | None = None,
    accumulate: bool = False,
    queue: Any = None,
) -> np.ndarray:
    """Apply parity-sparse matrix across ``K`` simultaneous RHSs in Native-C."""
    from volumential.fmm.pde_conforming._native_c import (
        _mirror_parity_mat,
        _ParityMatHost,
    )

    pm = (
        pmat if isinstance(pmat, _ParityMatHost) else _mirror_parity_mat(queue, pmat)
    )
    if src_idx.size == 0 or out.size == 0:
        return out
    x_arr = np.ascontiguousarray(x)
    s_idx = np.ascontiguousarray(src_idx, dtype=np.int32)
    d_idx = np.ascontiguousarray(dst_idx, dtype=np.int32)
    val_dt = np.dtype(pm.mat_vals.dtype)
    out_dt = np.dtype(out.dtype)
    tk = _tile_k_for(int(out.shape[2]))
    mv_rows = Rows(pm.mat_vals, offsets=pm.row_starts)
    ci_rows = Rows(pm.col_idx, offsets=pm.row_starts)
    bundle = _b_pde_bundle(val_dt.str, out_dt.str, tk)
    if box_scale is not None:
        knl = bundle["parity_bscale"]
        knl(
            x=x_arr,
            mat_vals=mv_rows,
            col_idx=ci_rows,
            src_idx=s_idx,
            dst_idx=d_idx,
            box_scale=np.ascontiguousarray(box_scale, dtype=val_dt),
            out=out,
        )
    else:
        knl = bundle["parity_acc" if accumulate else "parity_ow"]
        knl(
            x=x_arr,
            mat_vals=mv_rows,
            col_idx=ci_rows,
            src_idx=s_idx,
            dst_idx=d_idx,
            out=out,
        )
    return out


def encode_pde_src_modes_batch_native_c(
    pde_engine: Any,
    values_batch_tree: np.ndarray,
    *,
    is_weighted: bool,
) -> tuple[np.ndarray, np.ndarray]:
    """Encode ``(n_pts, K)`` densities into ``(n_act, n_src_raw/n_src, K)``."""
    from volumential._runtime.native_c_backend import per_box_unscale_native_c

    pde_engine._ensure_native_c_host_state()
    n_act = int(pde_engine.plan.n_active_boxes)
    n_rhs = int(values_batch_tree.shape[1])
    dt = np.dtype(pde_engine.dtype)
    pack_b = _b_pack_bundle(dt.str)
    vals_arr = np.ascontiguousarray(values_batch_tree, dtype=dt)

    f_k_act = pde_engine._nc_scratch.get(
        "b_f_k_act", (n_rhs, n_act, pde_engine.n_q), dt
    )
    pack_b["gather_k_major"](
        src_weights=vals_arr,
        box_gidx=pde_engine._box_gidx_c_host,
        f_k_act=f_k_act,
    )
    if pde_engine._use_fp16_storage and n_act > 0:
        f_flat2 = packed(f_k_act.reshape(n_rhs * n_act, pde_engine.n_q), np.float32)
        bits_f, sc_f = per_box_rescale_native_c(f_flat2, temporary=True)
        f_k_act = per_box_unscale_native_c(
            bits_f,
            sc_f,
            out=temporary_for("decoded", f_flat2, f_flat2.shape, np.float32),
        ).reshape(n_rhs, n_act, pde_engine.n_q)
    f_nd = f_k_act.reshape(n_rhs * n_act, *((pde_engine.q,) * pde_engine.dim))
    cheb_nd = tensor_contract_nd_native_c(
        f_nd,
        (
            pde_engine._nc_c1d_weighted_host
            if is_weighted
            else pde_engine._nc_c1d_host
        ),
        empty=lambda axis, *spec: pde_engine._nc_scratch.get(f"b_{axis}", *spec),
    )
    cheb_k = cheb_nd.reshape(n_rhs, n_act, pde_engine.n_q)
    src_raw = pde_engine._nc_scratch.get(
        "b_src_raw", (n_act, pde_engine.n_src_raw, n_rhs), dt
    )
    if is_weighted:
        pack_b["extract_scaled"](
            cheb_k=cheb_k,
            mode_flat_idx=pde_engine._nc_mode_flat_idx_host,
            box_scale=pde_engine._nc_act_inv_vol_dt_host,
            src_raw=src_raw,
        )
    else:
        pack_b["extract_plain"](
            cheb_k=cheb_k,
            mode_flat_idx=pde_engine._nc_mode_flat_idx_host,
            src_raw=src_raw,
        )
    if pde_engine._p_act_parity is None:
        return src_raw, src_raw
    src_act = pde_engine._nc_scratch.get(
        "b_src_act", (n_act, pde_engine.n_src, n_rhs), dt
    )
    br = pde_engine._get_box_range_host(n_act)
    _run_parity_matvec_batch_native_c(
        src_raw,
        pde_engine._p_act_parity,
        src_act,
        src_idx=br,
        dst_idx=br,
        accumulate=False,
        queue=pde_engine.wrangler.queue,
    )
    return src_raw, src_act


def decode_pde_u_h_batch_native_c(
    pde_engine: Any,
    u_h_batch: np.ndarray,
    pot_batch: np.ndarray,
    *,
    accumulate: bool,
    extra_tail_by_lev: dict[
        int, tuple[np.ndarray, Any, np.ndarray, np.ndarray | None]
    ]
    | None = None,
) -> None:
    """Decode batched ``u_H (n_tboxes, n_tgt_H, K)`` into ``pot_batch``."""
    pde_engine._ensure_native_c_host_state()
    om = pde_engine._oct_meta
    plan = pde_engine.plan
    q = pde_engine.wrangler.queue
    dt = np.dtype(pde_engine.dtype)
    out_dt = np.dtype(pot_batch.dtype)
    n_rhs = int(pot_batch.shape[1])
    bf_knl = _b_pde_bundle(dt.str, out_dt.str, _tile_k_for(n_rhs))[
        "butterfly_acc" if accumulate else "butterfly_ow"
    ]

    if pde_engine.is_homogeneous:
        assert pde_engine._V_H_oct_unit_dev is not None
        y_oct_h = pde_engine._nc_scratch.get(
            "b_y_oct_h", (plan.n_tboxes, om.n_par * om.n_oct, n_rhs), dt
        )
        br = pde_engine._get_box_range_host(plan.n_tboxes)
        _run_parity_matvec_batch_native_c(
            u_h_batch,
            pde_engine._V_H_oct_unit_dev,
            y_oct_h,
            src_idx=br,
            dst_idx=br,
            accumulate=False,
            queue=q,
        )
        if extra_tail_by_lev:
            for tail_in, tail_pmat, tgt_pos_h, _ in extra_tail_by_lev.values():
                n_lv = int(tgt_pos_h.size)
                _run_parity_matvec_batch_native_c(
                    tail_in,
                    tail_pmat,
                    y_oct_h,
                    src_idx=pde_engine._get_box_range_host(n_lv),
                    dst_idx=tgt_pos_h,
                    accumulate=True,
                    queue=q,
                )
        bf_knl(
            y_oct=y_oct_h.reshape(plan.n_tboxes, om.n_par, om.n_oct, n_rhs),
            node_oct_idx=om.node_oct_idx_host,
            node_par_signs=om.node_par_signs_host,
            tgt_gidx=pde_engine._tgt_gidx_c_host,
            pot=pot_batch,
        )
        return

    for lv in pde_engine._active_tgt_levels:
        if extra_tail_by_lev and lv in extra_tail_by_lev:
            tail_in, tail_pmat, tgt_pos_lv, tgt_gidx_lv = extra_tail_by_lev[lv]
        else:
            tail_in, tail_pmat = None, None
            tgt_pos_lv = pde_engine._nc_tgt_pos_by_lev_host[lv]
            tgt_gidx_lv = pde_engine._nc_tgt_gidx_by_lev_host[lv]
        assert tgt_gidx_lv is not None
        n_lv = int(tgt_pos_lv.size)
        y_oct_lv = pde_engine._nc_scratch.get(
            f"b_y_oct_lv_{lv}", (n_lv, om.n_par * om.n_oct, n_rhs), dt
        )
        br_lv = pde_engine._get_box_range_host(n_lv)
        _run_parity_matvec_batch_native_c(
            u_h_batch,
            pde_engine._V_H_oct_by_lev_dev[lv],
            y_oct_lv,
            src_idx=tgt_pos_lv,
            dst_idx=br_lv,
            accumulate=False,
            queue=q,
        )
        if tail_in is not None and tail_pmat is not None:
            _run_parity_matvec_batch_native_c(
                tail_in,
                tail_pmat,
                y_oct_lv,
                src_idx=br_lv,
                dst_idx=br_lv,
                accumulate=True,
                queue=q,
            )
        bf_knl(
            y_oct=y_oct_lv.reshape(n_lv, om.n_par, om.n_oct, n_rhs),
            node_oct_idx=om.node_oct_idx_host,
            node_par_signs=om.node_par_signs_host,
            tgt_gidx=tgt_gidx_lv,
            pot=pot_batch,
        )


def _maybe_add_disp_mass_batch_native_c(
    u_h: np.ndarray,
    n_tboxes: int,
    box_disp_mass: np.ndarray | None,
    csr_starts: np.ndarray | None,
    pair_sbox: np.ndarray | None,
    n_pairs: int,
) -> None:
    """Accumulate per-box displacement mass into ``u_h[:, 0, :]``."""
    if box_disp_mass is None or n_pairs <= 0:
        return
    assert csr_starts is not None and pair_sbox is not None
    dt = np.dtype(u_h.dtype)
    tk = _tile_k_for(int(u_h.shape[2]))
    col0 = packed(u_h[:n_tboxes, 0, :])
    _b_pde_bundle(dt.str, dt.str, tk)["add_disp"](
        pair_sbox=Rows(
            np.ascontiguousarray(pair_sbox[:n_pairs], dtype=np.int32),
            offsets=np.ascontiguousarray(csr_starts, dtype=np.int32),
        ),
        box_disp_mass=np.ascontiguousarray(box_disp_mass, dtype=dt),
        u_h_col0=col0,
    )
    u_h[:n_tboxes, 0, :] = col0


def _run_orbit_list1_batch_native_c(
    src_l2: np.ndarray,
    orbit_tables: Any,
    orbit_plan: Any,
    u_h: np.ndarray,
    *,
    queue: Any,
    box_disp_mass: np.ndarray | None,
    csr_starts: np.ndarray | None,
    pair_sbox: np.ndarray | None,
    n_pairs: int,
) -> np.ndarray:
    """Execute orbit-resident List 1 across ``K`` simultaneous RHSs."""
    from volumential.fmm.pde_conforming._native_c import (
        _get_orbit_plan_host,
        _get_orbit_tables_host,
        _unpack_fp16_col_scaled_knl,
    )

    if u_h.size == 0:
        return u_h
    val_dt = np.dtype(u_h.dtype)
    n_src_val = int(src_l2.shape[1])
    n_tgt_val = int(u_h.shape[1])
    n_rhs = int(u_h.shape[2])
    ot = _get_orbit_tables_host(queue, orbit_tables)
    op = _get_orbit_plan_host(queue, orbit_plan)
    keep_pool(op.scratch)

    zero_array_native_c(u_h)
    if not op.steps_by_tgt_tf:
        return u_h

    src_sgn_lut, tgt_sgn_lut = ot.get_sign_luts(val_dt)
    pde_b = _b_pde_bundle(val_dt.str, val_dt.str, _tile_k_for(n_rhs))
    pack_knl = pde_b["orbit_pack"]
    apply_knl = pde_b["orbit_apply"]
    svd_knl = pde_b["svd_proj"]

    has_non_id_tf = any(tf_id != 0 for tf_id, _ in op.steps_by_tgt_tf)
    u_pi = op.scratch.get("b_u_pi", u_h.shape, val_dt) if has_non_id_tf else None
    fp16_unpack_buf: np.ndarray | None = None
    last_unpacked_oid: int | None = None

    def _get_dense_orbit(oid: int) -> np.ndarray:
        nonlocal fp16_unpack_buf, last_unpacked_oid
        if ot.T_orbits is not None and oid in ot.T_orbits:
            return ot.T_orbits[oid]
        if ot.T_orbits_packed is not None:
            return ot.T_orbits_packed[oid]
        assert ot.fp16_bits is not None and ot.fp16_scales is not None
        if fp16_unpack_buf is None:
            fp16_unpack_buf = op.scratch.get(
                "b_fp16_orb", (n_src_val, n_tgt_val), np.float32
            )
        if last_unpacked_oid != oid:
            _unpack_fp16_col_scaled_knl()(
                in_bits=ot.fp16_bits[oid],
                col_scales=ot.fp16_scales[oid],
                out=fp16_unpack_buf,
            )
            last_unpacked_oid = oid
        return fp16_unpack_buf

    for tf_id, steps in op.steps_by_tgt_tf:
        if tf_id == 0:
            u_accum = u_h
        else:
            assert u_pi is not None
            zero_array_native_c(u_pi)
            u_accum = u_pi

        u_view = u_accum[: op.n_tboxes]
        for step in steps:
            oid = step.orbit_id
            src_perm_row = ot.src_perm_rows[step.perm_idx]
            bc_idx = int(step.b_code) & 7
            n_p = int(step.n_pairs)
            if n_p == 0:
                continue
            x_pack = op.scratch.get("b_x_pack", (n_p, n_src_val, n_rhs), val_dt)
            pack_knl(
                src_l2=src_l2,
                src_perm=src_perm_row,
                src_sgn=src_sgn_lut[bc_idx],
                sbox_idx=step.sbox_idx,
                scale=step.scale,
                x_packed=x_pack,
            )
            t_sgn = tgt_sgn_lut[bc_idx]

            if oid in ot.svd_ranks:
                rank_o = int(ot.svd_ranks[oid])
                if rank_o <= 0:
                    continue
                assert ot.svd_orbs is not None
                u_o, v_o = ot.svd_orbs[oid]
                tmp_b = op.scratch.get("b_svd_tmp", (n_p, rank_o, n_rhs), val_dt)
                svd_knl(x_packed=x_pack, u_mat=u_o, tmp=tmp_b)
                apply_knl(
                    x_packed=tmp_b,
                    t_orb=v_o,
                    tgt_sgn=t_sgn,
                    tbox_idx=step.tbox_idx,
                    u_h=u_view,
                )
            else:
                apply_knl(
                    x_packed=x_pack,
                    t_orb=_get_dense_orbit(oid),
                    tgt_sgn=t_sgn,
                    tbox_idx=step.tbox_idx,
                    u_h=u_view,
                )

        if tf_id != 0:
            assert u_pi is not None
            pmat = ot.tgt_perm_mats[tf_id]
            assert pmat is not None
            _run_parity_matvec_batch_native_c(
                u_pi[: op.n_tboxes],
                pmat,
                u_h[: op.n_tboxes],
                src_idx=op.box_range,
                dst_idx=op.box_range,
                accumulate=True,
                queue=queue,
            )

    _maybe_add_disp_mass_batch_native_c(
        u_h, op.n_tboxes, box_disp_mass, csr_starts, pair_sbox, n_pairs
    )
    return u_h


@lru_cache(maxsize=256)
def _pair_range(n: int) -> np.ndarray:
    """Return the numbers up to *n*, one array for all calls."""
    return np.arange(n, dtype=np.int32)


def _run_stream_list1_batch_native_c(
    src_l2: np.ndarray,
    stream_plan: Any,
    u_h: np.ndarray,
    *,
    t_cases_host: Any,
    fp16_bits_host: Any,
    fp16_scales_host: Any,
    svd_ranks: Any,
    svd_factors_host: Any,
    queue: Any,
    box_disp_mass: np.ndarray | None,
    csr_starts: np.ndarray | None,
    pair_sbox: np.ndarray | None,
    n_pairs: int,
) -> np.ndarray:
    """Execute streamed List 1 across ``K`` simultaneous RHSs (dense/FP16/SVD)."""
    from volumential.fmm.pde_conforming._native_c import (
        _mirror_stream_plan,
        _unpack_fp16_col_scaled_knl,
    )

    if u_h.size == 0:
        return u_h
    val_dt = np.dtype(u_h.dtype)
    n_src_val = int(src_l2.shape[1])
    n_tgt_val = int(u_h.shape[1])
    n_rhs = int(u_h.shape[2])
    sp = _mirror_stream_plan(queue, stream_plan)
    keep_pool(sp.scratch)
    zero_array_native_c(u_h)
    u_view = u_h[: sp.n_tboxes]

    pde_b = _b_pde_bundle(val_dt.str, val_dt.str, _tile_k_for(n_rhs))
    stream_ow = pde_b["stream_ow"]
    stream_acc = pde_b["stream_acc"]
    apply_knl = pde_b["orbit_apply"]

    ones_tgt = sp.scratch.get("b_ones", (n_tgt_val,), val_dt)
    ones_tgt.fill(1)
    fp16_unpack_buf: np.ndarray | None = None
    last_unpacked_cid: int | None = None

    for step in sp.steps:
        cid = int(step.case_id)
        n_p = int(step.n_pairs)
        if n_p == 0:
            continue
        sc_arr = (
            step.scale
            if np.dtype(step.scale.dtype) == val_dt
            else np.ascontiguousarray(step.scale, dtype=val_dt)
        )
        if svd_ranks is not None and cid in svd_ranks:
            rank_c = int(svd_ranks[cid])
            if rank_c <= 0:
                continue
            assert svd_factors_host is not None
            u_c, v_c = svd_factors_host[cid]
            tmp_b = sp.scratch.get("b_svd_tmp", (n_p, rank_c, n_rhs), val_dt)
            stream_ow(
                src_l2=src_l2,
                t_case=np.ascontiguousarray(u_c, dtype=val_dt),
                sbox_idx=step.sbox_idx,
                tbox_idx=_pair_range(n_p),
                scale=sc_arr,
                u_h=tmp_b,
            )
            apply_knl(
                x_packed=tmp_b,
                t_orb=np.ascontiguousarray(v_c, dtype=val_dt),
                tgt_sgn=ones_tgt,
                tbox_idx=step.tbox_idx,
                u_h=u_view,
            )
            continue

        if isinstance(t_cases_host, np.ndarray) or (
            isinstance(t_cases_host, dict) and cid in t_cases_host
        ):
            t_case = np.ascontiguousarray(t_cases_host[cid], dtype=val_dt)
        else:
            assert fp16_bits_host is not None and fp16_scales_host is not None
            if fp16_unpack_buf is None:
                fp16_unpack_buf = sp.scratch.get(
                    "b_fp16_case", (n_src_val, n_tgt_val), np.float32
                )
            if last_unpacked_cid != cid:
                _unpack_fp16_col_scaled_knl()(
                    in_bits=fp16_bits_host[cid],
                    col_scales=fp16_scales_host[cid],
                    out=fp16_unpack_buf,
                )
                last_unpacked_cid = cid
            t_case = fp16_unpack_buf

        stream_acc(
            src_l2=src_l2,
            t_case=t_case,
            sbox_idx=step.sbox_idx,
            tbox_idx=step.tbox_idx,
            scale=sc_arr,
            u_h=u_view,
        )

    _maybe_add_disp_mass_batch_native_c(
        u_h, sp.n_tboxes, box_disp_mass, csr_starts, pair_sbox, n_pairs
    )
    return u_h


def eval_pde_direct_batch_native_c(
    pde_engine: Any,
    src_raw_batch: np.ndarray,
    src_act_batch: np.ndarray,
    pot_batch: np.ndarray,
    *,
    defer_decode: bool,
) -> np.ndarray | None:
    """Evaluate online ``u_p`` + batched List 1 for ``K`` simultaneous RHSs."""
    pde_engine._ensure_native_c_host_state()
    st = pde_engine._target_states[0]
    st_h = pde_engine._nc_target_host[0]
    om = pde_engine._oct_meta
    plan = st.plan
    q = pde_engine.wrangler.queue
    dt = np.dtype(pde_engine.dtype)
    out_dt = np.dtype(pot_batch.dtype)
    n_rhs = int(pot_batch.shape[1])
    tk = _tile_k_for(n_rhs)
    bf_ow = _b_pde_bundle(dt.str, out_dt.str, tk)["butterfly_ow"]

    if pde_engine.is_homogeneous:
        assert st.S_up_oct_unit is not None
        y_oct_up = pde_engine._nc_scratch.get(
            "b_y_oct_up", (plan.n_tboxes, om.n_par * om.n_oct, n_rhs), dt
        )
        _run_parity_matvec_batch_native_c(
            src_raw_batch,
            st.S_up_oct_unit,
            y_oct_up,
            src_idx=pde_engine._nc_tbox_active_host,
            dst_idx=pde_engine._get_box_range_host(plan.n_tboxes),
            box_scale=st_h["tbox_up_scale"],
            accumulate=False,
            queue=q,
        )
        bf_ow(
            y_oct=y_oct_up.reshape(plan.n_tboxes, om.n_par, om.n_oct, n_rhs),
            node_oct_idx=om.node_oct_idx_host,
            node_par_signs=om.node_par_signs_host,
            tgt_gidx=pde_engine._tgt_gidx_c_host,
            pot=pot_batch,
        )
    else:
        for lv in pde_engine._active_tgt_levels:
            tgt_act_lv = pde_engine._nc_tgt_act_by_lev_host[lv]
            tgt_gidx_lv = pde_engine._nc_tgt_gidx_by_lev_host[lv]
            n_lv = int(tgt_act_lv.size)
            y_oct_up = pde_engine._nc_scratch.get(
                f"b_y_oct_up_{lv}", (n_lv, om.n_par * om.n_oct, n_rhs), dt
            )
            _run_parity_matvec_batch_native_c(
                src_raw_batch,
                st.S_up_oct_by_lev[lv],
                y_oct_up,
                src_idx=tgt_act_lv,
                dst_idx=pde_engine._get_box_range_host(n_lv),
                accumulate=False,
                queue=q,
            )
            bf_ow(
                y_oct=y_oct_up.reshape(n_lv, om.n_par, om.n_oct, n_rhs),
                node_oct_idx=om.node_oct_idx_host,
                node_par_signs=om.node_par_signs_host,
                tgt_gidx=tgt_gidx_lv,
                pot=pot_batch,
            )

    box_disp_mass: np.ndarray | None = None
    if st_h["disp_w_src"] is not None:
        assert st_h["disp_source_factor"] is not None
        box_disp_buf = pde_engine._nc_scratch.get(
            "b_box_disp_mass", (plan.n_active_boxes, n_rhs), dt
        )
        _b_pde_bundle(dt.str, dt.str, tk)["box_disp_mass"](
            src_act=src_act_batch,
            disp_w_src=st_h["disp_w_src"],
            box_scale=st_h["disp_source_factor"],
            out=box_disp_buf,
        )
        box_disp_mass = box_disp_buf

    if st.orbit_tables is not None and st.orbit_plan is not None:
        u_h_full = pde_engine._nc_scratch.get(
            "b_u_h_full_0",
            (plan.n_tboxes + st.orbit_plan.pad_rows, pde_engine.n_tgt_H, n_rhs),
            dt,
        )
        _run_orbit_list1_batch_native_c(
            src_act_batch,
            st.orbit_tables,
            st.orbit_plan,
            u_h_full,
            queue=q,
            box_disp_mass=box_disp_mass,
            csr_starts=st_h["csr_starts"],
            pair_sbox=st_h["pair_sbox"],
            n_pairs=plan.n_pairs,
        )
        u_h = u_h_full[: plan.n_tboxes]
    elif st.stream_plan is not None:
        u_h_full = pde_engine._nc_scratch.get(
            "b_u_h_stream_0",
            (plan.n_tboxes + st.stream_plan.pad_rows, pde_engine.n_tgt_H, n_rhs),
            dt,
        )
        _run_stream_list1_batch_native_c(
            src_act_batch,
            st.stream_plan,
            u_h_full,
            t_cases_host=st_h["T_cases_T"],
            fp16_bits_host=st_h["fp16_bits"],
            fp16_scales_host=st_h["fp16_scales"],
            svd_ranks=(st.svd_factors.ranks if st.svd_factors is not None else None),
            svd_factors_host=st_h["svd_factors_host"],
            queue=q,
            box_disp_mass=box_disp_mass,
            csr_starts=st_h["csr_starts"],
            pair_sbox=st_h["pair_sbox"],
            n_pairs=plan.n_pairs,
        )
        u_h = u_h_full[: plan.n_tboxes]
    elif (
        isinstance(st_h["T_cases_T"], np.ndarray)
        and st_h["csr_starts"] is not None
        and st_h["pair_sbox"] is not None
        and st_h["pair_cid"] is not None
        and st_h["pair_scale"] is not None
    ):
        u_h = pde_engine._nc_scratch.get(
            "b_u_h_csr_0", (plan.n_tboxes, pde_engine.n_tgt_H, n_rhs), dt
        )
        t_cases_orig = np.ascontiguousarray(st_h["T_cases_T"], dtype=dt)
        n_p = int(plan.n_pairs)
        if n_p > 0:
            starts_c = np.ascontiguousarray(st_h["csr_starts"], dtype=np.int32)
            _b_pde_bundle(dt.str, dt.str, tk)["compressed_l1"](
                src_l2=src_act_batch,
                t_cases=t_cases_orig,
                pair_sbox=Rows(
                    np.ascontiguousarray(st_h["pair_sbox"][:n_p], dtype=np.int32),
                    offsets=starts_c,
                ),
                pair_cid=Rows(
                    np.ascontiguousarray(st_h["pair_cid"][:n_p], dtype=np.int32),
                    offsets=starts_c,
                ),
                pair_scale=Rows(
                    np.ascontiguousarray(st_h["pair_scale"][:n_p], dtype=dt),
                    offsets=starts_c,
                ),
                u_h=u_h,
            )
            _maybe_add_disp_mass_batch_native_c(
                u_h,
                plan.n_tboxes,
                box_disp_mass,
                st_h["csr_starts"],
                st_h["pair_sbox"],
                n_p,
            )
        else:
            zero_array_native_c(u_h)
    else:
        raise RuntimeError(
            "Unsupported PDE-conforming List-1 plan type in batched Native-C"
        )

    if defer_decode:
        return u_h
    decode_pde_u_h_batch_native_c(pde_engine, u_h, pot_batch, accumulate=True)
    return None
