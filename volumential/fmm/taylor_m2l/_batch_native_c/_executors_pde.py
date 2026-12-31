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
    _tile_k_for,
)


def _as32(arr: Any) -> np.ndarray:
    """Return contiguous ``int32`` host array."""
    return np.ascontiguousarray(arr, dtype=np.int32)


def _run_parity_matvec_batch_native_c(
    x: np.ndarray, pmat: Any, out: np.ndarray, *, src_idx: np.ndarray,
    dst_idx: np.ndarray, box_scale: np.ndarray | None = None,
    accumulate: bool = False, queue: Any = None,
) -> np.ndarray:
    """Apply parity-sparse matrix across ``K`` simultaneous RHSs in Native-C."""
    from volumential.fmm.pde_conforming._native_c import (
        _mirror_parity_mat,
        _ParityMatHost,
    )

    pm = (
        pmat if isinstance(pmat, _ParityMatHost)
        else _mirror_parity_mat(queue, pmat)
    )
    if src_idx.size == 0 or out.size == 0:
        return out
    vdt, odt = np.dtype(pm.mat_vals.dtype), np.dtype(out.dtype)
    b = _b_pde_bundle(vdt.str, odt.str, _tile_k_for(int(out.shape[2])))
    kw = {
        "x": np.ascontiguousarray(x),
        "mat_vals": Rows(pm.mat_vals, offsets=pm.row_starts),
        "col_idx": Rows(pm.col_idx, offsets=pm.row_starts),
        "src_idx": _as32(src_idx), "dst_idx": _as32(dst_idx), "out": out,
    }
    if box_scale is not None:
        bs = np.ascontiguousarray(box_scale, dtype=vdt)
        b["parity_bscale"](box_scale=bs, **kw)
    else:
        b["parity_acc" if accumulate else "parity_ow"](**kw)
    return out


def encode_pde_src_modes_batch_native_c(
    pde_engine: Any, values_batch_tree: np.ndarray, *, is_weighted: bool
) -> tuple[np.ndarray, np.ndarray]:
    """Encode ``(n_pts, K)`` densities into ``(n_act, n_src_raw/n_src, K)``."""
    from volumential._runtime.native_c_backend import per_box_unscale_native_c

    pe = pde_engine
    pe._ensure_native_c_host_state()
    n_act, n_rhs = int(pe.plan.n_active_boxes), int(values_batch_tree.shape[1])
    dt, pack_b = np.dtype(pe.dtype), _b_pack_bundle(np.dtype(pe.dtype).str)
    f_k = pe._nc_scratch.get("b_f_k_act", (n_rhs, n_act, pe.n_q), dt)
    pack_b["gather_k_major"](
        src_weights=np.ascontiguousarray(values_batch_tree, dtype=dt),
        box_gidx=pe._box_gidx_c_host, f_k_act=f_k,
    )
    if pe._use_fp16_storage and n_act > 0:
        f2 = packed(f_k.reshape(n_rhs * n_act, pe.n_q), np.float32)
        bf, sf = per_box_rescale_native_c(f2, temporary=True)
        dec = temporary_for("decoded", f2, f2.shape, np.float32)
        f_k = per_box_unscale_native_c(bf, sf, out=dec).reshape(n_rhs, n_act, pe.n_q)
    c1d = pe._nc_c1d_weighted_host if is_weighted else pe._nc_c1d_host
    cheb_k = tensor_contract_nd_native_c(
        f_k.reshape(n_rhs * n_act, *((pe.q,) * pe.dim)), c1d,
        empty=lambda ax, *spec: pe._nc_scratch.get(f"b_{ax}", *spec),
    ).reshape(n_rhs, n_act, pe.n_q)
    src_raw = pe._nc_scratch.get("b_src_raw", (n_act, pe.n_src_raw, n_rhs), dt)
    ek = {
        "cheb_k": cheb_k, "mode_flat_idx": pe._nc_mode_flat_idx_host,
        "src_raw": src_raw,
    }
    if is_weighted:
        pack_b["extract_scaled"](box_scale=pe._nc_act_inv_vol_dt_host, **ek)
    else:
        pack_b["extract_plain"](**ek)
    if pe._p_act_parity is None:
        return src_raw, src_raw
    src_act = pe._nc_scratch.get("b_src_act", (n_act, pe.n_src, n_rhs), dt)
    br = pe._get_box_range_host(n_act)
    _run_parity_matvec_batch_native_c(
        src_raw, pe._p_act_parity, src_act, src_idx=br, dst_idx=br,
        accumulate=False, queue=pe.wrangler.queue,
    )
    return src_raw, src_act


def _oct_decode(
    pe: Any, src: np.ndarray, mat_unit: Any, mat_by_lev: dict[int, Any],
    pot_b: np.ndarray, *, src_idx_u: np.ndarray, box_scale_u: np.ndarray | None,
    src_idx_lv: dict[int, np.ndarray], extra_tail: dict[int, Any] | None,
    acc: bool, tag: str,
) -> None:
    """Apply parity matvec + octant butterfly scatter (homogeneous or per-level)."""
    om, plan, q = pe._oct_meta, pe.plan, pe.wrangler.queue
    dt, odt, n_rhs = np.dtype(pe.dtype), np.dtype(pot_b.dtype), int(pot_b.shape[1])
    bf = _b_pde_bundle(dt.str, odt.str, _tile_k_for(n_rhs))[
        "butterfly_acc" if acc else "butterfly_ow"
    ]
    n_po = om.n_par * om.n_oct

    def _scat(y_oct: np.ndarray, n_b: int, gidx: np.ndarray) -> None:
        bf(
            y_oct=y_oct.reshape(n_b, om.n_par, om.n_oct, n_rhs),
            node_oct_idx=om.node_oct_idx_host,
            node_par_signs=om.node_par_signs_host, tgt_gidx=gidx, pot=pot_b,
        )

    if pe.is_homogeneous:
        y = pe._nc_scratch.get(f"b_y_{tag}", (plan.n_tboxes, n_po, n_rhs), dt)
        br = pe._get_box_range_host(plan.n_tboxes)
        _run_parity_matvec_batch_native_c(
            src, mat_unit, y, src_idx=src_idx_u, dst_idx=br,
            box_scale=box_scale_u, accumulate=False, queue=q,
        )
        for ti, tp, tgt_pos, _ in (extra_tail or {}).values():
            _run_parity_matvec_batch_native_c(
                ti, tp, y, src_idx=pe._get_box_range_host(int(tgt_pos.size)),
                dst_idx=tgt_pos, accumulate=True, queue=q,
            )
        _scat(y, plan.n_tboxes, pe._tgt_gidx_c_host)
        return

    for lv in pe._active_tgt_levels:
        if extra_tail and lv in extra_tail:
            ti, tp, s_lv, g_lv = extra_tail[lv]
        else:
            ti, tp, s_lv, g_lv = (
                None, None, src_idx_lv[lv], pe._nc_tgt_gidx_by_lev_host[lv]
            )
        n_lv = int(s_lv.size)
        y = pe._nc_scratch.get(f"b_y_{tag}_{lv}", (n_lv, n_po, n_rhs), dt)
        br = pe._get_box_range_host(n_lv)
        _run_parity_matvec_batch_native_c(
            src, mat_by_lev[lv], y, src_idx=s_lv, dst_idx=br,
            accumulate=False, queue=q,
        )
        if ti is not None and tp is not None:
            _run_parity_matvec_batch_native_c(
                ti, tp, y, src_idx=br, dst_idx=br, accumulate=True, queue=q
            )
        _scat(y, n_lv, g_lv)


def decode_pde_u_h_batch_native_c(
    pde_engine: Any, u_h_batch: np.ndarray, pot_batch: np.ndarray, *,
    accumulate: bool, extra_tail_by_lev: dict[int, Any] | None = None,
) -> None:
    """Decode batched ``u_H (n_tboxes, n_tgt_H, K)`` into ``pot_batch``."""
    pe = pde_engine
    pe._ensure_native_c_host_state()
    _oct_decode(
        pe, u_h_batch, pe._V_H_oct_unit_dev, pe._V_H_oct_by_lev_dev, pot_batch,
        src_idx_u=pe._get_box_range_host(pe.plan.n_tboxes), box_scale_u=None,
        src_idx_lv=pe._nc_tgt_pos_by_lev_host, extra_tail=extra_tail_by_lev,
        acc=accumulate, tag="h",
    )


def _maybe_add_disp_mass_batch_native_c(
    u_h: np.ndarray, n_tboxes: int, box_disp_mass: np.ndarray | None,
    csr_starts: np.ndarray | None, pair_sbox: np.ndarray | None, n_pairs: int,
) -> None:
    """Accumulate per-box displacement mass into ``u_h[:, 0, :]``."""
    if box_disp_mass is None or n_pairs <= 0:
        return
    assert csr_starts is not None and pair_sbox is not None
    dt, col0 = np.dtype(u_h.dtype), packed(u_h[:n_tboxes, 0, :])
    _b_pde_bundle(dt.str, dt.str, _tile_k_for(int(u_h.shape[2])))["add_disp"](
        pair_sbox=Rows(_as32(pair_sbox[:n_pairs]), offsets=_as32(csr_starts)),
        box_disp_mass=np.ascontiguousarray(box_disp_mass, dtype=dt), u_h_col0=col0,
    )
    u_h[:n_tboxes, 0, :] = col0


def _fp16_unpacker(
    scratch: Any, key: str, shape: tuple[int, int], bits: Any, sc: Any
) -> Any:
    """Return cached FP16 column-scaled matrix unpacker closure."""
    from volumential.fmm.pde_conforming._native_c import _unpack_fp16_col_scaled_knl

    buf: np.ndarray | None = None
    last_id: int | None = None

    def _load(idx: int) -> np.ndarray:
        nonlocal buf, last_id
        if buf is None:
            buf = scratch.get(key, shape, np.float32)
        assert buf is not None
        if last_id != idx:
            _unpack_fp16_col_scaled_knl()(
                in_bits=bits[idx], col_scales=sc[idx], out=buf
            )
            last_id = idx
        return buf

    return _load


def _run_orbit_list1_batch_native_c(
    src_l2: np.ndarray, orbit_tables: Any, orbit_plan: Any, u_h: np.ndarray, *,
    queue: Any, box_disp_mass: np.ndarray | None, csr_starts: np.ndarray | None,
    pair_sbox: np.ndarray | None, n_pairs: int,
) -> np.ndarray:
    """Execute orbit-resident List 1 across ``K`` simultaneous RHSs."""
    from volumential.fmm.pde_conforming._native_c import (
        _get_orbit_plan_host,
        _get_orbit_tables_host,
    )

    if u_h.size == 0:
        return u_h
    dt = np.dtype(u_h.dtype)
    ns, nt, nr = int(src_l2.shape[1]), int(u_h.shape[1]), int(u_h.shape[2])
    orb_t = _get_orbit_tables_host(queue, orbit_tables)
    op = _get_orbit_plan_host(queue, orbit_plan)
    keep_pool(op.scratch)
    zero_array_native_c(u_h)
    if not op.steps_by_tgt_tf:
        return u_h

    s_lut, t_lut = orb_t.get_sign_luts(dt)
    pb = _b_pde_bundle(dt.str, dt.str, _tile_k_for(nr))
    u_pi = (
        op.scratch.get("b_u_pi", u_h.shape, dt)
        if any(tf != 0 for tf, _ in op.steps_by_tgt_tf) else None
    )
    load_fp16 = _fp16_unpacker(
        op.scratch, "b_fp16_orb", (ns, nt), orb_t.fp16_bits, orb_t.fp16_scales
    )

    for tf_id, steps in op.steps_by_tgt_tf:
        u_acc = u_h if tf_id == 0 else u_pi
        assert u_acc is not None
        if tf_id != 0:
            zero_array_native_c(u_acc)
        u_view = u_acc[: op.n_tboxes]
        for st in steps:
            if (n_p := int(st.n_pairs)) == 0:
                continue
            oid, bc = st.orbit_id, int(st.b_code) & 7
            xp = op.scratch.get("b_x_pack", (n_p, ns, nr), dt)
            pb["orbit_pack"](
                src_l2=src_l2, src_perm=orb_t.src_perm_rows[st.perm_idx],
                src_sgn=s_lut[bc], sbox_idx=st.sbox_idx, scale=st.scale, x_packed=xp,
            )
            if oid in orb_t.svd_ranks:
                if (rk := int(orb_t.svd_ranks[oid])) <= 0:
                    continue
                assert orb_t.svd_orbs is not None
                u_o, v_o = orb_t.svd_orbs[oid]
                tmp = op.scratch.get("b_svd_tmp", (n_p, rk, nr), dt)
                pb["svd_proj"](x_packed=xp, u_mat=u_o, tmp=tmp)
                xin, torb = tmp, v_o
            elif orb_t.T_orbits is not None and oid in orb_t.T_orbits:
                xin, torb = xp, orb_t.T_orbits[oid]
            elif orb_t.T_orbits_packed is not None:
                xin, torb = xp, orb_t.T_orbits_packed[oid]
            else:
                xin, torb = xp, load_fp16(oid)
            pb["orbit_apply"](
                x_packed=xin, t_orb=torb, tgt_sgn=t_lut[bc],
                tbox_idx=st.tbox_idx, u_h=u_view,
            )
        if tf_id != 0:
            _run_parity_matvec_batch_native_c(
                u_view, orb_t.tgt_perm_mats[tf_id], u_h[: op.n_tboxes],
                src_idx=op.box_range, dst_idx=op.box_range,
                accumulate=True, queue=queue,
            )

    _maybe_add_disp_mass_batch_native_c(
        u_h, op.n_tboxes, box_disp_mass, csr_starts, pair_sbox, n_pairs
    )
    return u_h


@lru_cache(maxsize=256)
def _pair_range(n: int) -> np.ndarray:
    """Return ``arange(n, dtype=int32)``, cached."""
    return np.arange(n, dtype=np.int32)


def _run_stream_list1_batch_native_c(
    src_l2: np.ndarray, stream_plan: Any, u_h: np.ndarray, *, t_cases_host: Any,
    fp16_bits_host: Any, fp16_scales_host: Any, svd_ranks: Any,
    svd_factors_host: Any, queue: Any, box_disp_mass: np.ndarray | None,
    csr_starts: np.ndarray | None, pair_sbox: np.ndarray | None, n_pairs: int,
) -> np.ndarray:
    """Execute streamed List 1 across ``K`` simultaneous RHSs (dense/FP16/SVD)."""
    from volumential.fmm.pde_conforming._native_c import _mirror_stream_plan

    if u_h.size == 0:
        return u_h
    dt = np.dtype(u_h.dtype)
    ns, nt, nr = int(src_l2.shape[1]), int(u_h.shape[1]), int(u_h.shape[2])
    sp = _mirror_stream_plan(queue, stream_plan)
    keep_pool(sp.scratch)
    zero_array_native_c(u_h)
    u_view = u_h[: sp.n_tboxes]
    pb = _b_pde_bundle(dt.str, dt.str, _tile_k_for(nr))
    ones = sp.scratch.get("b_ones", (nt,), dt)
    ones.fill(1)
    load_fp16 = _fp16_unpacker(
        sp.scratch, "b_fp16_case", (ns, nt), fp16_bits_host, fp16_scales_host
    )

    for st in sp.steps:
        cid, n_p = int(st.case_id), int(st.n_pairs)
        if n_p == 0:
            continue
        sc = (
            st.scale if np.dtype(st.scale.dtype) == dt
            else np.ascontiguousarray(st.scale, dtype=dt)
        )
        if svd_ranks is not None and cid in svd_ranks:
            if (rk := int(svd_ranks[cid])) <= 0:
                continue
            u_c, v_c = svd_factors_host[cid]
            tmp = sp.scratch.get("b_svd_tmp", (n_p, rk, nr), dt)
            pb["stream_ow"](
                src_l2=src_l2, t_case=np.ascontiguousarray(u_c, dtype=dt),
                sbox_idx=st.sbox_idx, tbox_idx=_pair_range(n_p), scale=sc, u_h=tmp,
            )
            pb["orbit_apply"](
                x_packed=tmp, t_orb=np.ascontiguousarray(v_c, dtype=dt),
                tgt_sgn=ones, tbox_idx=st.tbox_idx, u_h=u_view,
            )
            continue
        dense = isinstance(t_cases_host, np.ndarray) or (
            isinstance(t_cases_host, dict) and cid in t_cases_host
        )
        tc = (
            np.ascontiguousarray(t_cases_host[cid], dtype=dt) if dense
            else load_fp16(cid)
        )
        pb["stream_acc"](
            src_l2=src_l2, t_case=tc, sbox_idx=st.sbox_idx,
            tbox_idx=st.tbox_idx, scale=sc, u_h=u_view,
        )

    _maybe_add_disp_mass_batch_native_c(
        u_h, sp.n_tboxes, box_disp_mass, csr_starts, pair_sbox, n_pairs
    )
    return u_h


def eval_pde_direct_batch_native_c(
    pde_engine: Any, src_raw_batch: np.ndarray, src_act_batch: np.ndarray,
    pot_batch: np.ndarray, *, defer_decode: bool,
) -> np.ndarray | None:
    """Evaluate online ``u_p`` + batched List 1 for ``K`` simultaneous RHSs."""
    pe = pde_engine
    pe._ensure_native_c_host_state()
    st, sh = pe._target_states[0], pe._nc_target_host[0]
    plan, q, dt = st.plan, pe.wrangler.queue, np.dtype(pe.dtype)
    nr = int(pot_batch.shape[1])
    tk = _tile_k_for(nr)

    _oct_decode(
        pe, src_raw_batch, st.S_up_oct_unit, st.S_up_oct_by_lev, pot_batch,
        src_idx_u=pe._nc_tbox_active_host, box_scale_u=sh["tbox_up_scale"],
        src_idx_lv=pe._nc_tgt_act_by_lev_host, extra_tail=None, acc=False, tag="up",
    )

    disp_m: np.ndarray | None = None
    if sh["disp_w_src"] is not None:
        disp_m = pe._nc_scratch.get("b_box_disp_mass", (plan.n_active_boxes, nr), dt)
        _b_pde_bundle(dt.str, dt.str, tk)["box_disp_mass"](
            src_act=src_act_batch, disp_w_src=sh["disp_w_src"],
            box_scale=sh["disp_source_factor"], out=disp_m,
        )

    dkw = {
        "queue": q, "box_disp_mass": disp_m, "csr_starts": sh["csr_starts"],
        "pair_sbox": sh["pair_sbox"], "n_pairs": plan.n_pairs,
    }
    if st.orbit_tables is not None and st.orbit_plan is not None:
        uf = pe._nc_scratch.get(
            "b_u_h_full_0",
            (plan.n_tboxes + st.orbit_plan.pad_rows, pe.n_tgt_H, nr), dt,
        )
        _run_orbit_list1_batch_native_c(
            src_act_batch, st.orbit_tables, st.orbit_plan, uf, **dkw
        )
        u_h = uf[: plan.n_tboxes]
    elif st.stream_plan is not None:
        uf = pe._nc_scratch.get(
            "b_u_h_stream_0",
            (plan.n_tboxes + st.stream_plan.pad_rows, pe.n_tgt_H, nr), dt,
        )
        _run_stream_list1_batch_native_c(
            src_act_batch, st.stream_plan, uf, t_cases_host=sh["T_cases_T"],
            fp16_bits_host=sh["fp16_bits"], fp16_scales_host=sh["fp16_scales"],
            svd_ranks=st.svd_factors.ranks if st.svd_factors is not None else None,
            svd_factors_host=sh["svd_factors_host"], **dkw,
        )
        u_h = uf[: plan.n_tboxes]
    elif isinstance(sh["T_cases_T"], np.ndarray) and sh["csr_starts"] is not None:
        u_h = pe._nc_scratch.get("b_u_h_csr_0", (plan.n_tboxes, pe.n_tgt_H, nr), dt)
        if (n_p := int(plan.n_pairs)) > 0:
            stc = _as32(sh["csr_starts"])
            ps_arr = np.ascontiguousarray(sh["pair_scale"][:n_p], dtype=dt)
            _b_pde_bundle(dt.str, dt.str, tk)["compressed_l1"](
                src_l2=src_act_batch,
                t_cases=np.ascontiguousarray(sh["T_cases_T"], dtype=dt),
                pair_sbox=Rows(_as32(sh["pair_sbox"][:n_p]), offsets=stc),
                pair_cid=Rows(_as32(sh["pair_cid"][:n_p]), offsets=stc),
                pair_scale=Rows(ps_arr, offsets=stc), u_h=u_h,
            )
            _maybe_add_disp_mass_batch_native_c(
                u_h, plan.n_tboxes, disp_m, sh["csr_starts"], sh["pair_sbox"], n_p
            )
        else:
            zero_array_native_c(u_h)
    else:
        raise RuntimeError(
            "Unsupported PDE-conforming List-1 plan type in batched Native-C"
        )

    if defer_decode:
        return u_h
    decode_pde_u_h_batch_native_c(pe, u_h, pot_batch, accumulate=True)
    return None
