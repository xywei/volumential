# SPDX-License-Identifier: MIT
"""Single-``cc`` Loopty ``StageBundle`` builder and runtime facade for OMG-BIE."""

from __future__ import annotations

import threading
from collections.abc import Callable, Iterator
from pathlib import Path
from typing import Any

import numpy as np
from loopty import Schedule
from loopty.runtime import set_num_threads as _loopty_set_num_threads

from volumential.fmm._bie_common.dispatch import (
    DUMMY_I32,
    DUMMY_I64,
    as_f64,
    as_i32,
    as_rc,
    compile_stage_bundle,
    thread_scope,
)
from volumential.fmm._omg_bie_kernels import (
    _lir_eval as _le,
    _lir_proj_linalg as _lp,
)
from volumential.fmm._omg_bie_kernels._special_sub import OMG_BESSEL_K_TABLE


EXTERNAL_C_HELPER_RATIONALE: dict[str, str] = {}
_OMG_EXT_C_SOURCE: str = ""
_ZERO_AINV_9 = np.zeros(9, dtype=np.float64)
_CHUNK_PAIRS, _CHUNK_SCALAR, _SMALL_K, _SMALL_RAS = 64, 256, 24, 12
_LOCK = threading.RLock()
_STATE: dict[str, Any] = {
    "b_init": False, "bundle": None, "f_init": False, "fac": None,
}


def _omg_ext_func_specs() -> tuple[dict[str, Any], ...]:
    """Return an empty tuple; zero external C99 helpers remain in OMG-BIE."""
    return ()


_OMG_LIR_KERNELS: dict[str, Any] = {
    "csr_gs_sweep": _le.mg_csr_gs_sweep_lir_kernel,
    "vertex_sheet_block": _le.mg_apply_vertex_sheet_block_lir_kernel,
    "leaf_block_jacobi": _le.mg_apply_leaf_block_jacobi_lir_kernel,
    "leaf_ras": _le.mg_apply_leaf_ras_lir_kernel,
    "leaf_curl_spmm_batched": _le.mg_leaf_curl_spmm_batched_lir_kernel,
    "compute_block_norms": _le.mg_compute_block_norms_lir_kernel,
    "batched_leaf_topo_bfs": _le.mg_batched_leaf_topo_bfs_lir_kernel,
    "extract_leaf_curl_csr": _le.mg_extract_leaf_curl_csr_lir_kernel,
    "eval_tri_near_pairs": _le.mg_eval_tri_near_pairs_lir_kernel,
    "eval_maue_pairs": _le.mg_eval_maue_pairs_lir_kernel,
    "eval_vec_tri_near_pairs": _le.mg_eval_vec_tri_near_pairs_lir_kernel,
    "eval_vec_leaf_pairs": _le.mg_eval_vec_leaf_pairs_lir_kernel,
    "eval_list2_scalar": _le.mg_eval_list2_scalar_lir_kernel,
    "eval_list2_vec": _le.mg_eval_list2_vec_lir_kernel,
    "project_leaf_list1": _lp.mg_project_leaf_list1_lir_kernel,
    "project_vec_leaf_list1": _lp.mg_project_vec_leaf_list1_lir_kernel,
    "project_maue_leaf_list1": _lp.mg_project_maue_leaf_list1_lir_kernel,
    "project_maue_leaf_diag_sparse": _lp.mg_project_maue_leaf_diag_sparse_lir_kernel,
    "batch_invert_blocks": _lp.mg_batch_invert_blocks_lir_kernel,
    "batch_ras_own_rows": _lp.mg_batch_ras_own_rows_lir_kernel,
    "batched_bounded_skel_id": _lp.mg_batched_bounded_skel_id_lir_kernel,
}

# (is_poly_dtype, has_is_c_const, parallel_loop_var, waive_reason)
_STAGE_SPECS: dict[str, tuple[bool, bool, str | None, str]] = {
    "csr_gs_sweep": (True, False, None, ""),
    "leaf_block_jacobi": (True, False, "b", "disjoint leaf ranges"),
    "leaf_ras": (True, False, "b", "disjoint leaf ranges"),
    "compute_block_norms": (True, True, "b", "disjoint block workspaces"),
    "eval_tri_near_pairs": (True, True, "p", "disjoint pair outputs"),
    "eval_list2_scalar": (True, True, "loc_p", "disjoint pair/mirror slots"),
    "project_leaf_list1": (True, True, "loc_p", "disjoint pair/diag outputs"),
    "batch_invert_blocks": (True, True, "loc_b", "disjoint block slices"),
    "batch_ras_own_rows": (True, True, "loc_b", "disjoint patch slices"),
    "vertex_sheet_block": (False, False, None, ""),
    "batched_leaf_topo_bfs": (False, False, None, ""),
    "extract_leaf_curl_csr": (False, False, "b", "disjoint leaf slices"),
    "leaf_curl_spmm_batched": (False, False, "b", "disjoint leaf output slices"),
    "eval_maue_pairs": (False, False, "p", "disjoint pair outputs"),
    "eval_vec_tri_near_pairs": (False, False, "p", "disjoint pair outputs"),
    "eval_vec_leaf_pairs": (False, False, "kp", "disjoint pair slices"),
    "eval_list2_vec": (False, False, "loc_p", "disjoint pair outputs"),
    "project_vec_leaf_list1": (False, False, "loc_p", "disjoint pair/diag outputs"),
    "project_maue_leaf_list1": (False, False, "loc_p", "disjoint pair/mirror slots"),
    "project_maue_leaf_diag_sparse": (False, False, "loc_b", "disjoint leaf slices"),
    "batched_bounded_skel_id": (False, False, "b", "disjoint box workspaces"),
}


def _build_omg_stage_schedules() -> dict[str, Schedule]:
    stages: dict[str, Schedule] = {}
    for name, (is_poly, has_isc, lv, reason) in _STAGE_SPECS.items():
        base = _OMG_LIR_KERNELS[name]
        variants = (
            (("", np.dtype("<f8"), False), ("_c16", np.dtype("<c16"), True))
            if is_poly else (("", None, False),)
        )
        for suf, dt, ic in variants:
            k = (
                base.specialize(T_lir=dt, **({"is_c": ic} if has_isc else {}))
                if dt is not None else base
            )
            sc = Schedule(k)
            stages[f"{name}{suf}"] = (
                sc.schedule_dynamic(lv, policy="guided", waive_reason=reason)
                if lv is not None else sc
            )
    return stages


def load_omg_bie_stage_bundle() -> Any | None:
    """Compile (once, 1 ``cc`` call, disk-cached) the OMG ``StageBundle``."""
    if not _STATE["b_init"]:
        with _LOCK:
            if not _STATE["b_init"]:
                _STATE["bundle"], _ = compile_stage_bundle(
                    _build_omg_stage_schedules(),
                    name="volumential_omg_bie_v021_c8g5",
                    extra_flags=(
                        "-funroll-loops", "-fno-math-errno", "-fno-trapping-math",
                    ),
                    use_from_stages=True,
                )
                _STATE["b_init"] = True
    return _STATE["bundle"]


def _sn(base: str, ic: bool) -> str:
    return f"{base}_c16" if ic else base


def _sv(v: complex | float, ic: bool) -> complex | float:
    return complex(v) if ic else float(np.real(v))


def _dt(ic: bool) -> np.dtype[Any]:
    return np.dtype(np.complex128 if ic else np.float64)


def _ainv9(a_inv: np.ndarray | None) -> np.ndarray:
    if a_inv is None or a_inv.size == 0:
        return _ZERO_AINV_9
    af = a_inv.ravel()
    if af.size >= 9:
        return as_f64(af[:9])
    out = np.zeros(9)
    out[: af.size] = af
    return out


def _chunks(costs: np.ndarray, cap: int) -> Iterator[tuple[int, int]]:
    n, b0 = int(costs.size), 0
    while b0 < n:
        b1, acc = b0, 0
        while b1 < n and (b1 == b0 or acc + int(costs[b1]) <= cap):
            acc, b1 = acc + int(costs[b1]), b1 + 1
        yield b0, b1
        b0 = b1


def _ws_offs(sizes: np.ndarray, b0: int, b1: int) -> np.ndarray:
    offs = np.zeros(b1 - b0, np.int64)
    if b1 - b0 > 1:
        np.cumsum(sizes[b0 : b1 - 1], out=offs[1:])
    return offs


def _run_chunks(
    b: Any, stage: str, n: int, ch: int, nt: int, key: str, **kw: Any,
) -> None:
    fn = b[stage]
    with thread_scope(int(nt)):
        for p0 in range(0, n, ch):
            fn(**{key: p0, "n_chunk": min(ch, n - p0)}, **kw)


def _h_topo_bfs(
    b: Any, nl: int, ne: int, h_ne: int, h_ci: int, h_st: int, ls: Any, le: Any,
    perm: Any, ip: Any, ix: Any, ne_a: Any, ci_a: Any, st_a: Any,
    o_sh: Any, o_ns: Any, o_bd: Any,
) -> None:
    nl, ne = int(nl), int(ne)
    if nl <= 0 or ne <= 0:
        return
    nn = perm.size
    b["batched_leaf_topo_bfs"](
        has_node_elem=int(h_ne), has_comp_ids=int(h_ci), has_straddling=int(h_st),
        leaf_starts=ls[:nl], leaf_ends=le[:nl], perm=perm, nbr_indptr=ip[: ne + 1],
        nbr_indices=ix, node_elem=ne_a[:nn] if int(h_ne) else perm,
        comp_ids=ci_a[:nn] if int(h_ci) else perm,
        straddling_flags=st_a[:ne] if int(h_st) else np.zeros(ne, np.int32),
        stamp=np.zeros(ne, np.int32), ent_label=np.empty(ne, np.int32),
        ent_comp=np.empty(ne, np.int32), bfs_queue=np.empty(ne, np.int32),
        loc_ents=np.empty(ne, np.int32), out_sheet_id=o_sh[:nn],
        out_leaf_n_sheets=o_ns[:nl], out_is_boundary=o_bd[:nn],
    )


def _h_extract_curl(
    b: Any, phase: int, same: int, nl: int, ls: Any, le: Any, perm: Any,
    c0p: Any, c0x: Any, c0d: Any, c1p: Any, c1x: Any, c1d: Any,
    c2p: Any, c2x: Any, c2d: Any, aq_s: Any, aq_e: Any, nz_s: Any, nz_e: Any,
    o_aq: Any, o_rc: Any, o_ci: Any, o_v0: Any, o_v1: Any, o_v2: Any, nt: int,
) -> None:
    del aq_e, nz_e
    nl = int(nl)
    if nl <= 0:
        return
    lsv, lev = ls[:nl], le[:nl]
    deg = (c0p[perm + 1] - c0p[perm]).astype(np.int64, copy=False)
    if not int(same):
        deg = (
            deg + (c1p[perm + 1] - c1p[perm]).astype(np.int64, copy=False)
            + (c2p[perm + 1] - c2p[perm]).astype(np.int64, copy=False)
        )
    cs = np.zeros(perm.size + 1, np.int64)
    np.cumsum(deg, out=cs[1:])
    rc = cs[lev] - cs[lsv]
    re = np.cumsum(rc, dtype=np.int64)
    tr, p1 = max(1, int(re[-1])), int(phase) == 1
    with thread_scope(int(nt)):
        b["extract_leaf_curl_csr"](
            phase=int(phase), same_pattern=int(same), leaf_starts=lsv,
            leaf_ends=lev, perm=perm, c0_ip=c0p, c0_ix=c0x, c0_dt=c0d, c1_ip=c1p,
            c1_ix=c1x, c1_dt=c1d, c2_ip=c2p, c2_ix=c2x, c2_dt=c2d,
            raw_offsets=re - rc, ws_row=np.empty(tr, np.int64),
            ws_col=np.empty(tr, np.int32), ws_v0=np.empty(tr), ws_v1=np.empty(tr),
            ws_v2=np.empty(tr), aq_starts=aq_s[:nl], nnz_starts=nz_s[:nl],
            out_aq_idx=o_aq if p1 else np.empty(1, np.int64),
            out_row_counts=o_rc if p1 else np.empty(1, np.int64),
            out_col_idx=o_ci if p1 else np.empty(1, np.int32),
            out_v0=o_v0 if p1 else np.empty(1),
            out_v1=o_v1 if p1 else np.empty(1),
            out_v2=o_v2 if p1 else np.empty(1),
        )


def _h_csr_gs(
    b: Any, n: int, ip: Any, ix: Any, dta: Any, di: Any, om: float, d: int,
    rhs: Any, u: Any,
) -> None:
    ni = int(n)
    if ni <= 0:
        return
    ic = any(np.iscomplexobj(a) for a in (dta, di, rhs, u))
    ipc = as_i32(ip[: ni + 1])
    nnz = max(int(ipc[-1]), 0)
    b[_sn("csr_gs_sweep", ic)](
        indptr=ipc, indices=as_i32(ix[:nnz]), data=as_rc(dta[:nnz], ic),
        diag_inv=as_rc(di[:ni], ic), omega=float(om), direction=int(d),
        rhs=as_rc(rhs[:ni], ic), u=u[:ni],
    )


def _h_vsheet(
    b: Any, nv: int, nu: int, ui: Any, ud: Any, ns: int, go: Any, gv: Any,
    io: Any, idt: Any, om: float, rhs: Any, out: Any,
) -> None:
    nv, nu, ns = int(nv), int(nu), int(ns)
    if nv <= 0:
        return
    b["vertex_sheet_block"](
        unsplit_idx=ui[:nu] if nu else np.zeros(0, np.int32),
        unsplit_diag_inv=ud[:nu] if nu else np.zeros(0),
        split_grp_offsets=go[: ns + 1] if ns else DUMMY_I32, split_grp_vids=gv,
        split_inv_offsets=io[:ns] if ns else np.zeros(0, np.int64),
        split_inv_data=idt, omega=float(om), rhs=rhs[:nv], out=out[:nv],
    )


def _h_leaf_sm(
    b: Any, stage: str, nl: int, st: Any, en: Any, icp: Any, d0o: Any, d0d: Any,
    pio: Any, pid: Any, pvo: Any, pvd: Any, om: float, rhs: Any, out: Any, nt: int,
) -> None:
    nl = int(nl)
    if nl <= 0:
        return
    ic = bool(np.iscomplexobj(d0d) or np.iscomplexobj(out))
    with thread_scope(int(nt)):
        b[_sn(stage, ic)](
            starts=st[:nl], ends=en[:nl], is_coupled=icp[:nl],
            d0_inv_offsets=d0o[:nl], d0_inv_data=d0d,
            patch_idx_offsets=pio[: nl + 1], patch_idx_data=pid,
            patch_inv_offsets=pvo[:nl],
            patch_inv_data=pvd if pvd is not None else np.empty(1, _dt(ic)),
            omega=float(om), rhs=rhs, out=out,
        )


def _h_curl_spmm(
    b: Any, nl: int, aqs: Any, aqe: Any, rp: Any, ci: Any, v0: Any, v1: Any,
    v2: Any, lr: Any, qo: Any, qf: Any, co: Any, p0: Any, p1: Any, p2: Any, nt: int,
) -> None:
    nl = int(nl)
    if nl <= 0:
        return
    with thread_scope(int(nt)):
        b["leaf_curl_spmm_batched"](
            aq_starts=aqs[:nl], aq_ends=aqe[:nl], c_row_ptr=rp, c_col_idx=ci,
            c_v0=v0, c_v1=v1, c_v2=v2, leaf_ranks=lr[:nl], q_offsets=qo[:nl],
            q_flat=qf, cproj_offsets=co[:nl], cp0_out=p0, cp1_out=p1, cp2_out=p2,
        )


def _h_norms(
    b: Any, nb: int, nr: Any, nc: Any, offs: Any, data: Any, mode: int,
    out: Any, nt: int,
) -> None:
    nb = int(nb)
    if nb <= 0:
        return
    ic = bool(np.iscomplexobj(data))
    dt, nrv, ncv = _dt(ic), nr[:nb], nc[:nb]
    vo, wo = np.zeros(nb, np.int64), np.zeros(nb, np.int64)
    if int(mode) == 0:
        wv, ww = np.empty(1, dt), np.empty(1, dt)
    else:
        nrp, ncp = np.maximum(nrv, 0), np.maximum(ncv, 0)
        if nb > 1:
            np.cumsum(ncp[:-1], out=vo[1:])
            np.cumsum(nrp[:-1], out=wo[1:])
        wv = np.empty(max(1, int(np.sum(ncp))), dt)
        ww = np.empty(max(1, int(np.sum(nrp))), dt)
    with thread_scope(int(nt)):
        b[_sn("compute_block_norms", ic)](
            nrows=nrv, ncols=ncv, offsets=offs[:nb], data=data, norm_mode=int(mode),
            v_offsets=vo, w_offsets=wo, work_v=wv, work_w=ww, out_norms=out[:nb],
        )


def _h_tri_near_common(
    b: Any, stage: str, fc: int, param: float, mu: float, nu: float,
    beta: Any, gamma: Any, npi: int, nq: int, nh: int, pt: Any, ps: Any, tx: Any,
    hx: Any, hn: Any, hw: Any, lh: Any, out: Any, nt: int,
    a_inv: Any = None, ap: float = 0.0,
) -> None:
    npi, nq, nh = int(npi), int(nq), int(nh)
    if npi <= 0 or nq <= 0 or nh <= 0:
        return
    ic = bool(np.iscomplexobj(out))
    with thread_scope(int(nt)):
        b[_sn(stage, ic)](
            family_code=int(fc), param=float(param), mu=float(mu), nu=float(nu),
            a_inv=_ainv9(a_inv), aniso_pref=float(ap), k_tbl=OMG_BESSEL_K_TABLE,
            beta=_sv(beta, ic), gamma=_sv(gamma, ic), pair_t=pt[:npi],
            pair_s=ps[:npi], tgt_xyz=tx.reshape(-1, nq, 3),
            hi_xyz=hx.reshape(-1, nh, 3), hi_nrm=hn.reshape(-1, nh, 3),
            hi_wts=hw.reshape(-1, nh), l_hi=lh.reshape(nh, nq),
            out_flat=out.ravel(),
        )


def _h_maue_pairs(
    b: Any, npi: int, nl: int, nqt: int, nqs: int, pt: Any, ps: Any, tx: Any,
    tc: Any, sx: Any, sc: Any, out: Any, nt: int,
) -> None:
    npi, nl, nqt, nqs = int(npi), int(nl), int(nqt), int(nqs)
    if npi <= 0 or nl <= 0 or nqt <= 0 or nqs <= 0:
        return
    with thread_scope(int(nt)):
        b["eval_maue_pairs"](
            pair_t=pt[:npi], pair_s=ps[:npi], t_xyz=tx.reshape(-1, nqt, 3),
            t_curl=tc.reshape(-1, nqt, nl, 3), s_xyz=sx.reshape(-1, nqs, 3),
            s_curl=sc.reshape(-1, nqs, nl, 3), out_blocks=out.reshape(npi, nl, nl),
        )


def _h_vec_leaf(
    b: Any, vf: int, mu: float, nu: float, beta: float, gamma: float, uws: int,
    r1n: int, r1a: float, npi: int, pt: Any, ps: Any, ls: Any, le: Any,
    xyz: Any, nrm: Any, w: Any, sw: Any, isw: Any, r1v: Any, nfd: int,
    oo: Any, of: Any, nt: int, *, dim: int = 3,
) -> None:
    npi, d = int(npi), int(dim)
    if npi <= 0:
        return
    nn = w.size
    with thread_scope(int(nt)):
        b["eval_vec_leaf_pairs"](
            dim=d, vec_family=int(vf), mu=float(mu), nu=float(nu),
            beta=float(beta), gamma=float(gamma), use_weight_scaling=int(uws),
            r1_n_comp=int(r1n), r1_alpha=float(r1a), pair_tgt=pt[:npi],
            pair_src=ps[:npi], leaf_starts=ls, leaf_ends=le,
            xyz_p=xyz.reshape(nn, d), nrm_p=nrm.reshape(nn, d), w_p=w,
            sw_p=sw if sw.size == nn else w, isw_p=isw if isw.size == nn else w,
            r1_vecs_p=r1v.ravel(), n_fine_dofs=int(nfd), out_offsets=oo[:npi],
            out_flat=of.ravel(),
        )


def _h_l2_scalar(
    b: Any, dim: int, fc: int, param: float, a_inv: Any, ap: float, beta: Any,
    gamma: Any, uh: int, r1n: int, r1a: float, npi: int, rp: int, sp: int,
    ti: Any, si: Any, hr: int, rpi: Any, sc: Any, mt: Any, ms: Any, ds: Any,
    cm: Any, r1v: Any, out: Any, nt: int,
) -> None:
    npi, rp, sp, d = int(npi), int(rp), int(sp), int(dim)
    if npi <= 0 or rp <= 0 or sp <= 0:
        return
    ic = bool(np.iscomplexobj(out))
    dt, nb, ch = _dt(ic), sc.size // (sp * d), min(npi, _CHUNK_PAIRS)
    _run_chunks(
        b, _sn("eval_list2_scalar", ic), npi, ch, nt, "pair_start", dim=d,
        family_code=int(fc), param=float(param), a_inv=_ainv9(a_inv),
        aniso_pref=float(ap), k_tbl=OMG_BESSEL_K_TABLE, beta=_sv(beta, ic),
        gamma=_sv(gamma, ic), use_hyper=int(uh), r1_n_comp=int(r1n),
        r1_alpha=float(r1a), has_rev_pair=int(hr), tgt_idx=ti[:npi],
        src_idx=si[:npi],
        rev_pair_idx=rpi[:npi] if (int(hr) and rpi.size >= npi) else ti[:npi],
        skel_coords=sc.reshape(nb, sp, d), mono_tgt=mt.reshape(nb, rp, sp),
        mono_src=as_rc(ms, ic).reshape(nb, rp, sp), dip_src=as_rc(ds.ravel(), ic),
        curl_m=as_rc(cm.ravel(), ic), r1_vecs=r1v.ravel(),
        k_sl_ws=np.empty(
            max(1, ch * sp * sp if (abs(gamma) > 0 or int(uh)) else 1), dt,
        ),
        dl_f_ws=np.empty(max(1, ch * sp * sp if abs(beta) > 0 else 1), dt),
        tr_ws=np.empty(max(1, ch * sp), dt), out_blocks=out.reshape(npi, rp, rp),
    )


def _h_l2_vec(
    b: Any, vf: int, mu: float, nu: float, beta: float, gamma: float, uvm: int,
    r1n: int, r1a: float, npi: int, rv: int, rs: int, sp: int, ti: Any, si: Any,
    sc: Any, mst: Any, mss: Any, dss: Any, vmt: Any, vms: Any, r1v: Any, out: Any,
    nt: int, *, dim: int = 3,
) -> None:
    npi, rv, rs, sp, d = int(npi), int(rv), int(rs), int(sp), int(dim)
    if npi <= 0 or rv <= 0 or sp <= 0:
        return
    nb, ch = sc.size // (sp * d), min(npi, _CHUNK_PAIRS)
    _run_chunks(
        b, "eval_list2_vec", npi, ch, nt, "pair_start", dim=d, vec_family=int(vf),
        mu=float(mu), nu=float(nu), beta=float(beta), gamma=float(gamma),
        use_vec_m=int(uvm), r1_n_comp=int(r1n), r1_alpha=float(r1a),
        tgt_idx=ti[:npi], src_idx=si[:npi], skel_coords=sc.reshape(nb, sp, d),
        mono_sc_tgt=mst.reshape(nb, rs, sp), mono_sc_src=mss.reshape(nb, rs, sp),
        dip_sc_src=dss.ravel(), vec_mono_tgt=vmt.ravel(), vec_mono_src=vms.ravel(),
        r1_vecs=r1v.ravel(),
        k_sl_ws=np.empty(max(1, ch * sp * sp * d * d if gamma != 0.0 else 1)),
        tmp_ws=np.empty(
            max(1, ch * sp * (rv if int(uvm) else 1) if gamma != 0.0 else 1),
        ),
        g_dl_ws=np.empty(max(1, ch * d * d * sp * rs if beta != 0.0 else 1)),
        out_blocks=out.reshape(npi, rv, rv),
    )


def _h_proj_l1_common(
    b: Any, stage: str, ic: bool, dim: int, fc: int, param: float, mu: float,
    nu: float, alpha: Any, beta: Any, gamma: Any, r1a: float, uws: int,
    a_inv: Any, ap: float, npi: int, rp: int, l1t: Any, l1s: Any, ls: Any,
    le: Any, xyz: Any, hn: int, nrm: Any, w: Any, sw: Any, isw: Any, qf: Any,
    qo: Any, lr: Any, hd: int, dip: Any, dix: Any, ddt: Any, hdo: int, doff: Any,
    d_out: Any, sfl: int, flo: Any, fout: Any, out: Any, nt: int, nc: int,
    ch_c: int,
) -> int:
    npi, rp, d = int(npi), int(rp), int(dim)
    if npi <= 0 or rp <= 0:
        return 0
    dt, nn = _dt(ic), w.size
    xyz2, mnsd = as_f64(xyz).reshape(nn, d), max(nc, nc * int(np.max(le - ls)))
    ch = min(npi, ch_c)
    _run_chunks(
        b, stage, npi, ch, nt, "pair_start", dim=d, family_code=int(fc),
        param=float(param), mu=float(mu), nu=float(nu), alpha=_sv(alpha, ic),
        beta=_sv(beta, ic), gamma=_sv(gamma, ic), rank1_alpha=float(r1a),
        use_weight_scaling=int(uws), a_inv=_ainv9(a_inv), aniso_pref=float(ap),
        k_tbl=OMG_BESSEL_K_TABLE, has_nrm=int(hn), has_delta_csr=int(hd),
        has_diag_out=int(hdo), store_fine_l1=int(sfl), max_nsd=mnsd,
        list1_tgt=l1t[:npi], list1_src=l1s[:npi], leaf_starts=ls, leaf_ends=le,
        xyz_p=xyz2,
        nrm_p=(
            as_f64(nrm).reshape(nn, d) if (int(hn) and nrm.size == nn * d) else xyz2
        ),
        w_p=w, sw_p=sw if sw.size == nn else w, isw_p=isw if isw.size == nn else w,
        q_flat=qf.ravel(), q_offsets=qo, leaf_ranks=lr, d_indptr=dip,
        d_indices=dix if dix.size > 0 else DUMMY_I32,
        d_data=as_rc(ddt, ic) if ddt.size > 0 else np.empty(1, dt),
        diag_offsets=doff if (int(hdo) and doff.size >= ls.size) else ls,
        diag_out=d_out.ravel() if int(hdo) else np.empty(1, dt),
        fine_l1_offsets=flo[:npi] if (int(sfl) and flo.size >= npi) else l1t[:npi],
        fine_l1_out=fout.ravel() if int(sfl) else np.empty(1, dt),
        mrow_ws=np.empty(ch * nc * mnsd, dt), trow_ws=np.empty(ch * nc * rp, dt),
        list1_out=out.reshape(npi, rp, rp),
    )
    return 0


def _h_proj_maue_l1(
    b: Any, npi: int, rp: int, l1t: Any, l1s: Any, hr: int, rpi: Any, lr: Any,
    ls: Any, le: Any, aqs: Any, aqe: Any, aqx: Any, co: Any, c0: Any, c1: Any,
    c2: Any, hd: int, dip: Any, dix: Any, ddt: Any, qf: Any, qo: Any, r1n: int,
    sa: float, svf: Any, svo: Any, out: Any, nt: int,
) -> None:
    npi, rp = int(npi), int(rp)
    if npi <= 0 or rp <= 0:
        return
    ch = min(npi, _CHUNK_SCALAR)
    _run_chunks(
        b, "project_maue_leaf_list1", npi, ch, nt, "pair_start",
        has_rev_pair=int(hr), has_delta_csr=int(hd), r1_n_comp=int(r1n),
        stab_alpha=float(sa), list1_tgt=l1t[:npi], list1_src=l1s[:npi],
        rev_pair_idx=rpi[:npi] if (int(hr) and rpi.size >= npi) else l1t[:npi],
        leaf_ranks=lr, leaf_starts=ls, leaf_ends=le, aq_starts=aqs, aq_ends=aqe,
        aq_xyz=aqx.reshape(-1, 3), cproj_offsets=co, cproj0=c0.ravel(),
        cproj1=c1.ravel(), cproj2=c2.ravel(), d_indptr=dip, d_indices=dix,
        d_data=ddt, q_flat=qf.ravel(), q_offsets=qo, sv_proj_flat=svf.ravel(),
        sv_proj_offsets=svo if (int(r1n) > 0 and svo.size >= ls.size) else ls,
        tr_ws=np.empty(max(1, ch * 3 * rp)), list1_out=out.reshape(npi, rp, rp),
    )


def _h_proj_maue_diag(
    b: Any, nl: int, ls: Any, le: Any, aqs: Any, aqe: Any, aqx: Any, rp: Any,
    ci: Any, v0: Any, v1: Any, v2: Any, hd: int, dip: Any, dix: Any, ddt: Any,
    r1n: int, sa: float, svf: Any, svo: Any, doff: Any, d_out: Any, nt: int,
) -> None:
    nl = int(nl)
    if nl <= 0:
        return
    mnb, ch = max(1, int(np.max(le[:nl] - ls[:nl]))), min(nl, _CHUNK_PAIRS)
    _run_chunks(
        b, "project_maue_leaf_diag_sparse", nl, ch, nt, "leaf_start",
        has_delta_csr=int(hd), r1_n_comp=int(r1n), stab_alpha=float(sa),
        max_nb=mnb, leaf_starts=ls[:nl], leaf_ends=le[:nl], aq_starts=aqs[:nl],
        aq_ends=aqe[:nl], aq_xyz=aqx.reshape(-1, 3), c_row_ptr=rp, c_col_idx=ci,
        c_v0=v0, c_v1=v1, c_v2=v2, d_indptr=dip, d_indices=dix, d_data=ddt,
        sv_leaf_flat=svf.ravel(),
        sv_leaf_offsets=svo[:nl] if (int(r1n) > 0 and svo.size >= nl) else ls[:nl],
        diag_offsets=doff[:nl], acc_ws=np.empty(ch * 3 * mnb),
        diag_out=d_out.ravel(),
    )


def _run_lu_lir(
    b: Any, stage: str, ic: bool, n: int, szv: Any, osv: Any, oev: Any, io: Any,
    oo: Any, inm: Any, outa: Any, flags: Any, sym: int, nt: int,
    nrp: np.ndarray | None = None,
) -> None:
    dt, szp = _dt(ic), np.maximum(szv, 0)
    nnp = szp * szp
    costs = nnp if nrp is None else (nnp + nrp)
    fn = b[_sn(stage, ic)]
    with thread_scope(int(nt)):
        for b0, b1 in _chunks(costs, 1024 * 1024):
            fn(
                blk_start=b0, n_chunk=b1 - b0, blk_sizes=szv, own_starts=osv,
                own_ends=oev, in_offsets=io[:n], out_offsets=oo[:n],
                ws_in_offsets=_ws_offs(nnp, b0, b1),
                ws_out_offsets=(
                    np.zeros(b1 - b0, np.int64)
                    if nrp is None else _ws_offs(nrp, b0, b1)
                ),
                ws_piv_offsets=_ws_offs(szp, b0, b1), in_mats=inm.ravel(),
                lu_work=np.empty(max(1, int(np.sum(nnp[b0:b1]))), dt),
                rhs_work=(
                    np.empty(1, dt) if nrp is None
                    else np.empty(max(1, int(np.sum(nrp[b0:b1]))), dt)
                ),
                piv_work=np.empty(max(1, int(np.sum(szp[b0:b1]))), np.int64),
                out_arr=outa.ravel(), status_flags=flags[:n], symmetrize=int(sym),
            )


def _h_inv_blocks(
    b: Any, nb: int, sizes: Any, offs: Any, in_b: Any, out_i: Any, flags: Any,
    sym: int, nt: int,
) -> None:
    nb = int(nb)
    if nb <= 0:
        return
    ic = bool(np.iscomplexobj(in_b) or np.iscomplexobj(out_i))
    dt, szv, symb = _dt(ic), sizes[:nb], bool(int(sym))
    mk, xk = int(np.min(szv)), int(np.max(szv))
    if (mk == xk and 1 <= mk <= _SMALL_K
            and np.array_equal(offs[:nb], np.arange(nb, dtype=np.int64) * mk**2)):
        a3 = in_b[: nb * mk * mk].reshape(nb, mk, mk)
        aw = as_rc(0.5 * (a3 + np.swapaxes(a3, 1, 2)) if symb else a3, ic)
        o3, info = out_i[: nb * mk * mk].reshape(nb, mk, mk), np.zeros(nb, np.int64)
        with thread_scope(int(nt)):
            if symb and not ic:
                _lp.compiled_small_cholesky_inv(mk)(
                    A=aw, b=np.broadcast_to(np.eye(mk), (nb, mk, mk)).copy(),
                    out=o3, info=info,
                )
                bad = np.nonzero(info != 0)[0]
                if bad.size > 0:
                    sa = as_f64(aw[bad])
                    so, si = np.empty_like(sa), np.zeros(bad.size, np.int64)
                    _lp.compiled_small_inv(mk, dt.str)(A=sa, out=so, info=si)
                    o3[bad], info[bad] = so, si
            else:
                _lp.compiled_small_inv(mk, dt.str)(A=aw, out=o3, info=info)
        if symb:
            o3[:] = 0.5 * (o3 + np.swapaxes(o3, 1, 2))
        flags[:nb] = np.where(
            (info == 0) & np.all(np.isfinite(o3), axis=(1, 2)), 0, 1,
        ).astype(np.int32)
        return
    _run_lu_lir(
        b, "batch_invert_blocks", ic, nb, szv, szv, szv, offs, offs, in_b, out_i,
        flags, sym, nt,
    )


def _h_ras_rows(
    b: Any, npi: int, sizes: Any, osa: Any, oea: Any, io: Any, oo: Any,
    inm: Any, outr: Any, flags: Any, nt: int,
) -> None:
    npi = int(npi)
    if npi <= 0:
        return
    ic = bool(np.iscomplexobj(inm) or np.iscomplexobj(outr))
    dt, szv, osv, oev = _dt(ic), sizes[:npi], osa[:npi], oea[:npi]
    nov = oev - osv
    mn, xn, mo, xo = (
        int(np.min(szv)), int(np.max(szv)), int(np.min(nov)), int(np.max(nov)),
    )
    if (mn == xn and mo == xo and 1 <= mn <= _SMALL_K and 1 <= mo <= _SMALL_RAS
            and np.array_equal(io[:npi], np.arange(npi, dtype=np.int64) * mn**2)
            and np.array_equal(
                oo[:npi], np.arange(npi, dtype=np.int64) * (mo * mn),
            )):
        at = as_rc(
            np.swapaxes(inm[: npi * mn * mn].reshape(npi, mn, mn), 1, 2), ic,
        )
        rhs = np.zeros((npi, mn, mo), dtype=dt)
        rhs[
            np.arange(npi)[:, None], osv[:, None] + np.arange(mo)[None, :],
            np.arange(mo)[None, :],
        ] = 1.0
        sol, info = np.empty_like(rhs), np.zeros(npi, np.int64)
        with thread_scope(int(nt)):
            fn = _lp.compiled_small_lu_solve(mn, mo, dt.str)
            if mo == 1:
                fn(A=at, b=rhs[:, :, 0].copy(), out=sol[:, :, 0], info=info)
            else:
                fn(A=at, b=rhs, out=sol, info=info)
        o3 = outr[: npi * mo * mn].reshape(npi, mo, mn)
        o3[:] = np.swapaxes(sol, 1, 2)
        flags[:npi] = np.where(
            (info == 0) & np.all(np.isfinite(o3), axis=(1, 2)), 0, 1,
        ).astype(np.int32)
        return
    _run_lu_lir(
        b, "batch_ras_own_rows", ic, npi, szv, osv, oev, io, oo, inm, outr, flags,
        0, nt, np.maximum(szv, 0) * np.maximum(nov, 0),
    )


def _h_skel_id(
    b: Any, nb: int, dim: int, sd: int, npoly: int, mi: Any, ps: Any, pe: Any,
    px: Any, tol: float, me: float, mr: int, sc: int, ork: Any, osk: Any,
    io: Any, oit: Any, ome: Any, nt: int,
) -> None:
    nb = int(nb)
    if nb <= 0:
        if ome.size > 0:
            ome[0] = 0.0
        return
    di, m, sa, ea = int(dim), max(1, int(npoly)), ps[:nb], pe[:nb]
    cnts = np.maximum(ea - sa, 0)
    mns, pf, mif = cnts * m, px.ravel(), mi.ravel()
    os2, obm = osk.reshape(nb, int(sc)), np.zeros(nb)
    with thread_scope(int(nt)):
        for b0, b1 in _chunks(32 * mns + 40 * cnts, 8 * 1024**2):
            cs, ce = sa[b0:b1], ea[b0:b1]
            ne = ce > cs
            hp = bool(np.any(ne))
            bp, ph = (int(np.min(cs[ne])), int(np.max(ce[ne]))) if hp else (0, 0)
            cp, cm = max(1, ph - bp), max(1, int(np.sum(mns[b0:b1])))
            b["batched_bounded_skel_id"](
                dim=di, s_deg=int(sd), n_poly=int(npoly), tol=float(tol),
                max_entry=float(me), max_rank=int(mr), multi_idx=mif,
                pts_starts=np.where(ne, cs - bp, 0).astype(sa.dtype, copy=False),
                pts_ends=np.where(ne, ce - bp, 0).astype(ea.dtype, copy=False),
                pts_xyz=pf[bp * di : ph * di] if hp and ph > bp else np.zeros(di),
                mn_offsets=_ws_offs(mns, b0, b1), a0_ws=np.empty(cm),
                work_ws=np.empty(cm), t_mat_ws=np.empty(cm), t_cand_ws=np.empty(cm),
                cn2_ws=np.empty(cp), cn2_orig_ws=np.empty(cp),
                piv_ws=np.empty(cp, np.int64), piv_init_ws=np.empty(cp, np.int64),
                cand_piv_ws=np.empty(cp, np.int64), out_ranks=ork[b0:b1],
                out_skel_idx=os2[b0:b1], interp_offsets=io[b0:b1],
                out_interp=oit.ravel(), out_box_max=obm[b0:b1],
            )
    if ome.size > 0:
        ome[0] = float(np.max(obm))


_PROJ_L1_DISPATCH: Any = _h_proj_l1_common

_HANDLERS: dict[str, Callable[..., Any]] = {
    "mg_batched_leaf_topo_bfs_i32": _h_topo_bfs,
    "mg_extract_leaf_curl_csr_f64": _h_extract_curl,
    "mg_csr_gs_sweep_f64": _h_csr_gs,
    "mg_apply_vertex_sheet_block_f64": _h_vsheet,
    "mg_apply_leaf_block_jacobi_f64": (
        lambda b, nl, st, en, io, idt, om, rhs, out, nt: _h_leaf_sm(
            b, "leaf_block_jacobi", int(nl), st, en,
            np.zeros(max(int(nl), 0), np.int32), io, idt,
            np.zeros(max(int(nl), 0) + 1, np.int64), DUMMY_I64,
            np.zeros(max(int(nl), 0), np.int64), None, om, rhs, out, nt,
        )
    ),
    "mg_apply_leaf_ras_f64": lambda b, *a: _h_leaf_sm(b, "leaf_ras", *a),
    "mg_leaf_curl_spmm_f64": _h_curl_spmm,
    "mg_compute_block_norms_f64": _h_norms,
    "mg_eval_tri_near_pairs_f64": (
        lambda b, fc, p, bt, gm, npi, nq, nh, pt, ps, tx, hx, hn, hw, lh, o, nt, *,
        a_inv=None, aniso_pref=0.0: _h_tri_near_common(
            b, "eval_tri_near_pairs", fc, p, 1.0, 0.0, bt, gm, npi, nq, nh, pt,
            ps, tx, hx, hn, hw, lh, o, nt, a_inv, aniso_pref,
        )
    ),
    "mg_eval_maue_pairs_f64": _h_maue_pairs,
    "mg_eval_vec_tri_near_pairs_f64": (
        lambda b, vf, mu, nu, bt, gm, *a: _h_tri_near_common(
            b, "eval_vec_tri_near_pairs", vf, 0.0, mu, nu, bt, gm, *a,
        )
    ),
    "mg_eval_vec_leaf_pairs_f64": _h_vec_leaf,
    "mg_eval_list2_scalar_f64": _h_l2_scalar,
    "mg_eval_list2_vec_f64": _h_l2_vec,
    "mg_project_leaf_list1": (
        lambda b, dim, fc, p, al, bt, gm, uws, ai, ap, *a: _PROJ_L1_DISPATCH(
            b, _sn("project_leaf_list1", bool(np.iscomplexobj(a[-2]))),
            bool(np.iscomplexobj(a[-2])), dim, fc, p, 1.0, 0.0, al, bt, gm, 0.0,
            uws, ai, ap, *a, 1, _CHUNK_SCALAR,
        )
    ),
    "mg_project_vec_leaf_list1_f64": (
        lambda b, vf, mu, nu, al, bt, gm, r1a, uws, npi, rp, l1t, l1s, ls, le,
        xyz, *a, dim=3: _PROJ_L1_DISPATCH(
            b, "project_vec_leaf_list1", False, dim, vf, 0.0, mu, nu, al, bt, gm,
            r1a, uws, None, 0.0, npi, rp, l1t, l1s, ls, le, xyz, 1, *a, int(dim),
            _CHUNK_PAIRS,
        )
    ),
    "mg_project_maue_leaf_list1_f64": _h_proj_maue_l1,
    "mg_project_maue_leaf_diag_sparse_f64": _h_proj_maue_diag,
    "mg_batch_invert_blocks_f64": _h_inv_blocks,
    "mg_batch_ras_own_rows_f64": _h_ras_rows,
    "mg_batched_bounded_skel_id_f64": _h_skel_id,
}


class OmgBieHelperLibrary:
    """Pure-Loopty ``StageBundle`` + ``loopty.linalg`` facade for OMG-BIE."""

    def __init__(self, bundle: Any) -> None:
        """Bind compiled Loopty :class:`~loopty.StageBundle`."""
        self._bundle = bundle

    @property
    def path(self) -> Path | None:
        """Return shared-library path of the compiled ``StageBundle`` if present."""
        p = getattr(self._bundle, "path", None)
        return Path(p) if p is not None else None

    @property
    def manifest(self) -> Any:
        """Return ``None`` (no external C module; all kernels are Loopty LIR)."""
        return None

    @property
    def stage_bundle(self) -> Any:
        """Return the compiled Loopty ``StageBundle`` handle."""
        return self._bundle

    def mg_set_omp_threads(self, n_threads: int) -> None:
        """Configure OpenMP threads via :func:`loopty.runtime.set_num_threads`."""
        if n_threads > 0:
            _loopty_set_num_threads(int(n_threads))

    def __getattr__(self, name: str) -> Any:
        """Dispatch table-registered ``mg_*`` stage wrappers onto the bundle."""
        h = _HANDLERS.get(name)
        if h is None:
            raise AttributeError(name)
        b = self._bundle
        return lambda *args, **kwargs: h(b, *args, **kwargs)


def load_omg_bie_aot_helpers() -> OmgBieHelperLibrary | None:
    """Compile (once, disk-cached) and return the pure-Loopty OMG facade."""
    if not _STATE["f_init"]:
        with _LOCK:
            if not _STATE["f_init"]:
                b = load_omg_bie_stage_bundle()
                _STATE["fac"] = OmgBieHelperLibrary(b) if b is not None else None
                _STATE["f_init"] = True
    return _STATE["fac"]


def omg_bie_aot_helpers_available() -> bool:
    """Return ``True`` when the Loopty ``StageBundle`` OMG helpers load."""
    return load_omg_bie_aot_helpers() is not None
