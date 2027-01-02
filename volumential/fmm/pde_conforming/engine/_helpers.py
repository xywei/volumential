# SPDX-License-Identifier: MIT
"""Shared dataclasses, constants, and orbit-projection helpers."""

from __future__ import annotations

import logging
import math
import os
import sys
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

import numpy as np

from volumential.fmm.pde_conforming._orbit_fold import wants_orbit_fold
from volumential.fmm.pde_conforming._projected_cache import (
    OrbitResidentProjectedTables,
    _ensure_real_if_needed,
    _project_bilinear,
    _self_particular_term,
)
from volumential.fmm.pde_conforming.basis import _ParitySparseMatrixDev
from volumential.fmm.pde_conforming.config import _ParsedPDEKernel
from volumential.fmm.pde_conforming.kernels import (
    PDEList1CPUPlan,
    PDEList1GPUPlan,
    PDEList1OrbitPlan,
    PDEList1StreamPlan,
    PDEList1SVDFactors,
    _choose_gpu_gemm_list1_params,
    pad_2d_host_for_gemm,
    run_dense_gemm_gpu,
)
from volumential.tables.list1 import _list1_eval_dtype
from volumential.tables.table import _table_data_fingerprint


if TYPE_CHECKING:
    import pyopencl as cl
    import pyopencl.array

logger = logging.getLogger("volumential.fmm.pde_conforming.engine")
_PACKAGE_DIR = os.path.dirname(
    os.path.dirname(os.path.dirname(os.path.dirname(__file__)))
)
_MAX_NODE_LEBESGUE = 100.0
_C = np.ascontiguousarray


def _is_cl_array(obj: Any) -> bool:
    cla_mod = sys.modules.get("pyopencl.array")
    arr_cls = getattr(cla_mod, "Array", None) if cla_mod is not None else None
    return arr_cls is not None and isinstance(obj, arr_cls)


def _require_pyopencl() -> tuple[Any, Any]:
    try:
        import pyopencl as cl_mod
        import pyopencl.array as cla_mod
    except ImportError as exc:
        raise ImportError(
            "Install volumential[gpu] for OpenCL PDE-conforming engine "
            "support (optional dependency 'pyopencl' is not installed)."
        ) from exc
    return cl_mod, cla_mod


def _merge_events(queue: Any, *arrays: Any, extra: Sequence[Any] = ()) -> Any:
    cl, _ = _require_pyopencl()
    evts = list(dict.fromkeys([
        *(e for e in extra if e is not None),
        *(e for a in arrays if a is not None for e in getattr(a, "events", ())),
    ]))
    return evts[0] if len(evts) == 1 else cl.enqueue_marker(queue, wait_for=evts)


def _check_fp16_leaf_range(
    policy: Any, f_host: np.ndarray, n_rows: int, n_q: int
) -> tuple[bool, float | None, str | None]:
    dr = policy.check_dynamic_range(f_host.reshape(n_rows, n_q), per_box=True)
    if not dr.fp16_safe and policy.allow_fallback:
        if not dr.fp32_safe:
            raise OverflowError(
                f"PDE-conforming FP16/FP32 leaf input failed dynamic-range "
                f"check ({dr.reason}; max_abs={dr.max_abs:.3e}); "
                "re-run with precision='fp64' or rescale input density"
            )
        return False, dr.safety_margin, dr.reason or "fp16_dynamic_range_exceeded"
    return True, dr.safety_margin, None


def _get_max_node_lebesgue() -> float:
    pkg = sys.modules.get("volumential.fmm.pde_conforming.engine")
    return float(getattr(pkg, "_MAX_NODE_LEBESGUE", _MAX_NODE_LEBESGUE))


def _get_wants_orbit_fold() -> Callable[..., bool]:
    pkg = sys.modules.get("volumential.fmm.pde_conforming.engine")
    return getattr(pkg, "wants_orbit_fold", wants_orbit_fold)


class _PDEConformingFallbackError(RuntimeError):
    """Raised during setup when an accuracy check rejects compressed List 1."""


@dataclass(frozen=True)
class _PDEList1Plan:
    """Minimal List 1 CSR geometry retained on device by PDE-conforming engines."""

    n_active_boxes: int
    n_tboxes: int
    n_pairs: int
    csr_starts_dev: pyopencl.array.Array | None
    pair_sbox_dev: pyopencl.array.Array | None


@dataclass
class _TargetKernelState:
    """Precomputed compressed List 1, local ``u_p``, and L2P state per kernel."""

    parsed: _ParsedPDEKernel
    plan: _PDEList1Plan
    n_comp_cases: int
    T_cases_T_dev: pyopencl.array.Array | dict[int, pyopencl.array.Array] | None
    T_cases_T_host: np.ndarray | dict[int, np.ndarray] | None
    pair_cid_dev: pyopencl.array.Array | None
    pair_scale_dev: pyopencl.array.Array | None
    disp_w_src_dev: pyopencl.array.Array | None
    disp_source_factor_dev: pyopencl.array.Array | None
    S_up_oct_unit: _ParitySparseMatrixDev | None
    tbox_up_scale_dev: pyopencl.array.Array | None
    S_up_oct_by_lev: dict[int, _ParitySparseMatrixDev]
    l2p_by_lev: dict[int, dict[str, Any]]
    gpu_plan: PDEList1GPUPlan | None = None
    cpu_plan: PDEList1CPUPlan | None = None
    stream_plan: PDEList1StreamPlan | None = None
    svd_factors: PDEList1SVDFactors | None = None
    T_cases_fp16_bits: dict[int, pyopencl.array.Array | np.ndarray] | None = None
    T_cases_fp16_scales: dict[int, pyopencl.array.Array | np.ndarray] | None = None
    orbit_tables: OrbitResidentProjectedTables | None = None
    orbit_plan: PDEList1OrbitPlan | None = None


def _resolve_list1_traversal_arrays(
    trav: Any, tree: Any, queue: cl.CommandQueue, traversal_mode: str,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, pyopencl.array.Array]:
    from volumential._runtime.traversal import (
        NativeTreeGeometry,
        _pairs_to_csr,
        build_traversal_plan,
    )
    from volumential.fmm.native_driver import NativeTraversalAdapter

    _, cla = _require_pyopencl()
    to_np = lambda r, dt: _C(  # noqa: E731
        r.get(queue) if hasattr(r, "get") else np.asarray(r), dtype=dt
    )
    if isinstance(trav, NativeTraversalAdapter) or traversal_mode != "boxtree":
        if isinstance(trav, NativeTraversalAdapter):
            tboxes_h = _C(trav._structural_host["target_boxes"], dtype=np.int32)
            plan = trav.plan
        else:
            t_mode: Any = traversal_mode
            plan = build_traversal_plan(
                NativeTreeGeometry.from_boxtree(tree, queue=queue),
                mode=t_mode, queue=None,
            )
            tboxes_h = to_np(trav.target_boxes, np.int32)
        l1_t, l1_s = plan.query_list1_pairs(queue=None)
        _, nstarts_h, nlists_h = _pairs_to_csr(tboxes_h, l1_t, l1_s)
        ns_h, nl_h = _C(nstarts_h, np.int64), _C(nlists_h, np.int32)
        return tboxes_h, ns_h, nl_h, cla.to_device(queue, nl_h)

    tboxes_h = to_np(trav.target_boxes, np.int32)
    nstarts_h = to_np(trav.neighbor_source_boxes_starts, np.int64)
    nlists_raw = trav.neighbor_source_boxes_lists
    nlists_h = to_np(nlists_raw, np.int32)
    nlists_dev = (
        nlists_raw if _is_cl_array(nlists_raw) else cla.to_device(queue, nlists_h)
    )
    return tboxes_h, nstarts_h, nlists_h, nlists_dev


def _gauss_probe(
    rng: np.random.Generator, shape: tuple[int, int], is_cplx: bool, work_dt: Any
) -> np.ndarray:
    arr = rng.standard_normal(shape)
    if is_cplx:
        arr = (arr + 1j * rng.standard_normal(shape)) * (1.0 / math.sqrt(2.0))
    return arr.astype(work_dt, copy=False)


def _zero_svd_result(
    n_rows: int, work_dt: Any
) -> tuple[np.ndarray, np.ndarray, int]:
    return np.zeros((n_rows, 0), work_dt), np.zeros((0, n_rows), work_dt), 0


def _coerce_real_if_real_dtype(
    mat: np.ndarray, target_dtype: np.dtype[Any], *, label: str = "matrix"
) -> np.ndarray:
    dt = np.dtype(target_dtype)
    if dt.kind == "c" or not np.iscomplexobj(mat):
        return mat
    return (
        _C(np.real(mat), dtype=np.float64) if mat.size == 0
        else _ensure_real_if_needed(mat, dt, label)
    )


def _factorize_orbit_low_rank(
    Mc: np.ndarray, sw_tbl: np.ndarray | None = None, *,
    inv_scale_factor: float, svd_tol: float, svd_rank_ratio: float,
    n_src: int, n_tgt_H: int,
) -> tuple[np.ndarray, np.ndarray, int] | None:
    denom = int(n_src) + int(n_tgt_H)
    if denom <= 0 or Mc.size == 0:
        return None
    r_max = (
        int(math.ceil(float(svd_rank_ratio) * int(n_src) * int(n_tgt_H) / denom)) - 1
    )
    if r_max <= 0:
        return None
    if np.iscomplexobj(Mc) and float(np.max(np.abs(np.imag(Mc)))) == 0.0:
        Mc = _C(np.real(Mc), dtype=np.float64)
    n_rows, n_cols = int(Mc.shape[0]), int(Mc.shape[1])
    w_dt = np.complex128 if np.iscomplexobj(Mc) else np.float64
    use_l2 = sw_tbl is not None and n_rows == n_cols == int(sw_tbl.shape[0])
    w_mat = (
        _C((Mc.astype(w_dt, copy=False) / sw_tbl[:, None]) * sw_tbl[None, :])
        if use_l2 and sw_tbl is not None else _C(Mc, dtype=w_dt)
    )
    k_rand = r_max + 20
    use_rand = k_rand < int(0.75 * min(n_rows, n_cols))
    if use_rand:
        rng, is_c = np.random.default_rng(20260801), w_dt == np.complex128
        q_mat, _ = np.linalg.qr(
            w_mat @ _gauss_probe(rng, (n_cols, k_rand), is_c, w_dt), mode="reduced"
        )
        p_full = w_mat @ _gauss_probe(rng, (n_cols, 4), is_c, w_dt)
        if (p_norm := float(np.linalg.norm(p_full))) == 0.0:
            return _zero_svd_result(n_rows, w_dt)
        res = float(np.linalg.norm(p_full - q_mat @ (q_mat.conj().T @ p_full)))
        if res > 1000.0 * float(svd_tol) * p_norm:
            return None
        qz, _ = np.linalg.qr(w_mat.conj().T @ q_mat, mode="reduced")
        q_mat, _ = np.linalg.qr(w_mat @ qz, mode="reduced")
        r_b = np.asarray(np.linalg.qr((q_mat.conj().T @ w_mat).conj().T, mode="r"))
        u_b, s_v, _ = np.linalg.svd(r_b.conj().T, full_matrices=False)
    else:
        q_mat = None
        u_b, s_v, _ = np.linalg.svd(w_mat, full_matrices=False)
    if s_v.size == 0 or float(s_v[0]) == 0.0:
        return _zero_svd_result(n_rows, w_dt)
    cut = 0.5 * float(svd_tol) * float(s_v[0])
    rv = int(np.sum(s_v > cut))
    if rv > r_max or (use_rand and float(s_v[-1]) > cut):
        return None
    u_r = q_mat @ u_b[:, :rv] if q_mat is not None else u_b[:, :rv]
    if use_l2 and sw_tbl is not None:
        return (
            _C((inv_scale_factor * sw_tbl[:, None]) * u_r),
            _C(u_r.conj().T / sw_tbl[None, :]), rv,
        )
    return _C(inv_scale_factor * u_r), _C(u_r.conj().T), rv


def _init_gpu_proj_bufs(
    queue: Any, alloc: Any, cla: Any, cand_dt: np.dtype[Any],
    n_q: int, n_src: int, n_tgt_H: int, V_src: np.ndarray,
) -> tuple[tuple[int, int, int, int, int], int, np.dtype[Any], dict[str, Any]] | None:
    if cand_dt not in (np.dtype(np.float64), np.dtype(np.complex128)):
        return None
    cp = _choose_gpu_gemm_list1_params(
        queue, n_q, max(n_q, n_src, n_tgt_H), cand_dt, allow_small_gpu=True
    )
    if cp is None or cp[0] * cp[1] != cp[2] * cp[3] or (cp[0] * cp[1]) % cp[4] != 0:
        return None
    tile = cp[0] * cp[1]
    pad = lambda n: ((n + tile - 1) // tile) * tile  # noqa: E731
    nq_p, ns_p, nt_p = pad(n_q), pad(n_src), pad(n_tgt_H)
    em = lambda sh: cla.empty(queue, sh, dtype=cand_dt, allocator=alloc)  # noqa: E731
    return cp, tile, cand_dt, {
        "mc": em((nq_p, nq_p)), "vt": em((ns_p, nq_p)), "pt": em((nq_p, nt_p)),
        "tmp": em((nq_p, nt_p) if n_tgt_H <= n_src else (ns_p, nq_p)),
        "out": em((ns_p, nt_p)), "vt_h": np.zeros((ns_p, nq_p), cand_dt),
        "pt_h": np.zeros((nq_p, nt_p), cand_dt), "v_cast": _C(V_src.T, cand_dt),
    }


def _project_orbit_cases(
    queue: cl.CommandQueue, allocator: Any, *,
    keys_by_orbit: dict[tuple[int, int], list[tuple[int, int, int]]],
    unpack_orbit_matrix: Callable[[int, int], np.ndarray],
    orbit_meta: Any, c_to_tbl: np.ndarray, V_src: np.ndarray,
    P_H_base_unit: np.ndarray | None, P_H_base_by_lev: dict[int, np.ndarray],
    is_homogeneous: bool, self_cids: set[int], tables: Sequence[Any],
    S_up_unit_by_alpha: dict[Any, tuple[np.ndarray, np.ndarray]],
    S_up_lev_by_alpha: dict[tuple[int, Any], tuple[np.ndarray, np.ndarray]],
    d_alpha: Any, d_sgn: float, up_pow: int, inv_scale_factor: float,
    T_cases_T_host: np.ndarray | None, use_gpu_gemm: bool,
    sw_tbl: np.ndarray | None = None,
    R_H_base_unit: np.ndarray | None = None,
    R_H_base_by_lev: dict[int, np.ndarray] | None = None,
    svd_tol: float | None = None, svd_rank_ratio: float = 0.65,
    svd_factors_out: dict[int, tuple[np.ndarray, np.ndarray]] | None = None,
    dense_cases_out: dict[int, np.ndarray] | None = None,
    n_tgt_H_override: int | None = None,
    out_dtype_override: np.dtype[Any] | None = None,
) -> bool:
    n_q, n_src = int(V_src.shape[0]), int(V_src.shape[1])
    if T_cases_T_host is not None:
        n_tgt_H, out_dt = int(T_cases_T_host.shape[2]), T_cases_T_host.dtype
    else:
        assert n_tgt_H_override is not None and out_dtype_override is not None
        n_tgt_H, out_dt = int(n_tgt_H_override), np.dtype(out_dtype_override)

    ar_nq, self_proj = np.arange(n_q, dtype=np.int64), {}
    gpu_en, used_gpu, tile = bool(use_gpu_gemm) and n_q >= 216, False, 0
    g_par: tuple[int, int, int, int, int] | None = None
    o_dt: np.dtype[Any] | None = None
    g_bufs: dict[str, Any] = {}
    cl, cla = _require_pyopencl() if use_gpu_gemm else (None, None)
    svd_kw = {
        "inv_scale_factor": inv_scale_factor,
        "svd_tol": 0.0 if svd_tol is None else float(svd_tol),
        "svd_rank_ratio": float(svd_rank_ratio), "n_src": n_src, "n_tgt_H": n_tgt_H,
    }
    use_rh = R_H_base_unit is not None if is_homogeneous else bool(R_H_base_by_lev)

    def _inv_p(cid: int) -> np.ndarray:
        ip = np.empty(n_q, dtype=np.int64)
        ip[orbit_meta.case_fwd_perm[cid][c_to_tbl]] = ar_nq
        return ip

    def _p_h(tlv: int) -> np.ndarray:
        p = P_H_base_unit if is_homogeneous else P_H_base_by_lev[tlv]
        assert p is not None
        return p

    def _emit_svd(
        ik: int, ip: np.ndarray, al: np.ndarray, bl: np.ndarray, m1: np.ndarray
    ) -> None:
        assert svd_factors_out is not None
        svd_factors_out[ik] = (
            _C(V_src[ip, :].T @ al, dtype=out_dt), _C(bl @ m1, dtype=out_dt)
        )

    try:
        for (tlev, oid), orbit_items in keys_by_orbit.items():
            lbl = f"near-field orbit matrix (tlev={tlev}, oid={oid})"
            Mc: np.ndarray | None = _coerce_real_if_real_dtype(
                unpack_orbit_matrix(tlev, oid), out_dt, label=lbl
            )
            dense_items = orbit_items
            is_self = any(cid in self_cids for _, _, cid in orbit_items)
            if svd_tol is not None and not is_self and svd_factors_out is not None:
                assert Mc is not None
                if use_rh and orbit_items:
                    by_lv: dict[int | None, list[tuple[int, int, int]]] = {}
                    for it in orbit_items:
                        by_lv.setdefault(None if is_homogeneous else it[1], []).append(
                            it
                        )
                    dense_items = []
                    for grp in by_lv.values():
                        i0, lv0, c0 = grp[0]
                        pu, ip0 = _p_h(lv0), _inv_p(c0)
                        ru = (
                            R_H_base_unit if is_homogeneous
                            else (R_H_base_by_lev or {})[lv0]
                        )
                        assert ru is not None
                        m1_0 = Mc @ pu[:, ip0].T
                        osvd = _factorize_orbit_low_rank(m1_0 @ ru.T, None, **svd_kw)
                        if osvd is None and sw_tbl is not None:
                            osvd = _factorize_orbit_low_rank(Mc, sw_tbl, **svd_kw)
                        if osvd is None:
                            dense_items.extend(grp)
                            continue
                        al, bl, _ = osvd
                        _emit_svd(i0, ip0, al, bl, m1_0)
                        for ik, _, cid in grp[1:]:
                            ip = _inv_p(cid)
                            _emit_svd(ik, ip, al, bl, Mc @ pu[:, ip].T)
                elif (
                    sw_tbl is not None and orbit_items
                    and (osvd := _factorize_orbit_low_rank(Mc, sw_tbl, **svd_kw))
                ):
                        al, bl, _ = osvd
                        for ik, tlv, cid in dense_items:
                            ip = _inv_p(cid)
                            _emit_svd(ik, ip, al, bl, Mc @ _p_h(tlv)[:, ip].T)
                        dense_items = []
                if not dense_items:
                    Mc = None
                    continue

            if gpu_en and g_par is None and dense_items:
                assert Mc is not None
                cdt = np.dtype(np.result_type(
                    Mc.dtype, V_src.dtype, _p_h(dense_items[0][1]).dtype
                ))
                if (gi := _init_gpu_proj_bufs(
                    queue, allocator, cla, cdt, n_q, n_src, n_tgt_H, V_src
                )) is not None:
                    g_par, tile, o_dt, g_bufs = gi
                else:
                    gpu_en = False

            if g_par is not None:
                assert Mc is not None and o_dt is not None
                g_bufs["mc"].set(
                    pad_2d_host_for_gemm(Mc, tile, tile, o_dt), queue=queue
                )
                if used_gpu:
                    Mc = None

            ext_p = float(tables[tlev].source_box_extent) ** up_pow
            for ik, tlv, cid in dense_items:
                ip, pu = _inv_p(cid), _p_h(tlv)
                R_T: np.ndarray | None = None
                if g_par is not None:
                    assert cl is not None
                    g_bufs["vt_h"][:n_src, :n_q] = g_bufs["v_cast"][:, ip]
                    g_bufs["pt_h"][:n_q, :n_tgt_H] = pu[:, ip].T
                    g_bufs["vt"].set(g_bufs["vt_h"], queue=queue)
                    g_bufs["pt"].set(g_bufs["pt_h"], queue=queue)
                    try:
                        a1, b1, a2, b2 = (
                            ("mc", "pt", "vt", "tmp") if n_tgt_H <= n_src
                            else ("vt", "mc", "tmp", "pt")
                        )
                        ev = run_dense_gemm_gpu(
                            queue, g_bufs[a1], g_bufs[b1], g_bufs["tmp"], g_par
                        )
                        ev = run_dense_gemm_gpu(
                            queue, g_bufs[a2], g_bufs[b2], g_bufs["out"],
                            g_par, wait_for=[ev],
                        )
                        ev.wait()
                        R_T = g_bufs["out"].get(queue=queue)[:n_src, :n_tgt_H]
                        used_gpu, Mc = True, None
                    except cl.LogicError as exc:
                        if exc.code not in (
                            cl.status_code.INVALID_WORK_GROUP_SIZE,
                            cl.status_code.INVALID_WORK_ITEM_SIZE,
                        ):
                            raise
                        g_par, gpu_en = None, False
                        if Mc is None:
                            Mc = _coerce_real_if_real_dtype(
                                unpack_orbit_matrix(tlev, oid), out_dt, label=lbl
                            )
                if R_T is None:
                    assert Mc is not None
                    R_T = _project_bilinear(V_src[ip, :], Mc, pu[:, ip].T)
                if cid in self_cids:
                    fac = float(orbit_meta.case_sign[cid]) * d_sgn * ext_p
                    R_T = R_T - _self_particular_term(
                        self_proj, tlv, pu, is_homogeneous, S_up_unit_by_alpha,
                        S_up_lev_by_alpha, d_alpha, fac,
                    )
                dm = _C((inv_scale_factor * R_T).astype(out_dt, copy=False))
                if T_cases_T_host is not None:
                    T_cases_T_host[ik] = dm
                elif dense_cases_out is not None:
                    dense_cases_out[ik] = dm
            Mc = None
    finally:
        g_bufs.clear()
    return used_gpu


def _nearfield_payload_for_kernel(
    wrangler: Any, queue: cl.CommandQueue, out_knl: Any, tables: list[Any]
) -> tuple[Any, Any]:
    tbl0, eval_dt = tables[0], _list1_eval_dtype(wrangler.dtype, out_knl)
    base_knl = out_knl.get_base_kernel()
    kkw = getattr(wrangler, "kernel_extra_kwargs", None) or {}
    if (
        np.dtype(eval_dt).kind == "c" and np.dtype(wrangler.dtype).kind != "c"
        and type(base_knl).__name__ == "YukawaKernel" and int(base_knl.dim) == 3
        and not any(isinstance(v, complex) and v.imag != 0.0 for v in kkw.values())
        and all(not np.iscomplexobj(t.data) for t in tables)
    ):
        eval_dt = np.dtype(wrangler.dtype)
    try:
        from volumential.kernels.symmetry import _extract_symmetry_source_direction

        sym_dir = _extract_symmetry_source_direction(
            out_knl, wrangler.source_extra_kwargs, queue
        )
    except ImportError:
        sym_dir = None
    for tbl in tables:
        tbl.symmetry_source_direction = sym_dir
    s_key = None if sym_dir is None else tuple(np.asarray(sym_dir, float).tolist())
    key = (
        repr(out_knl), tuple(int(np.asarray(t.data).ctypes.data) for t in tables),
        tuple(int(np.asarray(t.data).size) for t in tables),
        tuple(_table_data_fingerprint(t.data) for t in tables),
        np.dtype(eval_dt).str, s_key,
    )
    return (
        wrangler._get_cached_nearfield_payload(key, queue, tbl0, tables, eval_dt),
        eval_dt,
    )


def _match_starts_to_compact(
    gidx_c: np.ndarray, starts_host: np.ndarray, full_bids: np.ndarray, n_boxes: int
) -> np.ndarray:
    mapping = np.full(n_boxes, -1, dtype=np.int32)
    if full_bids.size == 0 or gidx_c.shape[0] == 0:
        return mapping
    row_mins = np.min(gidx_c, axis=1)
    order = np.argsort(row_mins)
    s_mins, sf = row_mins[order], np.asarray(starts_host, np.int64)[full_bids]
    pos = np.searchsorted(s_mins, sf)
    in_b = pos < s_mins.size
    matched = np.zeros(full_bids.size, dtype=bool)
    matched[in_b] = s_mins[pos[in_b]] == sf[in_b]
    mapping[full_bids[matched]] = order[pos[matched]].astype(np.int32)
    return mapping


def _unwrap_single(val: Any) -> Any:
    if isinstance(val, (list, tuple)) or (
        isinstance(val, np.ndarray) and val.dtype == object
    ):
        return val[0]
    return val
