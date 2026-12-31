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


def _is_cl_array(obj: Any) -> bool:
    """Return ``True`` if *obj* is a ``pyopencl`` array without importing it."""
    cla_mod = sys.modules.get("pyopencl.array")
    arr_cls = getattr(cla_mod, "Array", None) if cla_mod is not None else None
    return arr_cls is not None and isinstance(obj, arr_cls)


def _require_pyopencl() -> tuple[Any, Any]:
    """Lazily import ``pyopencl`` and ``pyopencl.array`` for OpenCL paths."""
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
    """Return one OpenCL event covering *extra* and all events on *arrays*."""
    cl, _ = _require_pyopencl()
    evts = list(dict.fromkeys([
        *(e for e in extra if e is not None),
        *(e for a in arrays if a is not None for e in getattr(a, "events", ())),
    ]))
    return evts[0] if len(evts) == 1 else cl.enqueue_marker(queue, wait_for=evts)


def _check_fp16_leaf_range(
    policy: Any, f_host: np.ndarray, n_rows: int, n_q: int
) -> tuple[bool, float | None, str | None]:
    """Validate FP16/FP32 dynamic range for gathered leaf inputs."""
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
    """Return the active node-projection Lebesgue threshold."""
    pkg = sys.modules.get("volumential.fmm.pde_conforming.engine")
    return float(getattr(pkg, "_MAX_NODE_LEBESGUE", _MAX_NODE_LEBESGUE))


def _get_wants_orbit_fold() -> Callable[..., bool]:
    """Return the active ``wants_orbit_fold`` predicate."""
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
    """Extract List 1 CSR arrays from *trav* or native traversal."""
    from volumential._runtime.traversal import (
        NativeTreeGeometry,
        _pairs_to_csr,
        build_traversal_plan,
    )
    from volumential.fmm.native_driver import NativeTraversalAdapter

    _, cla = _require_pyopencl()
    to_np = lambda r, dt: np.ascontiguousarray(  # noqa: E731
        r.get(queue) if hasattr(r, "get") else np.asarray(r), dtype=dt
    )
    if isinstance(trav, NativeTraversalAdapter) or traversal_mode != "boxtree":
        if isinstance(trav, NativeTraversalAdapter):
            tboxes_h = np.ascontiguousarray(
                trav._structural_host["target_boxes"], dtype=np.int32
            )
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
        nstarts_h = np.ascontiguousarray(nstarts_h, dtype=np.int64)
        nlists_h = np.ascontiguousarray(nlists_h, dtype=np.int32)
        return tboxes_h, nstarts_h, nlists_h, cla.to_device(queue, nlists_h)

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
    """Draw a real or standard complex Gaussian probe matrix."""
    arr = rng.standard_normal(shape)
    if is_cplx:
        arr = (arr + 1j * rng.standard_normal(shape)) * (1.0 / math.sqrt(2.0))
    return arr.astype(work_dt, copy=False)


def _zero_svd_result(
    n_rows: int, work_dt: Any
) -> tuple[np.ndarray, np.ndarray, int]:
    """Return a rank-0 SVD projector pair."""
    return (
        np.zeros((n_rows, 0), dtype=work_dt),
        np.zeros((0, n_rows), dtype=work_dt), 0,
    )


def _coerce_real_if_real_dtype(
    mat: np.ndarray, target_dtype: np.dtype[Any], *, label: str = "matrix"
) -> np.ndarray:
    """Drop zero/roundoff imaginary part when *target_dtype* is real."""
    if np.dtype(target_dtype).kind == "c" or not np.iscomplexobj(mat):
        return mat
    if mat.size == 0:
        return np.ascontiguousarray(np.real(mat), dtype=np.float64)
    max_im = float(np.max(np.abs(np.imag(mat))))
    scale = max(float(np.max(np.abs(np.real(mat)))), 1.0)
    if max_im > 1e-12 * scale:
        raise ValueError(
            f"{label} has non-negligible imaginary part ({max_im:.2e}, "
            f"scale {scale:.2e}) for real dtype {target_dtype}"
        )
    return np.ascontiguousarray(np.real(mat), dtype=np.float64)


def _factorize_orbit_low_rank(
    Mc: np.ndarray, sw_tbl: np.ndarray | None = None, *,
    inv_scale_factor: float, svd_tol: float, svd_rank_ratio: float,
    n_src: int, n_tgt_H: int,
) -> tuple[np.ndarray, np.ndarray, int] | None:
    """Compute a truncated low-rank SVD projector for one canonical orbit."""
    denom = int(n_src) + int(n_tgt_H)
    if denom <= 0 or Mc.size == 0:
        return None
    r_max = (
        int(math.ceil(float(svd_rank_ratio) * int(n_src) * int(n_tgt_H) / denom)) - 1
    )
    if r_max <= 0:
        return None
    if np.iscomplexobj(Mc) and float(np.max(np.abs(np.imag(Mc)))) == 0.0:
        Mc = np.ascontiguousarray(np.real(Mc), dtype=np.float64)

    n_rows, n_cols = int(Mc.shape[0]), int(Mc.shape[1])
    work_dt = np.complex128 if np.iscomplexobj(Mc) else np.float64
    use_l2 = sw_tbl is not None and n_rows == n_cols == int(sw_tbl.shape[0])
    work_mat = (
        np.ascontiguousarray(
            (Mc.astype(work_dt, copy=False) / sw_tbl[:, None]) * sw_tbl[None, :]
        )
        if use_l2 and sw_tbl is not None
        else np.ascontiguousarray(Mc, dtype=work_dt)
    )
    k_rand = r_max + 20
    use_rand = k_rand < int(0.75 * min(n_rows, n_cols))
    if use_rand:
        rng, is_cplx = np.random.default_rng(20260801), work_dt == np.complex128
        q_mat, _ = np.linalg.qr(
            work_mat @ _gauss_probe(rng, (n_cols, k_rand), is_cplx, work_dt),
            mode="reduced",
        )
        p_full = work_mat @ _gauss_probe(rng, (n_cols, 4), is_cplx, work_dt)
        p_norm = float(np.linalg.norm(p_full))
        if p_norm == 0.0:
            return _zero_svd_result(n_rows, work_dt)
        res = float(np.linalg.norm(p_full - q_mat @ (q_mat.conj().T @ p_full)))
        if res > 1000.0 * float(svd_tol) * p_norm:
            return None
        qz_mat, _ = np.linalg.qr(work_mat.conj().T @ q_mat, mode="reduced")
        q_mat, _ = np.linalg.qr(work_mat @ qz_mat, mode="reduced")
        r_b = np.asarray(
            np.linalg.qr((q_mat.conj().T @ work_mat).conj().T, mode="r")
        )
        u_b, s_vals, _ = np.linalg.svd(r_b.conj().T, full_matrices=False)
    else:
        q_mat = None
        u_b, s_vals, _ = np.linalg.svd(work_mat, full_matrices=False)

    if s_vals.size == 0 or float(s_vals[0]) == 0.0:
        return _zero_svd_result(n_rows, work_dt)
    cutoff = 0.5 * float(svd_tol) * float(s_vals[0])
    r_val = int(np.sum(s_vals > cutoff))
    if r_val > r_max or (use_rand and float(s_vals[-1]) > cutoff):
        return None
    u_r = q_mat @ u_b[:, :r_val] if q_mat is not None else u_b[:, :r_val]
    if use_l2 and sw_tbl is not None:
        return (
            np.ascontiguousarray((inv_scale_factor * sw_tbl[:, None]) * u_r),
            np.ascontiguousarray(u_r.conj().T / sw_tbl[None, :]), r_val,
        )
    return (
        np.ascontiguousarray(inv_scale_factor * u_r),
        np.ascontiguousarray(u_r.conj().T), r_val,
    )


def _init_gpu_proj_bufs(
    queue: Any, alloc: Any, cla: Any, cand_dt: np.dtype[Any],
    n_q: int, n_src: int, n_tgt_H: int, V_src: np.ndarray,
) -> (
    tuple[tuple[int, int, int, int, int], int, np.dtype[Any], dict[str, Any]] | None
):
    """Allocate tiled GPU GEMM scratch buffers if *cand_dt* is eligible."""
    if cand_dt not in (np.dtype(np.float64), np.dtype(np.complex128)):
        return None
    cp = _choose_gpu_gemm_list1_params(
        queue, n_q, max(n_q, n_src, n_tgt_H), cand_dt, allow_small_gpu=True
    )
    if (
        cp is None
        or cp[0] * cp[1] != cp[2] * cp[3]
        or (cp[0] * cp[1]) % cp[4] != 0
    ):
        return None
    tile = cp[0] * cp[1]
    pad = lambda n: ((n + tile - 1) // tile) * tile  # noqa: E731
    nq_p, ns_p, nt_p = pad(n_q), pad(n_src), pad(n_tgt_H)
    tmp_sh = (nq_p, nt_p) if n_tgt_H <= n_src else (ns_p, nq_p)
    bufs = {
        "mc": cla.empty(queue, (nq_p, nq_p), dtype=cand_dt, allocator=alloc),
        "vt": cla.empty(queue, (ns_p, nq_p), dtype=cand_dt, allocator=alloc),
        "pt": cla.empty(queue, (nq_p, nt_p), dtype=cand_dt, allocator=alloc),
        "tmp": cla.empty(queue, tmp_sh, dtype=cand_dt, allocator=alloc),
        "out": cla.empty(queue, (ns_p, nt_p), dtype=cand_dt, allocator=alloc),
        "vt_h": np.zeros((ns_p, nq_p), dtype=cand_dt),
        "pt_h": np.zeros((nq_p, nt_p), dtype=cand_dt),
        "v_cast": np.ascontiguousarray(V_src.T, dtype=cand_dt),
    }
    return cp, tile, cand_dt, bufs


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
    """Project canonical orbit matrices into dense cases and/or SVD factors."""
    n_q, n_src = int(V_src.shape[0]), int(V_src.shape[1])
    if T_cases_T_host is not None:
        n_tgt_H, out_dtype = int(T_cases_T_host.shape[2]), T_cases_T_host.dtype
    else:
        assert n_tgt_H_override is not None and out_dtype_override is not None
        n_tgt_H, out_dtype = int(n_tgt_H_override), np.dtype(out_dtype_override)

    ar_nq, self_proj_cache = np.arange(n_q, dtype=np.int64), {}
    gpu_enabled, used_gpu, tile = bool(use_gpu_gemm) and n_q >= 216, False, 0
    gemm_params: tuple[int, int, int, int, int] | None = None
    orbit_dt: np.dtype[Any] | None = None
    gpu_bufs: dict[str, Any] = {}
    cl, cla = _require_pyopencl() if use_gpu_gemm else (None, None)
    svd_kw = {
        "inv_scale_factor": inv_scale_factor,
        "svd_tol": 0.0 if svd_tol is None else float(svd_tol),
        "svd_rank_ratio": float(svd_rank_ratio),
        "n_src": n_src, "n_tgt_H": n_tgt_H,
    }
    use_rh = R_H_base_unit is not None if is_homogeneous else bool(R_H_base_by_lev)

    def _inv_p(cid: int) -> np.ndarray:
        """Return inverse permutation mapping canonical GL order to table order."""
        ip = np.empty(n_q, dtype=np.int64)
        ip[orbit_meta.case_fwd_perm[cid][c_to_tbl]] = ar_nq
        return ip

    def _p_h(tlv: int) -> np.ndarray:
        """Return target harmonic projector for level *tlv*."""
        p = P_H_base_unit if is_homogeneous else P_H_base_by_lev[tlv]
        assert p is not None
        return p

    def _emit_svd(
        ik: int, ip: np.ndarray, al: np.ndarray, bl: np.ndarray, m1: np.ndarray
    ) -> None:
        """Record projected low-rank SVD factor pair for case *ik*."""
        assert svd_factors_out is not None
        svd_factors_out[ik] = (
            np.ascontiguousarray(V_src[ip, :].T @ al, dtype=out_dtype),
            np.ascontiguousarray(bl @ m1, dtype=out_dtype),
        )

    try:
        for (tlev, oid), orbit_items in keys_by_orbit.items():
            lbl = f"near-field orbit matrix (tlev={tlev}, oid={oid})"
            Mc: np.ndarray | None = _coerce_real_if_real_dtype(
                unpack_orbit_matrix(tlev, oid), out_dtype, label=lbl
            )
            dense_items = orbit_items
            is_self = any(cid in self_cids for _, _, cid in orbit_items)
            if (
                svd_tol is not None
                and not is_self
                and svd_factors_out is not None
                and orbit_items
            ):
                assert Mc is not None
                if use_rh:
                    by_lv: dict[int | None, list[tuple[int, int, int]]] = {}
                    for it in orbit_items:
                        k_lv = None if is_homogeneous else it[1]
                        by_lv.setdefault(k_lv, []).append(it)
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
                        orb_svd = _factorize_orbit_low_rank(
                            m1_0 @ ru.T, None, **svd_kw
                        )
                        if orb_svd is None and sw_tbl is not None:
                            orb_svd = _factorize_orbit_low_rank(Mc, sw_tbl, **svd_kw)
                        if orb_svd is None:
                            dense_items.extend(grp)
                            continue
                        al, bl, _ = orb_svd
                        _emit_svd(i0, ip0, al, bl, m1_0)
                        for ik, _, cid in grp[1:]:
                            ip = _inv_p(cid)
                            _emit_svd(ik, ip, al, bl, Mc @ pu[:, ip].T)
                elif sw_tbl is not None:
                    orb_svd = _factorize_orbit_low_rank(Mc, sw_tbl, **svd_kw)
                    if orb_svd is not None:
                        al, bl, _ = orb_svd
                        for ik, tlv, cid in dense_items:
                            ip = _inv_p(cid)
                            _emit_svd(ik, ip, al, bl, Mc @ _p_h(tlv)[:, ip].T)
                        dense_items = []
                if not dense_items:
                    Mc = None
                    continue

            if gpu_enabled and gemm_params is None and dense_items:
                assert Mc is not None
                cdt = np.dtype(
                    np.result_type(
                        Mc.dtype, V_src.dtype, _p_h(dense_items[0][1]).dtype
                    )
                )
                gi = _init_gpu_proj_bufs(
                    queue, allocator, cla, cdt, n_q, n_src, n_tgt_H, V_src
                )
                if gi is not None:
                    gemm_params, tile, orbit_dt, gpu_bufs = gi
                else:
                    gpu_enabled = False

            if gemm_params is not None:
                assert Mc is not None and orbit_dt is not None
                gpu_bufs["mc"].set(
                    pad_2d_host_for_gemm(Mc, tile, tile, orbit_dt), queue=queue
                )
                if used_gpu:
                    Mc = None

            for ik, tlv, cid in dense_items:
                ip, pu = _inv_p(cid), _p_h(tlv)
                R_T: np.ndarray | None = None
                if gemm_params is not None:
                    assert cl is not None
                    gpu_bufs["vt_h"][:n_src, :n_q] = gpu_bufs["v_cast"][:, ip]
                    gpu_bufs["pt_h"][:n_q, :n_tgt_H] = pu[:, ip].T
                    gpu_bufs["vt"].set(gpu_bufs["vt_h"], queue=queue)
                    gpu_bufs["pt"].set(gpu_bufs["pt_h"], queue=queue)
                    try:
                        a1, b1, a2, b2 = (
                            ("mc", "pt", "vt", "tmp") if n_tgt_H <= n_src
                            else ("vt", "mc", "tmp", "pt")
                        )
                        ev = run_dense_gemm_gpu(
                            queue, gpu_bufs[a1], gpu_bufs[b1],
                            gpu_bufs["tmp"], gemm_params,
                        )
                        ev = run_dense_gemm_gpu(
                            queue, gpu_bufs[a2], gpu_bufs[b2],
                            gpu_bufs["out"], gemm_params, wait_for=[ev],
                        )
                        ev.wait()
                        R_T = gpu_bufs["out"].get(queue=queue)[:n_src, :n_tgt_H]
                        used_gpu, Mc = True, None
                    except cl.LogicError as exc:
                        if exc.code not in (
                            cl.status_code.INVALID_WORK_GROUP_SIZE,
                            cl.status_code.INVALID_WORK_ITEM_SIZE,
                        ):
                            raise
                        gemm_params, gpu_enabled = None, False
                        if Mc is None:
                            Mc = _coerce_real_if_real_dtype(
                                unpack_orbit_matrix(tlev, oid), out_dtype, label=lbl
                            )

                if R_T is None:
                    assert Mc is not None
                    vp, ppt = V_src[ip, :], pu[:, ip].T
                    R_T = (
                        (vp.T @ (Mc @ ppt)) if n_tgt_H <= n_src
                        else ((vp.T @ Mc) @ ppt)
                    )

                if cid in self_cids:
                    tbl_ext = float(tables[tlev].source_box_extent)
                    sp = self_proj_cache.get(tlv)
                    if sp is None:
                        sa = (
                            S_up_unit_by_alpha[d_alpha][0] if is_homogeneous
                            else S_up_lev_by_alpha[(tlv, d_alpha)][0]
                        )
                        sp = self_proj_cache[tlv] = np.ascontiguousarray(
                            (pu @ sa).T
                        )
                    fac = (
                        float(orbit_meta.case_sign[cid]) * d_sgn * (tbl_ext**up_pow)
                    )
                    R_T = R_T - fac * sp
                dm = np.ascontiguousarray(
                    (inv_scale_factor * R_T).astype(out_dtype, copy=False)
                )
                if T_cases_T_host is not None:
                    T_cases_T_host[ik] = dm
                elif dense_cases_out is not None:
                    dense_cases_out[ik] = dm
            Mc = None
    finally:
        gpu_bufs.clear()
    return used_gpu


def _nearfield_payload_for_kernel(
    wrangler: Any, queue: cl.CommandQueue, out_knl: Any, tables: list[Any]
) -> tuple[Any, Any]:
    """Return ``(payload, eval_dtype)`` from *wrangler*'s near-field cache."""
    tbl0, eval_dt = tables[0], _list1_eval_dtype(wrangler.dtype, out_knl)
    base_knl = out_knl.get_base_kernel()
    kkw = getattr(wrangler, "kernel_extra_kwargs", None) or {}
    if (
        np.dtype(eval_dt).kind == "c"
        and np.dtype(wrangler.dtype).kind != "c"
        and type(base_knl).__name__ == "YukawaKernel"
        and int(base_knl.dim) == 3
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
    s_key = (
        None if sym_dir is None else tuple(np.asarray(sym_dir, dtype=float).tolist())
    )
    key = (
        repr(out_knl),
        tuple(int(np.asarray(t.data).ctypes.data) for t in tables),
        tuple(int(np.asarray(t.data).size) for t in tables),
        tuple(_table_data_fingerprint(t.data) for t in tables),
        np.dtype(eval_dt).str,
        s_key,
    )
    return (
        wrangler._get_cached_nearfield_payload(key, queue, tbl0, tables, eval_dt),
        eval_dt,
    )


def _match_starts_to_compact(
    gidx_c: np.ndarray, starts_host: np.ndarray, full_bids: np.ndarray, n_boxes: int
) -> np.ndarray:
    """Map full box IDs to compact active/target row positions."""
    mapping = np.full(n_boxes, -1, dtype=np.int32)
    if full_bids.size == 0 or gidx_c.shape[0] == 0:
        return mapping
    row_mins = np.min(gidx_c, axis=1)
    order = np.argsort(row_mins)
    s_mins = row_mins[order]
    starts_f = np.asarray(starts_host, dtype=np.int64)[full_bids]
    pos = np.searchsorted(s_mins, starts_f)
    in_b = pos < s_mins.size
    matched = np.zeros(full_bids.size, dtype=bool)
    matched[in_b] = s_mins[pos[in_b]] == starts_f[in_b]
    mapping[full_bids[matched]] = order[pos[matched]].astype(np.int32)
    return mapping


def _unwrap_single(val: Any) -> Any:
    """Unwrap a 1-element list/tuple/object-array return from Sumpy kernels."""
    if isinstance(val, (list, tuple)) or (
        isinstance(val, np.ndarray) and val.dtype == object
    ):
        return val[0]
    return val
