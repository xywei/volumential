# SPDX-License-Identifier: MIT
"""Shared dataclasses, constants, and orbit-projection helpers for PDE-conforming engines."""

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


def _is_cl_array(obj: Any) -> bool:
    """Return ``True`` if *obj* is a ``pyopencl`` array without importing it."""
    cla_mod = sys.modules.get("pyopencl.array")
    if cla_mod is None:
        return False
    arr_cls = getattr(cla_mod, "Array", None)
    return arr_cls is not None and isinstance(obj, arr_cls)


def _require_pyopencl() -> tuple[Any, Any]:
    """Lazily import ``pyopencl`` and ``pyopencl.array`` for PDE-conforming OpenCL."""
    try:
        import pyopencl as cl_mod
        import pyopencl.array as cla_mod
    except ImportError as exc:
        raise ImportError(
            "Install volumential[gpu] for OpenCL PDE-conforming engine support "
            "(optional dependency 'pyopencl' is not installed)."
        ) from exc
    return cl_mod, cla_mod


logger = logging.getLogger("volumential.fmm.pde_conforming.engine")

#: Installed ``volumential`` package directory; user-facing warnings skip its frames.
_PACKAGE_DIR = os.path.dirname(
    os.path.dirname(os.path.dirname(os.path.dirname(__file__)))
)

#: Maximum admissible nodal projection Lebesgue constant for ``V_H P_H``.
_MAX_NODE_LEBESGUE = 100.0


def _get_max_node_lebesgue() -> float:
    """Return the active node-projection Lebesgue threshold.

    Reads ``_MAX_NODE_LEBESGUE`` from the parent package namespace when
    loaded so monkeypatches targeting
    ``volumential.fmm.pde_conforming.engine._MAX_NODE_LEBESGUE`` take effect.
    """
    pkg = sys.modules.get("volumential.fmm.pde_conforming.engine")
    return float(getattr(pkg, "_MAX_NODE_LEBESGUE", _MAX_NODE_LEBESGUE))


def _get_wants_orbit_fold() -> Callable[..., bool]:
    """Return the active ``wants_orbit_fold`` predicate.

    Reads ``wants_orbit_fold`` from the parent package namespace when loaded
    so monkeypatches targeting
    ``volumential.fmm.pde_conforming.engine.wants_orbit_fold`` take effect.
    """
    pkg = sys.modules.get("volumential.fmm.pde_conforming.engine")
    return getattr(pkg, "wants_orbit_fold", wants_orbit_fold)


class _PDEConformingFallbackError(RuntimeError):
    """Raised during engine setup when a computed accuracy check rejects the
    compressed near field; the wrangler then runs the plain table path."""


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
    """Precomputed compressed List 1, local ``u_p``, and L2P operators for one target kernel."""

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
    trav: Any,
    tree: Any,
    queue: cl.CommandQueue,
    traversal_mode: str,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, pyopencl.array.Array]:
    """Extract List 1 CSR arrays from *trav* or native :mod:`volumential._runtime.traversal`.

    When *trav* is a :class:`~volumential.fmm.native_driver.NativeTraversalAdapter`
    (or when *traversal_mode* requests a native mode), List 1 pairs are queried
    directly from :class:`~volumential._runtime.traversal.TraversalPlan` without
    touching ``boxtree.traversal`` or materializing persistent CSR on the adapter.
    """
    from volumential._runtime.traversal import (
        NativeTreeGeometry,
        _pairs_to_csr,
        build_traversal_plan,
    )
    from volumential.fmm.native_driver import NativeTraversalAdapter

    _, cla = _require_pyopencl()

    if isinstance(trav, NativeTraversalAdapter):
        tboxes_host = np.ascontiguousarray(
            trav._structural_host["target_boxes"], dtype=np.int32
        )
        l1_t, l1_s = trav.plan.query_list1_pairs(queue=None)
        _, nstarts_host, nlists_host = _pairs_to_csr(tboxes_host, l1_t, l1_s)
        nstarts_host = np.ascontiguousarray(nstarts_host, dtype=np.int64)
        nlists_host = np.ascontiguousarray(nlists_host, dtype=np.int32)
        nlists_dev = cla.to_device(queue, nlists_host)
        return tboxes_host, nstarts_host, nlists_host, nlists_dev

    if traversal_mode != "boxtree":
        geom = NativeTreeGeometry.from_boxtree(tree, queue=queue)
        plan = build_traversal_plan(geom, mode=traversal_mode, queue=None)
        tboxes_raw = trav.target_boxes
        tboxes_host = np.ascontiguousarray(
            tboxes_raw.get(queue) if hasattr(tboxes_raw, "get") else np.asarray(tboxes_raw),
            dtype=np.int32,
        )
        l1_t, l1_s = plan.query_list1_pairs(queue=None)
        _, nstarts_host, nlists_host = _pairs_to_csr(tboxes_host, l1_t, l1_s)
        nstarts_host = np.ascontiguousarray(nstarts_host, dtype=np.int64)
        nlists_host = np.ascontiguousarray(nlists_host, dtype=np.int32)
        nlists_dev = cla.to_device(queue, nlists_host)
        return tboxes_host, nstarts_host, nlists_host, nlists_dev

    tboxes_raw = trav.target_boxes
    nstarts_raw = trav.neighbor_source_boxes_starts
    nlists_raw = trav.neighbor_source_boxes_lists
    tboxes_host = np.ascontiguousarray(
        tboxes_raw.get(queue) if hasattr(tboxes_raw, "get") else np.asarray(tboxes_raw),
        dtype=np.int32,
    )
    nstarts_host = np.ascontiguousarray(
        nstarts_raw.get(queue) if hasattr(nstarts_raw, "get") else np.asarray(nstarts_raw),
        dtype=np.int64,
    )
    if _is_cl_array(nlists_raw):
        nlists_host = np.ascontiguousarray(nlists_raw.get(queue), dtype=np.int32)
        nlists_dev = nlists_raw
    else:
        nlists_host = np.ascontiguousarray(np.asarray(nlists_raw), dtype=np.int32)
        nlists_dev = cla.to_device(queue, nlists_host)
    return tboxes_host, nstarts_host, nlists_host, nlists_dev


def _gauss_probe(
    rng: np.random.Generator, shape: tuple[int, int], is_cplx: bool, work_dt: Any
) -> np.ndarray:
    """Draw a real or standard complex Gaussian probe matrix."""
    arr = rng.standard_normal(shape)
    if is_cplx:
        arr = (arr + 1j * rng.standard_normal(shape)) * (1.0 / math.sqrt(2.0))
    return arr.astype(work_dt, copy=False)


def _zero_svd_result(n_rows: int, work_dt: Any) -> tuple[np.ndarray, np.ndarray, int]:
    """Return a rank-0 SVD projector pair."""
    return (
        np.zeros((n_rows, 0), dtype=work_dt),
        np.zeros((0, n_rows), dtype=work_dt),
        0,
    )


def _coerce_real_if_real_dtype(
    mat: np.ndarray,
    target_dtype: np.dtype[Any],
    *,
    label: str = "matrix",
) -> np.ndarray:
    """Drop zero/roundoff imaginary part when *target_dtype* is real, else validate.

    Prevents complex Gaussian probes in randomized SVD from injecting arbitrary
    complex phases into factors that are later cast separately to a real dtype,
    and eliminates spurious ``ComplexWarning`` casts on real 3D Yukawa tables.
    """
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
    Mc: np.ndarray,
    sw_tbl: np.ndarray | None = None,
    *,
    inv_scale_factor: float,
    svd_tol: float,
    svd_rank_ratio: float,
    n_src: int,
    n_tgt_H: int,
) -> tuple[np.ndarray, np.ndarray, int] | None:
    """Compute a truncated low-rank SVD projector for one canonical orbit operator.

    Factorizes either an arbitrary nodal-metric operator ``Mc`` directly
    (when *sw_tbl* is ``None``) or the :math:`L^2(w)`-weighted square orbit
    operator ``(Mc / sw_tbl[:, None]) * sw_tbl[None, :]`` (when *sw_tbl* is
    supplied). Returns ``(a_left, b_left, r)`` whenever
    ``r * (n_src + n_tgt_H) < svd_rank_ratio * n_src * n_tgt_H``, else ``None``.
    """
    denom = int(n_src) + int(n_tgt_H)
    if denom <= 0 or Mc.size == 0:
        return None
    r_max = int(math.ceil(float(svd_rank_ratio) * float(int(n_src) * int(n_tgt_H)) / denom)) - 1
    if r_max <= 0:
        return None

    if np.iscomplexobj(Mc) and float(np.max(np.abs(np.imag(Mc)))) == 0.0:
        Mc = np.ascontiguousarray(np.real(Mc), dtype=np.float64)

    n_rows, n_cols = int(Mc.shape[0]), int(Mc.shape[1])
    work_dt = np.complex128 if np.iscomplexobj(Mc) else np.float64
    use_l2_weight = sw_tbl is not None and n_rows == n_cols == int(sw_tbl.shape[0])
    if use_l2_weight:
        assert sw_tbl is not None
        work_mat = np.ascontiguousarray(
            (Mc.astype(work_dt, copy=False) / sw_tbl[:, None]) * sw_tbl[None, :]
        )
    else:
        work_mat = np.ascontiguousarray(Mc, dtype=work_dt)

    k_rand = r_max + 20
    if k_rand < int(0.75 * min(n_rows, n_cols)):
        rng = np.random.default_rng(20260801)
        is_cplx = work_dt == np.complex128
        q_mat, _ = np.linalg.qr(
            work_mat @ _gauss_probe(rng, (n_cols, k_rand), is_cplx, work_dt),
            mode="reduced",
        )
        p_full = work_mat @ _gauss_probe(rng, (n_cols, 4), is_cplx, work_dt)
        p_norm = float(np.linalg.norm(p_full))
        if p_norm == 0.0:
            return _zero_svd_result(n_rows, work_dt)
        if float(np.linalg.norm(p_full - q_mat @ (q_mat.conj().T @ p_full))) > (
            1000.0 * float(svd_tol) * p_norm
        ):
            return None
        qz_mat, _ = np.linalg.qr(work_mat.conj().T @ q_mat, mode="reduced")
        q_mat, _ = np.linalg.qr(work_mat @ qz_mat, mode="reduced")
        r_b = np.linalg.qr((q_mat.conj().T @ work_mat).conj().T, mode="r")
        ub_mat, s_vals, _ = np.linalg.svd(r_b.conj().T, full_matrices=False)
        if s_vals.size == 0 or float(s_vals[0]) == 0.0:
            return _zero_svd_result(n_rows, work_dt)
        cutoff = 0.5 * float(svd_tol) * float(s_vals[0])
        r_val = int(np.sum(s_vals > cutoff))
        if r_val > r_max or float(s_vals[-1]) > cutoff:
            return None
        u_r = q_mat @ ub_mat[:, :r_val]
    else:
        u_mat, s_vals, _ = np.linalg.svd(work_mat, full_matrices=False)
        if s_vals.size == 0 or float(s_vals[0]) == 0.0:
            return _zero_svd_result(n_rows, work_dt)
        r_val = int(np.sum(s_vals > 0.5 * float(svd_tol) * float(s_vals[0])))
        if r_val > r_max:
            return None
        u_r = u_mat[:, :r_val]

    if use_l2_weight:
        assert sw_tbl is not None
        return (
            np.ascontiguousarray((inv_scale_factor * sw_tbl[:, None]) * u_r),
            np.ascontiguousarray(u_r.conj().T / sw_tbl[None, :]),
            r_val,
        )
    return (
        np.ascontiguousarray(inv_scale_factor * u_r),
        np.ascontiguousarray(u_r.conj().T),
        r_val,
    )


def _project_orbit_cases(
    queue: cl.CommandQueue,
    allocator: Any,
    *,
    keys_by_orbit: dict[tuple[int, int], list[tuple[int, int, int]]],
    unpack_orbit_matrix: Callable[[int, int], np.ndarray],
    orbit_meta: Any,
    c_to_tbl: np.ndarray,
    V_src: np.ndarray,
    P_H_base_unit: np.ndarray | None,
    P_H_base_by_lev: dict[int, np.ndarray],
    is_homogeneous: bool,
    self_cids: set[int],
    tables: Sequence[Any],
    S_up_unit_by_alpha: dict[Any, tuple[np.ndarray, np.ndarray]],
    S_up_lev_by_alpha: dict[tuple[int, Any], tuple[np.ndarray, np.ndarray]],
    d_alpha: Any,
    d_sgn: float,
    up_pow: int,
    inv_scale_factor: float,
    T_cases_T_host: np.ndarray | None,
    use_gpu_gemm: bool,
    sw_tbl: np.ndarray | None = None,
    R_H_base_unit: np.ndarray | None = None,
    R_H_base_by_lev: dict[int, np.ndarray] | None = None,
    svd_tol: float | None = None,
    svd_rank_ratio: float = 0.65,
    svd_factors_out: dict[int, tuple[np.ndarray, np.ndarray]] | None = None,
    dense_cases_out: dict[int, np.ndarray] | None = None,
    n_tgt_H_override: int | None = None,
    out_dtype_override: np.dtype[Any] | None = None,
) -> bool:
    """Project canonical orbit matrices into dense cases and/or low-rank SVD factors.

    Unpacks at most one ``(n_q, n_q)`` canonical orbit matrix at a time to keep
    host RSS bounded at high 3D orders. Returns ``True`` if GPU GEMM offload
    was used, else ``False``.
    """
    n_q, n_src = int(V_src.shape[0]), int(V_src.shape[1])
    if T_cases_T_host is not None:
        n_tgt_H, out_dtype = int(T_cases_T_host.shape[2]), T_cases_T_host.dtype
    else:
        assert n_tgt_H_override is not None and out_dtype_override is not None
        n_tgt_H, out_dtype = int(n_tgt_H_override), np.dtype(out_dtype_override)

    ar_nq = np.arange(n_q, dtype=np.int64)
    self_proj_cache: dict[int, np.ndarray] = {}

    def _inv_perm(cid: int) -> np.ndarray:
        inv_p = np.empty(n_q, dtype=np.int64)
        inv_p[orbit_meta.case_fwd_perm[cid][c_to_tbl]] = ar_nq
        return inv_p

    def _p_h_for(tgt_lv: int) -> np.ndarray:
        p_use = P_H_base_unit if is_homogeneous else P_H_base_by_lev[tgt_lv]
        assert p_use is not None
        return p_use

    def _emit_svd(
        idx_k: int,
        inv_p: np.ndarray,
        a_left: np.ndarray,
        b_left: np.ndarray,
        m1: np.ndarray,
    ) -> None:
        assert svd_factors_out is not None
        svd_factors_out[idx_k] = (
            np.ascontiguousarray(V_src[inv_p, :].T @ a_left, dtype=out_dtype),
            np.ascontiguousarray(b_left @ m1, dtype=out_dtype),
        )

    gpu_enabled = bool(use_gpu_gemm) and n_q >= 216
    used_gpu = False
    gemm_params: tuple[int, int, int, int, int] | None = None
    if use_gpu_gemm:
        cl, cla = _require_pyopencl()
    else:
        cl = cla = None
    tile = 0
    orbit_dt: np.dtype[Any] | None = None
    gpu_bufs: dict[str, Any] = {}

    try:
        for (tlev, oid), orbit_items in keys_by_orbit.items():
            Mc: np.ndarray | None = _coerce_real_if_real_dtype(
                unpack_orbit_matrix(tlev, oid),
                out_dtype,
                label=f"near-field orbit matrix (tlev={tlev}, oid={oid})",
            )
            dense_items = orbit_items
            is_self_orbit = any(cid in self_cids for _, _, cid in orbit_items)
            if (
                svd_tol is not None
                and not is_self_orbit
                and svd_factors_out is not None
                and orbit_items
            ):
                assert Mc is not None
                svd_kw = {
                    "inv_scale_factor": inv_scale_factor,
                    "svd_tol": float(svd_tol),
                    "svd_rank_ratio": float(svd_rank_ratio),
                    "n_src": n_src,
                    "n_tgt_H": n_tgt_H,
                }
                use_rh = (
                    R_H_base_unit is not None
                    if is_homogeneous
                    else bool(R_H_base_by_lev)
                )
                if use_rh:
                    by_lev: dict[int | None, list[tuple[int, int, int]]] = {}
                    for item in orbit_items:
                        by_lev.setdefault(None if is_homogeneous else item[1], []).append(item)
                    dense_orbit_items: list[tuple[int, int, int]] = []
                    for grp_items in by_lev.values():
                        idx_0, tgt_lv_0, cid_0 = grp_items[0]
                        p_use = _p_h_for(tgt_lv_0)
                        r_use = (
                            R_H_base_unit
                            if is_homogeneous
                            else (R_H_base_by_lev[tgt_lv_0] if R_H_base_by_lev else None)
                        )
                        assert r_use is not None
                        inv_0 = _inv_perm(cid_0)
                        m1_0 = Mc @ p_use[:, inv_0].T
                        orb_svd = _factorize_orbit_low_rank(m1_0 @ r_use.T, None, **svd_kw)
                        if orb_svd is None and sw_tbl is not None:
                            orb_svd = _factorize_orbit_low_rank(Mc, sw_tbl, **svd_kw)
                        if orb_svd is None:
                            dense_orbit_items.extend(grp_items)
                            continue
                        a_left, b_left, _ = orb_svd
                        _emit_svd(idx_0, inv_0, a_left, b_left, m1_0)
                        for idx_k, _tlv, cid in grp_items[1:]:
                            inv_p = _inv_perm(cid)
                            _emit_svd(idx_k, inv_p, a_left, b_left, Mc @ p_use[:, inv_p].T)
                    if not dense_orbit_items:
                        Mc = None
                        continue
                    dense_items = dense_orbit_items
                elif sw_tbl is not None:
                    orb_svd = _factorize_orbit_low_rank(Mc, sw_tbl, **svd_kw)
                    if orb_svd is not None:
                        a_left, b_left, _ = orb_svd
                        for idx_k, tgt_lv, cid in dense_items:
                            inv_p = _inv_perm(cid)
                            _emit_svd(idx_k, inv_p, a_left, b_left, Mc @ _p_h_for(tgt_lv)[:, inv_p].T)
                        Mc = None
                        continue

            if gpu_enabled and gemm_params is None and dense_items:
                assert Mc is not None
                cand_dt = np.dtype(np.result_type(Mc.dtype, V_src.dtype, _p_h_for(dense_items[0][1]).dtype))
                cand_params = (
                    _choose_gpu_gemm_list1_params(
                        queue, n_q, max(n_q, n_src, n_tgt_H), cand_dt, allow_small_gpu=True
                    )
                    if cand_dt in (np.dtype(np.float64), np.dtype(np.complex128))
                    else None
                )
                if cand_params is not None:
                    rm, wm, rn, wn, bk = cand_params
                    bm = rm * wm
                    if bm == rn * wn and bm % bk == 0:
                        gemm_params, tile, orbit_dt = cand_params, bm, cand_dt
                        nq_p = ((n_q + tile - 1) // tile) * tile
                        ns_p = ((n_src + tile - 1) // tile) * tile
                        nt_p = ((n_tgt_H + tile - 1) // tile) * tile
                        gpu_bufs = {
                            "mc": cla.empty(queue, (nq_p, nq_p), dtype=orbit_dt, allocator=allocator),
                            "vt": cla.empty(queue, (ns_p, nq_p), dtype=orbit_dt, allocator=allocator),
                            "pt": cla.empty(queue, (nq_p, nt_p), dtype=orbit_dt, allocator=allocator),
                            "tmp": cla.empty(
                                queue,
                                (nq_p, nt_p) if n_tgt_H <= n_src else (ns_p, nq_p),
                                dtype=orbit_dt,
                                allocator=allocator,
                            ),
                            "out": cla.empty(queue, (ns_p, nt_p), dtype=orbit_dt, allocator=allocator),
                            "vt_h": np.zeros((ns_p, nq_p), dtype=orbit_dt),
                            "pt_h": np.zeros((nq_p, nt_p), dtype=orbit_dt),
                            "v_cast": np.ascontiguousarray(V_src.T, dtype=orbit_dt),
                        }
                    else:
                        gpu_enabled = False
                else:
                    gpu_enabled = False

            if gemm_params is not None:
                assert Mc is not None and orbit_dt is not None
                gpu_bufs["mc"].set(pad_2d_host_for_gemm(Mc, tile, tile, orbit_dt), queue=queue)
                if used_gpu:
                    Mc = None

            for idx_k, tgt_lv, cid in dense_items:
                inv_p = _inv_perm(cid)
                p_use = _p_h_for(tgt_lv)
                R_T: np.ndarray | None = None
                if gemm_params is not None:
                    gpu_bufs["vt_h"][:n_src, :n_q] = gpu_bufs["v_cast"][:, inv_p]
                    gpu_bufs["pt_h"][:n_q, :n_tgt_H] = p_use[:, inv_p].T
                    gpu_bufs["vt"].set(gpu_bufs["vt_h"], queue=queue)
                    gpu_bufs["pt"].set(gpu_bufs["pt_h"], queue=queue)
                    try:
                        if n_tgt_H <= n_src:
                            ev = run_dense_gemm_gpu(queue, gpu_bufs["mc"], gpu_bufs["pt"], gpu_bufs["tmp"], gemm_params)
                            ev = run_dense_gemm_gpu(queue, gpu_bufs["vt"], gpu_bufs["tmp"], gpu_bufs["out"], gemm_params, wait_for=[ev])
                        else:
                            ev = run_dense_gemm_gpu(queue, gpu_bufs["vt"], gpu_bufs["mc"], gpu_bufs["tmp"], gemm_params)
                            ev = run_dense_gemm_gpu(queue, gpu_bufs["tmp"], gpu_bufs["pt"], gpu_bufs["out"], gemm_params, wait_for=[ev])
                        ev.wait()
                        R_T = gpu_bufs["out"].get(queue=queue)[:n_src, :n_tgt_H]
                        used_gpu = True
                        Mc = None
                    except cl.LogicError as exc:
                        if exc.code in (
                            cl.status_code.INVALID_WORK_GROUP_SIZE,
                            cl.status_code.INVALID_WORK_ITEM_SIZE,
                        ):
                            gemm_params, gpu_enabled = None, False
                            if Mc is None:
                                Mc = _coerce_real_if_real_dtype(
                                    unpack_orbit_matrix(tlev, oid),
                                    out_dtype,
                                    label=f"near-field orbit matrix (tlev={tlev}, oid={oid})",
                                )
                        else:
                            raise

                if R_T is None:
                    assert Mc is not None
                    v_p, p_pt = V_src[inv_p, :], p_use[:, inv_p].T
                    R_T = (v_p.T @ (Mc @ p_pt)) if n_tgt_H <= n_src else ((v_p.T @ Mc) @ p_pt)

                if cid in self_cids:
                    tbl_lev_ext = float(tables[tlev].source_box_extent)
                    self_proj_T = self_proj_cache.get(tgt_lv)
                    if self_proj_T is None:
                        s_act = (
                            S_up_unit_by_alpha[d_alpha][0]
                            if is_homogeneous
                            else S_up_lev_by_alpha[(tgt_lv, d_alpha)][0]
                        )
                        self_proj_T = np.ascontiguousarray((p_use @ s_act).T)
                        self_proj_cache[tgt_lv] = self_proj_T
                    R_T = R_T - (float(orbit_meta.case_sign[cid]) * d_sgn * (tbl_lev_ext**up_pow)) * self_proj_T
                dense_mat = np.ascontiguousarray((inv_scale_factor * R_T).astype(out_dtype, copy=False))
                if T_cases_T_host is not None:
                    T_cases_T_host[idx_k] = dense_mat
                elif dense_cases_out is not None:
                    dense_cases_out[idx_k] = dense_mat
            Mc = None
    finally:
        gpu_bufs.clear()

    return used_gpu


def _nearfield_payload_for_kernel(
    wrangler: Any,
    queue: cl.CommandQueue,
    out_knl: Any,
    tables: list[Any],
) -> tuple[Any, Any]:
    """Return ``(payload, eval_dtype)`` from *wrangler*'s near-field cache."""
    tbl0 = tables[0]
    eval_dtype = _list1_eval_dtype(wrangler.dtype, out_knl)
    # Sumpy's 3D YukawaKernel inherits is_complex_valued=True from
    # HelmholtzKernel even though real-parameter 3D Yukawa tables are real.
    base_knl = out_knl.get_base_kernel()
    kkw = getattr(wrangler, "kernel_extra_kwargs", None) or {}
    if (
        np.dtype(eval_dtype).kind == "c"
        and np.dtype(wrangler.dtype).kind != "c"
        and type(base_knl).__name__ == "YukawaKernel"
        and int(base_knl.dim) == 3
        and not any(isinstance(v, complex) and v.imag != 0.0 for v in kkw.values())
        and all(not np.iscomplexobj(t.data) for t in tables)
    ):
        eval_dtype = np.dtype(wrangler.dtype)
    try:
        from volumential.kernels.symmetry import (
            _extract_symmetry_source_direction,
        )

        sym_dir = _extract_symmetry_source_direction(
            out_knl, wrangler.source_extra_kwargs, queue
        )
    except ImportError:
        sym_dir = None
    for tbl in tables:
        tbl.symmetry_source_direction = sym_dir
    cache_key = (
        repr(out_knl),
        tuple(int(np.asarray(tbl.data).ctypes.data) for tbl in tables),
        tuple(int(np.asarray(tbl.data).size) for tbl in tables),
        tuple(_table_data_fingerprint(tbl.data) for tbl in tables),
        np.dtype(eval_dtype).str,
        None if sym_dir is None else tuple(np.asarray(sym_dir, dtype=float).tolist()),
    )
    payload = wrangler._get_cached_nearfield_payload(cache_key, queue, tbl0, tables, eval_dtype)
    return payload, eval_dtype


def _match_starts_to_compact(
    gidx_c: np.ndarray, starts_host: np.ndarray, full_bids: np.ndarray, n_boxes: int
) -> np.ndarray:
    """Map full box IDs to compact active/target row positions via minimum gather index."""
    mapping = np.full(n_boxes, -1, dtype=np.int32)
    if full_bids.size == 0 or gidx_c.shape[0] == 0:
        return mapping
    row_mins = np.min(gidx_c, axis=1)
    order = np.argsort(row_mins)
    sorted_mins = row_mins[order]
    starts_full = np.asarray(starts_host, dtype=np.int64)[full_bids]
    pos = np.searchsorted(sorted_mins, starts_full)
    in_b = pos < sorted_mins.size
    matched = np.zeros(full_bids.size, dtype=bool)
    matched[in_b] = sorted_mins[pos[in_b]] == starts_full[in_b]
    mapping[full_bids[matched]] = order[pos[matched]].astype(np.int32)
    return mapping


def _unwrap_single(val: Any) -> Any:
    """Unwrap a 1-element list/tuple/object-array return value from Sumpy kernels."""
    if isinstance(val, (list, tuple)) or (isinstance(val, np.ndarray) and val.dtype == object):
        return val[0]
    return val
