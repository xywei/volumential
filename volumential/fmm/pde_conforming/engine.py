# SPDX-License-Identifier: MIT
"""Unified PDE-conforming leaf-stage acceleration engines for Sumpy and FMMLib.

Deduplicates compatibility validation, canonical GL geometry setup, Chebyshev
source encoding, oblique muted-bubble elimination, compressed List 1 CSR setup,
octant-folded online particular-solution evaluation, and fused L2P decoding in
:class:`BasePDEConformingEngine`, with thin backend specializations:

- :class:`PDEConformingBoxcodeEngine` for
  :class:`~volumential.fmm.sumpy.FPNDSumpyExpansionWrangler` (2D/3D Laplace,
  Helmholtz, Yukawa, Biharmonic, Stokeslet, Stresslet, Elasticity, and
  Brinkmanlet with arbitrary target/source axis derivatives).
- :class:`FMMLibPDEConformingEngine` for
  :class:`~volumential.fmm.fmmlib.FPNDFMMLibExpansionWrangler` (2D/3D Laplace
  and Helmholtz potentials and gradients in native FMMLib expansion format).
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass
import logging
import math
import os
import time
from typing import Any
import warnings

import numpy as np
from numpy.polynomial.chebyshev import chebvander
import pyopencl as cl
import pyopencl.array as cla
import pyopencl.tools as cl_tools
from pytools.obj_array import new_1d as obj_array_1d
from sumpy.array_context import PyOpenCLArrayContext as SumpyPyOpenCLArrayContext

from volumential._runtime import (
    SumpyTimingFuture,
    gather_leaf_particles,
    tensor_contract_nd,
)
from volumential._runtime.device import resolve_transform_kind, to_host
from volumential._runtime.native_c_backend import SolverCalls
from volumential._runtime.precision import (
    DEFAULT_PRECISION_POLICY,
    PrecisionPolicy,
    PrecisionReport,
    PrecisionTrace,
    device_supports_fp16,
    per_box_rescale,
    per_box_rescale_device,
    per_box_unscale_device,
    resolve_precision,
)
from volumential._runtime.tensor_ops import attach_transposed_2d_cache
from volumential.fmm.list1_fold import List1FoldUnsupportedError
from volumential.fmm.near_field_selection import refuse_near_field_method
from volumential.fmm.pde_conforming._orbit_fold import wants_orbit_fold
from volumential.fmm.pde_conforming._projected_cache import (
    OrbitResidentProjectedTables,
    build_orbit_resident_projected_tables,
)
from volumential.fmm.pde_conforming.basis import (
    _MAX_3D_SECOND_ORDER_HARM_DEG,
    _OctantButterflyMeta,
    _ParitySparseMatrixDev,
    _build_1d_gl_to_cheb,
    _build_equilibrated_projector_with_orthonormal,
    _build_octant_butterfly_meta,
    _build_particular_solver_derivatives,
    _default_harm_deg,
    _eval_3d_recurrence_target_basis,
    _eval_conforming_taylor_basis_numpy,
    _fmmlib_expansion_degrees,
    _fold_general_to_octant_matrix,
    _fold_modal_to_octant_matrix,
    _mask_cross_parity,
    _mode_parity,
    _node_projection_lebesgue,
    _pack_parity_matrix,
    _required_harm_deg,
    _residual_fold_tol,
    _solid_harmonic_axis_parities_3d,
    _sparsify_projected_matrix,
    _strip_muted_bubbles_basis,
    _whole_density_particular_operator,
    build_bd_equivariant_target_basis,
    select_chebyshev_mode_indices,
)
from volumential.fmm.pde_conforming.config import (
    PDEConformingConfig,
    _ParsedPDEKernel,
    _parse_pde_kernel,
    resolve_orbit_svd_tol,
)
from volumential.fmm.pde_conforming.kernels import (
    PDEList1CPUPlan,
    PDEList1GPUPlan,
    PDEList1OrbitPlan,
    PDEList1StreamPlan,
    PDEList1SVDFactors,
    _choose_gpu_gemm_list1_params,
    _choose_gpu_stream_tile_b,
    _compact_index_array,
    build_pde_list1_cpu_plan,
    build_pde_list1_gpu_plan,
    build_pde_list1_orbit_plan,
    build_pde_list1_stream_plan,
    pad_2d_host_for_gemm,
    run_box_disp_mass,
    run_box_disp_mass_batch,
    run_case_list1_batch,
    run_compressed_list1_csr,
    run_dense_gemm_gpu,
    run_direct_add_l2p,
    run_direct_add_l2p_batch,
    run_extract_modes,
    run_extract_modes_batch,
    run_fp16_case_list1,
    run_gather_scale_slice,
    run_gather_scale_slice_batch,
    run_octant_butterfly_scatter,
    run_octant_butterfly_scatter_batch,
    run_orbit_resident_list1,
    run_orbit_resident_list1_batch,
    run_parity_matvec,
    run_resident_case_list1_gpu,
    run_resident_hybrid_list1,
    run_streamed_list1,
    run_verify_canonical_weights,
)
from volumential.kernels.symmetry import (
    CASE_ENCODING_BIAS_DEFAULT,
    _extract_symmetry_source_direction,
    check_single_table_source_levels,
    get_kernel_scaling_policy,
    scaling_power_and_log_flag,
)
from volumential.mesh.meshgen import _compute_box_local_ids
from volumential.tables.list1 import (
    List1CanonicalCSRPlan,
    _list1_eval_dtype,
    build_list1_loopy_plan,
)
from volumential.tables.table import _table_data_fingerprint

logger = logging.getLogger(__name__)

#: Installed ``volumential`` package directory; user-facing warnings skip its frames.
_PACKAGE_DIR = os.path.dirname(os.path.dirname(os.path.dirname(__file__)))

#: Largest max-norm Lebesgue constant of the nodal projection onto ``H_p`` accepted.
_MAX_NODE_LEBESGUE = 100.0


class _PDEConformingFallbackError(RuntimeError):
    """Raised during engine setup when a computed accuracy check rejects the
    compressed near field; the wrangler then runs the plain table path."""


@dataclass(frozen=True)
class _PDEList1Plan:
    """Minimal List 1 CSR geometry retained on device by PDE-conforming engines."""

    n_active_boxes: int
    n_tboxes: int
    n_pairs: int
    csr_starts_dev: cla.Array | None
    pair_sbox_dev: cla.Array | None


@dataclass
class _TargetKernelState:
    """Precomputed compressed List 1, local ``u_p``, and L2P operators for one target kernel."""

    parsed: _ParsedPDEKernel
    plan: _PDEList1Plan
    n_comp_cases: int
    T_cases_T_dev: cla.Array | dict[int, cla.Array] | None
    T_cases_T_host: np.ndarray | dict[int, np.ndarray] | None
    pair_cid_dev: cla.Array | None
    pair_scale_dev: cla.Array | None
    disp_w_src_dev: cla.Array | None
    disp_source_factor_dev: cla.Array | None
    S_up_oct_unit: _ParitySparseMatrixDev | None
    tbox_up_scale_dev: cla.Array | None
    S_up_oct_by_lev: dict[int, _ParitySparseMatrixDev]
    l2p_by_lev: dict[int, dict[str, Any]]
    gpu_plan: PDEList1GPUPlan | None = None
    cpu_plan: PDEList1CPUPlan | None = None
    stream_plan: PDEList1StreamPlan | None = None
    svd_factors: PDEList1SVDFactors | None = None
    T_cases_fp16_bits: dict[int, cla.Array | np.ndarray] | None = None
    T_cases_fp16_scales: dict[int, cla.Array | np.ndarray] | None = None
    orbit_tables: OrbitResidentProjectedTables | None = None
    orbit_plan: PDEList1OrbitPlan | None = None


def _resolve_list1_traversal_arrays(
    trav: Any,
    tree: Any,
    queue: cl.CommandQueue,
    traversal_mode: str,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, cla.Array]:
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
    if isinstance(nlists_raw, cla.Array):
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
    sym_dir = _extract_symmetry_source_direction(out_knl, wrangler.source_extra_kwargs, queue)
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


class BasePDEConformingEngine:
    """Shared PDE-conforming leaf-stage engine for Sumpy and FMMLib wranglers.

    Owns common compatibility validation, canonical GL-to-Chebyshev geometry
    and modal basis setup, oblique muted-bubble stripping, compressed List 1
    CSR assembly, online local particular-solution evaluation, and octant-folded
    decoding via :mod:`volumential.fmm.pde_conforming.kernels`.
    """

    def __init__(self, wrangler: Any, config: PDEConformingConfig) -> None:
        """Bind *wrangler* and *config* with a per-engine OpenCL memory pool."""
        self.wrangler = wrangler
        self.config = config
        self._mem_pool = cl_tools.MemoryPool(cl_tools.ImmediateAllocator(wrangler.queue))
        self._setup_done = False
        #: Seconds that the set-up took, ``None`` before it.
        self.setup_s: float | None = None
        self.uses_folded_list1: bool = False
        self.fallback_reason: str | None = None
        self.precision_report: PrecisionReport | None = None
        self.precision_mode: str = "fp64"
        self._precision_policy: PrecisionPolicy = (
            DEFAULT_PRECISION_POLICY
            if config.precision_policy is None
            else config.precision_policy
        )
        self._last_safety_margin: float | None = None
        self._last_precision_fallback_reason: str | None = None
        self.fp64_table_dense_bytes: int = 0
        self._pending_h_accum: list[Any] | None = None
        self._cached_src_raw: Any = None
        self._cached_src_act: Any = None
        self._pending_h_accum_batch: list[Any] | None = None
        self._cached_src_raw_batch: Any = None
        self._cached_src_act_batch: Any = None
        self._batch_idx_cache: dict[tuple[Any, ...], cla.Array] = {}
        self._batch_scale_cache: dict[tuple[Any, ...], cla.Array] = {}
        self._nc_host_ready: bool = False
        self._nc_scratch: Any = None
        self._nc_own_calls = SolverCalls()
        self._nc_box_range_host: np.ndarray | None = None
        self._nc_box_range_slices: dict[int, np.ndarray] = {}

    @property
    def list1_fold_bytes(self) -> int:
        """Bytes that the folded List 1 keeps next to the tables.

        This is not part of ``table_bytes``. It is zero before the first
        apply, which builds the fold. With ``backend="opencl"`` it includes the
        copies on the device.
        """
        folds = [
            getattr(st.orbit_plan, "_list1_fold", None)
            for st in getattr(self, "_target_states", ())
        ]
        return sum(f.nbytes + f.device_bytes for f in folds if f is not None)

    @property
    def precision_trace(self) -> PrecisionTrace | None:
        """Return lightweight precision observability trace once setup completes."""
        if self.precision_report is None:
            return None
        fp64_bytes = (
            self.fp64_table_dense_bytes
            if self.fp64_table_dense_bytes > 0
            else getattr(self, "table_dense_bytes", None)
        )
        return PrecisionTrace(
            report=self.precision_report,
            table_bytes=getattr(self, "table_bytes", None),
            fp64_table_bytes=fp64_bytes,
            dynamic_range_safety_margin=self._last_safety_margin,
            fallback_reason=(
                self._last_precision_fallback_reason
                or self.precision_report.fallback_reason
            ),
        )

    def ensure_ready(self) -> bool:
        """Run the engine setup once; return ``False`` if it fell back.

        A ``_PDEConformingFallbackError`` raised by a computed accuracy check
        during setup is recorded in ``fallback_reason`` and logged, and the
        wrangler then evaluates the near field with the plain tables.
        """
        if self.fallback_reason is not None:
            return False
        if self._setup_done:
            return True
        start = time.perf_counter()
        try:
            self._ensure_setup()
        except List1FoldUnsupportedError as exc:
            if self.config.allow_fallback:
                raise
            raise refuse_near_field_method(
                "folded_pde", str(exc), ("pde", "plain")
            ) from exc
        except _PDEConformingFallbackError as exc:
            if not self.config.allow_fallback:
                raise refuse_near_field_method(
                    "folded_pde" if self.config.list1_fold is True else "pde",
                    f"its set-up refused: {exc}",
                    ("plain",),
                ) from exc
            if self.config.list1_fold is True:
                raise List1FoldUnsupportedError(
                    f"list1_fold=True, but the PDE-conforming near field fell back: {exc}"
                ) from exc
            self.fallback_reason = str(exc)
            logger.warning(
                "PDE-conforming near field falls back to the plain List 1 tables: %s",
                exc,
            )
            return False
        self.setup_s = time.perf_counter() - start
        return True

    @staticmethod
    def _check_common_compatibility(
        wrangler: Any,
        *,
        device_tree: Any,
        root_extent: float,
        dim: int,
        counts: np.ndarray,
        box_levels: np.ndarray,
        target_filter: Callable[[_ParsedPDEKernel], str | None] | None = None,
        check_custom_table_extent: bool = False,
    ) -> tuple[bool, str, list[_ParsedPDEKernel]]:
        """Run compatibility checks shared by Sumpy and FMMLib engines."""
        if dim not in (2, 3):
            return False, f"dim={dim} not in (2, 3)", []
        q = int(wrangler.quad_order)
        if q < 2:
            return False, f"quad_order={q} < 2", []
        if int(getattr(wrangler, "potential_kind", 1)) != 1:
            return False, f"potential_kind={wrangler.potential_kind} != 1", []
        if wrangler.source_extra_kwargs:
            return False, "extra source kwargs present", []
        if not getattr(device_tree, "sources_are_targets", False):
            return False, "tree.sources_are_targets is False", []

        target_kernels = wrangler.tree_indep.target_kernels
        if not target_kernels:
            return False, "empty target_kernels", []

        kkw = wrangler.kernel_extra_kwargs or {}
        parsed_tgts: list[_ParsedPDEKernel] = []
        for knl in target_kernels:
            pk = _parse_pde_kernel(knl, kkw)
            if pk is None or pk.dim != dim:
                return False, f"unsupported target kernel {knl!r}", []
            if target_filter is not None:
                err = target_filter(pk)
                if err is not None:
                    return False, err, []
            parsed_tgts.append(pk)

        ref0 = parsed_tgts[0]
        extra_kkeys = set(kkw.keys()) - set(ref0.param_names)
        if extra_kkeys:
            return False, f"unsupported extra kernel kwargs {sorted(extra_kkeys)}", []
        if any(pk.base_kernel != ref0.base_kernel or pk.sigma != ref0.sigma for pk in parsed_tgts[1:]):
            return False, "mixed base kernels across target_kernels", []

        n_q = q**dim
        if np.any((counts != 0) & (counts != n_q)):
            return False, "partially populated boxes detected", []

        active_mask = counts == n_q
        if ref0.sigma != 0.0 and np.any(active_mask):
            min_lev = int(np.min(box_levels[: len(counts)][active_mask]))
            b_max = float(root_extent) * (0.5**min_lev)
            if abs(ref0.sigma) * (b_max * b_max) > 25.0:
                return (
                    False,
                    f"|sigma|*b_max^2={abs(ref0.sigma) * b_max**2:.2f} exceeds "
                    "particular-solver convergence radius",
                    [],
                )

        for pk, out_knl in zip(parsed_tgts, target_kernels, strict=True):
            tables = wrangler.near_field_table[repr(out_knl)]
            if not tables:
                return False, f"missing near-field tables for {out_knl!r}", []
            if any(not (hasattr(t, "data") and hasattr(t, "source_box_extent")) for t in tables):
                return False, f"near-field table for {out_knl!r} lacks required data attributes", []
            payload, _ = _nearfield_payload_for_kernel(wrangler, wrangler.queue, out_knl, tables)
            n_tbl = int(payload["table_data_shapes"]["n_tables"])
            policy = get_kernel_scaling_policy(out_knl, n_tbl, wrangler.list1_extra_kwargs, box_name="sbox")
            scaling_info = scaling_power_and_log_flag(out_knl, n_tbl, wrangler.list1_extra_kwargs)
            if scaling_info is None:
                return False, f"unsupported custom List 1 scaling policy for {out_knl!r}", []
            if policy.mode == "canonical_single_table" and scaling_info[0] != pk.base_power - pk.total_deriv_order:
                return (
                    False,
                    f"List 1 scaling power {scaling_info[0]} does not match "
                    f"expected {pk.base_power - pk.total_deriv_order} for {out_knl!r}",
                    [],
                )
            if check_custom_table_extent and policy.mode in ("custom_single_table", "fixed_single_table"):
                tbl_ext = float(tables[0].source_box_extent)
                if np.any(active_mask):
                    for lv in np.unique(box_levels[: len(counts)][active_mask]).tolist():
                        b_lv = float(root_extent) * (0.5 ** int(lv))
                        if abs(b_lv - tbl_ext) > 1e-12 * max(tbl_ext, 1.0):
                            return (
                                False,
                                f"List 1 {policy.mode} table extent {tbl_ext} does not "
                                f"match active leaf box extent {b_lv} on level {lv}",
                                [],
                            )
        return True, "ok", parsed_tgts

    def _check_node_projection(
        self,
        V_H: np.ndarray,
        P_H: np.ndarray,
        deg_H: int,
        *,
        n_basis_cols: int | None = None,
    ) -> None:
        """Record rank and Lebesgue constant of ``V_H P_H``; reject an unstable one."""
        lam = _node_projection_lebesgue(V_H, P_H)
        rank = int(round(float(np.real(np.trace(V_H @ P_H)))))
        self.node_lebesgue = max(float(getattr(self, "node_lebesgue", 0.0)), lam)
        prev_rank = getattr(self, "harm_rank", None)
        self.harm_rank = rank if prev_rank is None else min(int(prev_rank), rank)
        n_cols = int(V_H.shape[1]) if n_basis_cols is None else int(n_basis_cols)
        if not lam <= _MAX_NODE_LEBESGUE:
            raise _PDEConformingFallbackError(
                f"nodal projection onto H_{deg_H} has Lebesgue constant "
                f"{lam:.3g} > {_MAX_NODE_LEBESGUE:g} (rank {rank} of "
                f"{n_cols} on {V_H.shape[0]} nodes)"
            )

    def _resolve_precision_state(
        self, dtype: np.dtype, q: int, queue: cl.CommandQueue
    ) -> None:
        """Resolve per-stage dtypes and populate ``precision_report`` and dtype attributes."""
        cfg = self.config
        wrangler_dtype = np.dtype(dtype)
        is_cplx = wrangler_dtype.kind == "c"
        eff_tol = float(cfg.precision_tol) if cfg.precision_tol is not None else (1e-5 if q <= 4 else 1e-9)
        auto_cpu_native = (
            cfg.effective_backend == "loopty-c" and cfg.precision == "auto"
        )
        base_report = resolve_precision(
            cfg.precision,
            eps=eff_tol,
            has_fp16=(
                False
                if auto_cpu_native
                else device_supports_fp16(getattr(queue, "device", None))
            ),
            dtype=wrangler_dtype if cfg.precision == "fp64" else None,
            is_complex=is_cplx,
            policy=self._precision_policy,
        )
        resolved_mode = base_report.resolved
        if wrangler_dtype in (np.dtype(np.float32), np.dtype(np.complex64)) and resolved_mode == "fp64":
            resolved_mode = "fp32"

        narrow_dt = np.dtype(np.complex64 if is_cplx else np.float32)
        work_dt = narrow_dt if resolved_mode in ("fp32", "fp16") else wrangler_dtype
        far_dt = wrangler_dtype if resolved_mode == "fp64" else narrow_dt
        storage_name = "float16" if resolved_mode == "fp16" else work_dt.name
        accum_name = (
            work_dt.name
            if (resolved_mode in ("fp32", "fp16") and cfg.return_work_dtype)
            else wrangler_dtype.name
        )
        vram_ratios = {"fp64": 1.0, "fp32": 0.5, "fp16": (0.5 if is_cplx else 0.25), "mixed": 0.85}
        pde_stages = {
            "geometry": "float64",
            "tables": "float64",
            "basis": "complex128" if is_cplx else "float64",
            "storage": storage_name,
            "list1": work_dt.name,
            "u_p": work_dt.name,
            "p2m": far_dt.name,
            "l2p": far_dt.name,
            "output_accum": accum_name,
        }
        self.precision_report = PrecisionReport(
            requested=base_report.requested,
            resolved=resolved_mode,
            work_real_dtype=base_report.work_real_dtype,
            work_complex_dtype=base_report.work_complex_dtype,
            storage_dtype=base_report.storage_dtype,
            vram_ratio_vs_fp64=vram_ratios[resolved_mode],
            stage_dtypes=pde_stages,
            eps=base_report.eps,
            source=base_report.source,
            dynamic_range_safety_margin=base_report.dynamic_range_safety_margin,
            fallback_reason=base_report.fallback_reason,
        )
        self.precision_mode = resolved_mode
        self.wrangler_dtype = wrangler_dtype
        self.dtype = work_dt
        self.far_dtype = far_dt
        self.output_dtype = work_dt if cfg.return_work_dtype else wrangler_dtype
        self._use_fp16_storage = (resolved_mode == "fp16") and (not is_cplx)
        self._use_fp16_complex_leaf = (resolved_mode == "fp16") and is_cplx

    def _build_per_kernel_raw_plans(
        self,
        target_kernels: list[Any],
        *,
        device_tree: Any,
        root_extent: float,
        n_q: int,
        raw_counts: np.ndarray,
        box_centers_host: np.ndarray,
        box_levels_host: np.ndarray,
        box_starts_tgt_host: np.ndarray,
        trav_tboxes_host: np.ndarray,
        trav_nstarts_host: np.ndarray,
        trav_nlists_host: np.ndarray,
        nlists_dev: cla.Array,
        engine_name: str,
    ) -> list[tuple[list[Any], Any, Callable[[int, int], np.ndarray], Any, List1CanonicalCSRPlan, bool]]:
        """Validate tables and construct canonical List 1 CSR plans for each target kernel."""
        w = self.wrangler
        queue = w.queue
        counts_host = np.zeros(int(box_centers_host.shape[1]), dtype=np.int32)
        counts_host[: len(raw_counts)] = raw_counts
        particle_local_ids_host = _compute_box_local_ids(queue, device_tree, n_q).get(queue)
        case_encoding_bias = float(
            (w.list1_extra_kwargs or {}).get("case_encoding_bias", CASE_ENCODING_BIAS_DEFAULT)
        )
        per_knl_raw = []
        for out_knl in target_kernels:
            tables = w.near_field_table[repr(out_knl)]
            table_ext = float(tables[0].source_box_extent)
            table_start_lev = int(round(math.log2(float(root_extent) / table_ext)))
            payload, _ = _nearfield_payload_for_kernel(w, queue, out_knl, tables)
            n_tbl = int(payload["table_data_shapes"]["n_tables"])
            policy = get_kernel_scaling_policy(out_knl, n_tbl, w.list1_extra_kwargs, box_name="sbox")
            scaling_info = scaling_power_and_log_flag(out_knl, n_tbl, w.list1_extra_kwargs)
            if scaling_info is None:
                raise RuntimeError(f"{engine_name} requires supported scaling policy for {out_knl!r}")
            scaling_power, has_log_disp = scaling_info
            check_single_table_source_levels(
                queue,
                policy,
                nlists_dev,
                device_tree.box_levels,
                table_start_lev,
                validation_cache=w._table_layout_validation_cache,
            )
            orbit_meta = payload["get_orbit_metadata"]()
            plan = build_list1_loopy_plan(
                queue=queue,
                orbit_data=orbit_meta,
                box_centers=box_centers_host,
                box_levels=box_levels_host,
                box_target_starts=box_starts_tgt_host,
                box_target_counts=counts_host,
                particle_local_ids=particle_local_ids_host,
                target_boxes=trav_tboxes_host,
                neighbor_source_boxes_starts=trav_nstarts_host,
                neighbor_source_boxes_lists=trav_nlists_host,
                root_extent=float(root_extent),
                table_root_extent=table_ext,
                table_starting_level=table_start_lev,
                case_encoding_bias=case_encoding_bias,
                scaling_power=scaling_power,
                has_log_disp=has_log_disp,
                per_level_tables=(policy.mode == "per_level_tables"),
                potential_kind=int(w.potential_kind),
            )
            if plan is None:
                raise RuntimeError(f"{engine_name} requires fully populated q^d boxes")
            per_knl_raw.append(
                (tables, orbit_meta, payload["unpack_orbit_matrix"], policy, plan, policy.mode == "per_level_tables")
            )
        return per_knl_raw

    def _fold_and_pack_octant(
        self,
        mat: np.ndarray,
        col_parities: list[int],
        dtype: np.dtype,
        *,
        oct_meta: _OctantButterflyMeta | None = None,
        verify_tol: float = 1e-11,
    ) -> _ParitySparseMatrixDev:
        """Fold *mat* into positive-octant parity sectors and pack to device."""
        om = self._oct_meta if oct_meta is None else oct_meta
        m_oct = _fold_modal_to_octant_matrix(mat, col_parities, om, verify_tol=verify_tol)
        return _pack_parity_matrix(
            self.wrangler.queue, m_oct.astype(dtype), tol=0.0, n_par_blocks=om.n_par
        )

    def _probe_sumpy_e2p_basis(
        self,
        actx: Any,
        loc_exp: Any,
        out_knl: Any,
        pts_c_unit: np.ndarray,
        b_ext: float,
        rscale: float,
        *,
        dim: int,
        col_indices: list[int] | None = None,
        probe_dtype: Any,
        out_dtype: np.dtype[Any],
    ) -> np.ndarray:
        """Evaluate or probe Sumpy ``E2PFromSingleBox`` on a box of extent *b_ext*."""
        from sumpy.e2p import E2PFromSingleBox

        pts_scaled = b_ext * pts_c_unit
        kkw = self.wrangler.kernel_extra_kwargs or {}
        loc_with_base = loc_exp.with_kernel(out_knl.get_base_kernel())
        fast = _eval_conforming_taylor_basis_numpy(
            loc_with_base,
            out_knl,
            pts_scaled,
            rscale,
            kernel_extra_kwargs=kkw,
            col_indices=col_indices,
            out_dtype=out_dtype,
        )
        if fast is not None:
            return fast

        n_q, n_loc = pts_c_unit.shape[1], len(loc_exp)
        cols = list(range(n_loc)) if col_indices is None else col_indices
        n_cols = len(cols)
        eye_mat = np.zeros((n_cols, n_loc), dtype=probe_dtype)
        for row, col in enumerate(cols):
            eye_mat[row, col] = 1.0

        l2p_knl = E2PFromSingleBox(loc_with_base, [out_knl])
        tgt_tile = np.tile(pts_scaled, (1, n_cols))
        pot_dev = _unwrap_single(
            l2p_knl(
                actx,
                centers=actx.from_numpy(np.zeros((dim, n_cols), dtype=np.float64)),
                targets=obj_array_1d(
                    [actx.from_numpy(np.ascontiguousarray(tgt_tile[a])) for a in range(dim)]
                ),
                target_boxes=actx.from_numpy(np.arange(n_cols, dtype=np.int32)),
                box_target_starts=actx.from_numpy(
                    _compact_index_array(np.arange(n_cols + 1, dtype=np.int64) * int(n_q))
                ),
                box_target_counts_nonchild=actx.from_numpy(np.full(n_cols, n_q, dtype=np.int32)),
                src_expansions=actx.from_numpy(eye_mat),
                rscale=float(rscale),
                src_base_ibox=0,
                **kkw,
            )
        )
        return np.ascontiguousarray(actx.to_numpy(pot_dev).reshape(n_cols, n_q).T)

    def _build_target_kernel_state(
        self,
        pk: _ParsedPDEKernel,
        raw_entry: tuple[list[Any], Any, Callable[[int, int], np.ndarray], Any, List1CanonicalCSRPlan, bool],
        *,
        dim: int,
        q: int,
        n_q: int,
        n_src: int,
        n_tgt_H: int,
        root_extent: float,
        inv_scale_factor: float,
        is_homogeneous: bool,
        src_raw_par: list[int],
        oct_meta: _OctantButterflyMeta,
        tbox_levels: np.ndarray,
        tbox_ext: np.ndarray,
        active_tgt_levels: list[int],
        c_to_tbl: np.ndarray,
        w_c_unit: np.ndarray,
        sw_tbl: np.ndarray,
        V_src: np.ndarray,
        V_H_base_unit: np.ndarray | None,
        P_H_base_unit: np.ndarray | None,
        P_H_base_by_lev: dict[int, np.ndarray],
        R_H_base_unit: np.ndarray | None,
        R_H_base_by_lev: dict[int, np.ndarray],
        S_up_unit_by_alpha: dict[tuple[int, ...], tuple[np.ndarray, np.ndarray]],
        S_up_lev_by_alpha: dict[tuple[int, tuple[int, ...]], tuple[np.ndarray, np.ndarray]],
        use_svd_attempt: bool,
        svd_tol: float | None = None,
        use_orbit_resident: bool = False,
        modes_src_act: Sequence[tuple[int, ...]] | None = None,
        tgt_parities: Sequence[int] | None = None,
        tgt_perm_mats_unit: Sequence[np.ndarray | None] | None = None,
        tgt_perm_mats_by_lev: dict[int, Sequence[np.ndarray | None]] | None = None,
    ) -> tuple[_TargetKernelState, int, int, int]:
        """Build compressed List 1 and ``S_up`` state for a single target kernel."""
        queue = self.wrangler.queue
        cfg = self.config
        tables, orbit_meta, unpack_orbit_matrix, _policy, plan, _is_per_lev = raw_entry
        tbl0 = tables[0]
        tbl_ext0 = float(tbl0.source_box_extent)
        d_alpha, d_ord, d_sgn = pk.total_deriv_alpha, pk.total_deriv_order, pk.deriv_sign
        up_pow = pk.base_power - d_ord
        up_col_par = [p ^ pk.up_parity_flip for p in src_raw_par]

        S_up_oct_unit: _ParitySparseMatrixDev | None = None
        tbox_up_scale_dev: cla.Array | None = None
        S_up_oct_by_lev: dict[int, _ParitySparseMatrixDev] = {}
        if is_homogeneous:
            _, s_raw_u = S_up_unit_by_alpha[d_alpha]
            S_up_oct_unit = self._fold_and_pack_octant(s_raw_u, up_col_par, self.dtype, oct_meta=oct_meta)
            tbox_up_scale_dev = cla.to_device(
                queue, (inv_scale_factor * d_sgn * (tbox_ext**up_pow)).astype(self.dtype)
            )
        else:
            for lv in active_tgt_levels:
                b_l = float(root_extent) * (0.5**lv)
                _, s_raw_lv = S_up_lev_by_alpha[(lv, d_alpha)]
                S_up_oct_by_lev[lv] = self._fold_and_pack_octant(
                    (inv_scale_factor * d_sgn * (b_l**up_pow)) * s_raw_lv,
                    up_col_par,
                    self.dtype,
                    oct_meta=oct_meta,
                )

        pair_case_host = plan.pair_case_dev.get(queue=queue)
        pair_mat_host = plan.pair_mat_id_dev.get(queue=queue)
        pair_scale_host = plan.pair_scale_dev.get(queue=queue)
        csr_starts_host = plan.csr_starts_dev.get(queue=queue)
        n_orbits = int(orbit_meta.n_orbits)

        if plan.n_pairs > 0:
            pair_tlev = (pair_mat_host[: plan.n_pairs] // n_orbits).astype(np.int64, copy=False)
            pair_case_sub = pair_case_host[: plan.n_pairs].astype(np.int64, copy=False)
            pair_tgt_lv = (
                np.zeros(plan.n_pairs, dtype=np.int64)
                if is_homogeneous
                else np.repeat(tbox_levels, np.diff(csr_starts_host)).astype(np.int64, copy=False)
            )
            c_span = max(int(pair_case_sub.max()) + 1, 1)
            lv_span = max(int(pair_tgt_lv.max()) + 1, 1)
            packed = (pair_tlev * lv_span + pair_tgt_lv) * c_span + pair_case_sub
            max_key = int(packed.max())
            if max_key < 1_000_000:
                uniq_packed = np.flatnonzero(np.bincount(packed, minlength=max_key + 1) > 0)
                lut = np.empty(max_key + 1, dtype=np.int32)
                lut[uniq_packed] = np.arange(uniq_packed.size, dtype=np.int32)
                pair_comp_cid = np.ascontiguousarray(lut[packed], dtype=np.int32)
            else:
                uniq_packed, inv = np.unique(packed, return_inverse=True)
                pair_comp_cid = np.ascontiguousarray(inv, dtype=np.int32)
            u_c = uniq_packed % c_span
            u_rem = uniq_packed // c_span
            unique_keys = [
                (int(tl), int(tlv), int(c))
                for tl, tlv, c in zip((u_rem // lv_span).tolist(), (u_rem % lv_span).tolist(), u_c.tolist(), strict=True)
            ]
        else:
            unique_keys = [(0, active_tgt_levels[0] if active_tgt_levels else 0, 0)]
            pair_comp_cid = np.zeros(0, dtype=np.int32)

        n_comp_cases = len(unique_keys)
        self_cids = {cid for cid, cv in enumerate(tbl0.interaction_case_vecs) if all(int(v) == 0 for v in cv)}
        keys_by_orbit: dict[tuple[int, int], list[tuple[int, int, int]]] = {}
        for idx_k, (tlev, tgt_lv, cid) in enumerate(unique_keys):
            keys_by_orbit.setdefault((tlev, int(orbit_meta.case_to_orbit[cid])), []).append((idx_k, tgt_lv, cid))

        tf_kind = resolve_transform_kind(queue, cfg.transform)[0]

        disp_w_src_dev: cla.Array | None = None
        disp_source_factor_dev: cla.Array | None = None
        if plan.disp_source_factor_dev is not None:
            assert V_H_base_unit is not None
            v0 = complex(V_H_base_unit[0, 0]) if self.dtype.kind == "c" else float(V_H_base_unit[0, 0])
            if not np.allclose(V_H_base_unit[:, 0], v0, rtol=1e-12, atol=1e-13):
                raise RuntimeError("Expected mode 0 of Sumpy LinearPDEConforming basis to be constant")
            int_v_src = (inv_scale_factor * (tbl_ext0**dim) / v0) * (w_c_unit @ V_src)
            disp_w_src_dev = cla.to_device(queue, np.ascontiguousarray(int_v_src, dtype=self.dtype))
            disp_source_factor_dev = cla.to_device(
                queue, plan.disp_source_factor_dev.get(queue=queue).astype(self.dtype)
            )

        pair_scale_cast = np.ascontiguousarray(pair_scale_host[: plan.n_pairs].astype(self.dtype))

        if use_orbit_resident:
            assert modes_src_act is not None and tgt_parities is not None
            orbit_tables = build_orbit_resident_projected_tables(
                dim=dim,
                q=q,
                keys_by_orbit=keys_by_orbit,
                unpack_orbit_matrix=unpack_orbit_matrix,
                orbit_meta=orbit_meta,
                c_to_tbl=c_to_tbl,
                v_src=V_src,
                modes_src_act=modes_src_act,
                p_tgt_unit=P_H_base_unit,
                p_tgt_by_lev=P_H_base_by_lev,
                tgt_parities=tgt_parities,
                tgt_perm_mats_unit=tgt_perm_mats_unit,
                tgt_perm_mats_by_lev=tgt_perm_mats_by_lev or {},
                is_homogeneous=is_homogeneous,
                self_cids=self_cids,
                tables=tables,
                s_up_unit_by_alpha=S_up_unit_by_alpha,
                s_up_lev_by_alpha=S_up_lev_by_alpha,
                d_alpha=d_alpha,
                d_sgn=d_sgn,
                up_pow=up_pow,
                inv_scale_factor=inv_scale_factor,
                out_dtype=self.dtype,
                n_comp_cases=n_comp_cases,
                svd_tol=svd_tol if use_svd_attempt else None,
                svd_rank_ratio=cfg.list1_svd_rank_ratio,
                use_fp16_storage=self._use_fp16_storage,
                queue=queue,
            )
            tile_b_orb = (
                _choose_gpu_stream_tile_b(
                    queue,
                    n_tgt_H,
                    self.dtype,
                    n_src=n_src,
                    gemm_threshold_bytes=cfg.list1_stream_gemm_threshold_bytes,
                )
                if tf_kind == "gpu"
                else 4
            )
            orbit_plan = build_pde_list1_orbit_plan(
                queue,
                csr_starts_host,
                plan.pair_sbox_dev.get(queue=queue)[: plan.n_pairs],
                pair_comp_cid,
                pair_scale_cast,
                orbit_tables,
                tile_b=tile_b_orb,
            )
            keep_csr_orb = disp_w_src_dev is not None
            compact_plan_orb = _PDEList1Plan(
                n_active_boxes=plan.n_active_boxes,
                n_tboxes=plan.n_tboxes,
                n_pairs=plan.n_pairs,
                csr_starts_dev=plan.csr_starts_dev if keep_csr_orb else None,
                pair_sbox_dev=plan.pair_sbox_dev if keep_csr_orb else None,
            )
            return (
                _TargetKernelState(
                    parsed=pk,
                    plan=compact_plan_orb,
                    n_comp_cases=n_comp_cases,
                    T_cases_T_dev=None,
                    T_cases_T_host=None,
                    pair_cid_dev=None,
                    pair_scale_dev=None,
                    disp_w_src_dev=disp_w_src_dev,
                    disp_source_factor_dev=disp_source_factor_dev,
                    S_up_oct_unit=S_up_oct_unit,
                    tbox_up_scale_dev=tbox_up_scale_dev,
                    S_up_oct_by_lev=S_up_oct_by_lev,
                    l2p_by_lev={},
                    orbit_tables=orbit_tables,
                    orbit_plan=orbit_plan,
                ),
                orbit_tables.orbit_table_bytes,
                orbit_tables.dense_expanded_bytes,
                orbit_tables.orbit_device_bytes,
            )

        use_gpu_orbit_gemm = (
            tf_kind == "gpu"
            and bool(int(queue.device.type) & int(cl.device_type.GPU))
            and int(getattr(queue.device, "max_work_group_size", 0)) >= 512
            and n_q >= 216
        )

        dense_cases_host: dict[int, np.ndarray] = {}
        svd_factors_host: dict[int, tuple[np.ndarray, np.ndarray]] = {}
        T_cases_T_host: np.ndarray | None = (
            None if use_svd_attempt else np.empty((n_comp_cases, n_src, n_tgt_H), dtype=self.dtype)
        )
        _project_orbit_cases(
            queue,
            self._mem_pool,
            keys_by_orbit=keys_by_orbit,
            unpack_orbit_matrix=unpack_orbit_matrix,
            orbit_meta=orbit_meta,
            c_to_tbl=c_to_tbl,
            V_src=V_src,
            P_H_base_unit=P_H_base_unit,
            P_H_base_by_lev=P_H_base_by_lev,
            is_homogeneous=is_homogeneous,
            self_cids=self_cids,
            tables=tables,
            S_up_unit_by_alpha=S_up_unit_by_alpha,
            S_up_lev_by_alpha=S_up_lev_by_alpha,
            d_alpha=d_alpha,
            d_sgn=d_sgn,
            up_pow=up_pow,
            inv_scale_factor=inv_scale_factor,
            T_cases_T_host=T_cases_T_host,
            use_gpu_gemm=use_gpu_orbit_gemm,
            sw_tbl=sw_tbl if use_svd_attempt else None,
            R_H_base_unit=R_H_base_unit if use_svd_attempt else None,
            R_H_base_by_lev=R_H_base_by_lev if use_svd_attempt else None,
            svd_tol=svd_tol if use_svd_attempt else None,
            svd_rank_ratio=cfg.list1_svd_rank_ratio,
            svd_factors_out=svd_factors_host if use_svd_attempt else None,
            dense_cases_out=dense_cases_host if use_svd_attempt else None,
            n_tgt_H_override=n_tgt_H if use_svd_attempt else None,
            out_dtype_override=self.dtype if use_svd_attempt else None,
        )
        if use_svd_attempt and not svd_factors_host:
            T_cases_T_host = np.empty((n_comp_cases, n_src, n_tgt_H), dtype=self.dtype)
            for idx_k, arr in dense_cases_host.items():
                T_cases_T_host[idx_k] = arr
            dense_cases_host.clear()

        case_dense_bytes = n_src * n_tgt_H * int(self.dtype.itemsize)
        table_dense_bytes_k = n_comp_cases * case_dense_bytes
        svd_bytes_k = sum(int(u.nbytes + v.nbytes) for u, v in svd_factors_host.values())

        gpu_plan: PDEList1GPUPlan | None = None
        cpu_plan: PDEList1CPUPlan | None = None
        stream_plan: PDEList1StreamPlan | None = None
        svd_factors: PDEList1SVDFactors | None = None
        T_cases_T_dev: cla.Array | dict[int, cla.Array] | None = None
        T_cases_T_keep: np.ndarray | dict[int, np.ndarray] | None = None
        T_cases_fp16_bits: dict[int, cla.Array | np.ndarray] | None = None
        T_cases_fp16_scales: dict[int, cla.Array | np.ndarray] | None = None
        pair_cid_dev: cla.Array | None = None
        pair_scale_dev: cla.Array | None = None
        table_dev_bytes_k = 0

        def _make_stream_plan(cpu_tile: int) -> PDEList1StreamPlan:
            tile_b = (
                _choose_gpu_stream_tile_b(
                    queue, n_tgt_H, self.dtype, n_src=n_src,
                    gemm_threshold_bytes=cfg.list1_stream_gemm_threshold_bytes,
                )
                if tf_kind == "gpu"
                else cpu_tile
            )
            return build_pde_list1_stream_plan(
                queue, csr_starts_host, plan.pair_sbox_dev.get(queue=queue)[: plan.n_pairs],
                pair_comp_cid, pair_scale_cast, tile_b=tile_b,
            )

        def _pack_svd_factors(dense_keys: frozenset[int], use_stream: bool, eff_bytes: int) -> tuple[PDEList1SVDFactors, int]:
            ranks_k = {cid: int(uv[0].shape[1]) for cid, uv in svd_factors_host.items()}
            if use_stream:
                return PDEList1SVDFactors(
                    ranks=ranks_k, factors_host=svd_factors_host, factors_dev=None,
                    dense_case_ids=dense_keys, n_src=n_src, n_tgt=n_tgt_H,
                    total_dense_bytes=table_dense_bytes_k, total_effective_bytes=eff_bytes,
                ), 0
            f_dev = {cid: (cla.to_device(queue, u_c), cla.to_device(queue, v_c)) for cid, (u_c, v_c) in svd_factors_host.items()}
            svd_factors_host.clear()
            return PDEList1SVDFactors(
                ranks=ranks_k, factors_host=None, factors_dev=f_dev,
                dense_case_ids=dense_keys, n_src=n_src, n_tgt=n_tgt_H,
                total_dense_bytes=table_dense_bytes_k, total_effective_bytes=eff_bytes,
            ), svd_bytes_k

        if self._use_fp16_storage:
            dense_map = (
                dense_cases_host
                if svd_factors_host
                else {cid: T_cases_T_host[cid] for cid in range(n_comp_cases)}  # type: ignore[index]
            )
            bits_h: dict[int, np.ndarray] = {}
            scales_h: dict[int, np.ndarray] = {}
            fp16_bytes = 0
            for cid, arr in dense_map.items():
                f16_t, sc_col = per_box_rescale(np.ascontiguousarray(arr.T, dtype=np.float32))
                b_u16 = np.ascontiguousarray(f16_t.T.view(np.uint16))
                bits_h[cid], scales_h[cid] = b_u16, sc_col
                fp16_bytes += int(b_u16.nbytes + sc_col.nbytes)
            table_bytes_k = fp16_bytes + svd_bytes_k
            use_stream = table_bytes_k > int(cfg.list1_stream_threshold_bytes)
            stream_plan = _make_stream_plan(4)
            if use_stream:
                T_cases_fp16_bits, T_cases_fp16_scales = bits_h, scales_h
            else:
                T_cases_fp16_bits = {c: cla.to_device(queue, b) for c, b in bits_h.items()}
                T_cases_fp16_scales = {c: cla.to_device(queue, s) for c, s in scales_h.items()}
                table_dev_bytes_k += fp16_bytes
            if svd_factors_host:
                svd_factors, svd_dev_b = _pack_svd_factors(frozenset(dense_map.keys()), use_stream, table_bytes_k)
                table_dev_bytes_k += svd_dev_b
            dense_cases_host.clear()
            T_cases_T_host = None
            keep_csr = disp_w_src_dev is not None
        else:
            table_bytes_k = (
                len(dense_cases_host) * case_dense_bytes + svd_bytes_k
                if svd_factors_host
                else int(T_cases_T_host.nbytes)  # type: ignore[union-attr]
            )
            use_stream = table_bytes_k > int(cfg.list1_stream_threshold_bytes)
            if svd_factors_host:
                stream_plan = _make_stream_plan(4)
                dense_cids_k = frozenset(dense_cases_host.keys())
                if use_stream:
                    T_cases_T_keep = dense_cases_host
                else:
                    T_cases_T_dev = {c: cla.to_device(queue, a) for c, a in dense_cases_host.items()}
                    table_dev_bytes_k += len(dense_cases_host) * case_dense_bytes
                    dense_cases_host.clear()
                svd_factors, svd_dev_b = _pack_svd_factors(dense_cids_k, use_stream, table_bytes_k)
                table_dev_bytes_k += svd_dev_b
                keep_csr = disp_w_src_dev is not None
            elif use_stream:
                assert T_cases_T_host is not None
                T_cases_T_keep = T_cases_T_host
                stream_plan = _make_stream_plan(1)
                keep_csr = disp_w_src_dev is not None
            else:
                assert T_cases_T_host is not None
                T_cases_T_dev = cla.to_device(queue, T_cases_T_host)
                table_dev_bytes_k += int(T_cases_T_dev.nbytes)
                del T_cases_T_host
                if tf_kind == "gpu":
                    pair_sbox_h = plan.pair_sbox_dev.get(queue=queue)[: plan.n_pairs]
                    if n_src <= 144 and n_tgt_H <= 64:
                        gpu_plan = build_pde_list1_gpu_plan(queue, csr_starts_host, pair_sbox_h, pair_comp_cid, pair_scale_cast)
                    else:
                        cpu_plan = build_pde_list1_cpu_plan(
                            queue, csr_starts_host, pair_sbox_h, pair_comp_cid, pair_scale_cast,
                            tile_b=_choose_gpu_stream_tile_b(queue, n_tgt_H, self.dtype),
                        )
                elif n_tgt_H >= 64:
                    cpu_plan = build_pde_list1_cpu_plan(
                        queue, csr_starts_host, plan.pair_sbox_dev.get(queue=queue)[: plan.n_pairs],
                        pair_comp_cid, pair_scale_cast,
                    )
                pair_cid_dev = cla.to_device(queue, pair_comp_cid)
                pair_scale_dev = cla.to_device(queue, pair_scale_cast)
                keep_csr = True

        compact_plan = _PDEList1Plan(
            n_active_boxes=plan.n_active_boxes,
            n_tboxes=plan.n_tboxes,
            n_pairs=plan.n_pairs,
            csr_starts_dev=plan.csr_starts_dev if keep_csr else None,
            pair_sbox_dev=plan.pair_sbox_dev if keep_csr else None,
        )
        return (
            _TargetKernelState(
                parsed=pk,
                plan=compact_plan,
                n_comp_cases=n_comp_cases,
                T_cases_T_dev=T_cases_T_dev,
                T_cases_T_host=T_cases_T_keep,
                pair_cid_dev=pair_cid_dev,
                pair_scale_dev=pair_scale_dev,
                disp_w_src_dev=disp_w_src_dev,
                disp_source_factor_dev=disp_source_factor_dev,
                S_up_oct_unit=S_up_oct_unit,
                tbox_up_scale_dev=tbox_up_scale_dev,
                S_up_oct_by_lev=S_up_oct_by_lev,
                l2p_by_lev={},
                gpu_plan=gpu_plan,
                cpu_plan=cpu_plan,
                stream_plan=stream_plan,
                svd_factors=svd_factors,
                T_cases_fp16_bits=T_cases_fp16_bits,
                T_cases_fp16_scales=T_cases_fp16_scales,
            ),
            table_bytes_k,
            table_dense_bytes_k,
            table_dev_bytes_k,
        )

    def _setup_common(
        self,
        *,
        device_tree: Any,
        root_extent: float,
        nsources: int,
        dim: int,
        dtype: np.dtype,
        inv_scale_factor: float,
        raw_counts: np.ndarray,
        box_centers_host: np.ndarray,
        box_levels_host: np.ndarray,
        box_starts_tgt_host: np.ndarray,
        box_starts_src_host: np.ndarray,
        trav_tboxes_host: np.ndarray,
        trav_nstarts_host: np.ndarray,
        trav_nlists_host: np.ndarray,
        nlists_dev: cla.Array,
        probe_conforming_basis: Callable[
            [Any, Any, np.ndarray, int, int, float | None, int | None], np.ndarray
        ],
        engine_name: str,
    ) -> dict[str, Any]:
        """Build shared geometry, Chebyshev/bubble bases, ``H_{deg_H}``, and List 1 state."""
        import sumpy.expansion.local as sel

        w = self.wrangler
        cfg = self.config
        queue = w.queue
        q = int(w.quad_order)
        n_q = q**dim
        self._resolve_precision_state(dtype, q, queue)

        kkw = w.kernel_extra_kwargs or {}
        target_kernels = list(w.tree_indep.target_kernels)
        parsed_tgts: list[_ParsedPDEKernel] = []
        for k in target_kernels:
            pk = _parse_pde_kernel(k, kkw)
            assert pk is not None
            parsed_tgts.append(pk)
        ref0 = parsed_tgts[0]
        base_knl, sigma = ref0.base_kernel, ref0.sigma
        is_homogeneous = sigma == 0.0

        per_knl_raw = self._build_per_kernel_raw_plans(
            target_kernels,
            device_tree=device_tree,
            root_extent=root_extent,
            n_q=n_q,
            raw_counts=raw_counts,
            box_centers_host=box_centers_host,
            box_levels_host=box_levels_host,
            box_starts_tgt_host=box_starts_tgt_host,
            trav_tboxes_host=trav_tboxes_host,
            trav_nstarts_host=trav_nstarts_host,
            trav_nlists_host=trav_nlists_host,
            nlists_dev=nlists_dev,
            engine_name=engine_name,
        )

        # Canonical GL geometry and box index mappings
        tables0, _, _, _, plan0, _ = per_knl_raw[0]
        tbl0_ref = tables0[0]
        xi_1d, w_1d, _, C_gl_to_cheb_1d = _build_1d_gl_to_cheb(q)
        pts_tbl_unit = np.asarray(tbl0_ref.q_points, dtype=np.float64).T / float(tbl0_ref.source_box_extent) - 0.5
        strides = np.array([q ** (dim - 1 - a) for a in range(dim)], dtype=np.int64)
        tbl_to_c = sum(
            np.argmin(np.abs(pts_tbl_unit[ax, :, None] - xi_1d[None, :]), axis=1) * strides[ax]
            for ax in range(dim)
        )
        if len(np.unique(tbl_to_c)) != n_q:
            raise RuntimeError("tbl0.q_points did not form a bijection with tensor-product GL grid")
        c_to_tbl = np.empty(n_q, dtype=np.int64)
        c_to_tbl[tbl_to_c] = np.arange(n_q, dtype=np.int64)

        box_gidx_src = plan0.box_gather_idx_i32_dev if plan0.box_gather_idx_i32_dev is not None else plan0.box_gather_idx_dev
        tgt_gidx_src = plan0.target_gather_idx_i32_dev if plan0.target_gather_idx_i32_dev is not None else plan0.target_gather_idx_dev
        box_gidx_c = _compact_index_array(box_gidx_src.get(queue=queue)[:, c_to_tbl])
        tgt_gidx_c = _compact_index_array(tgt_gidx_src.get(queue=queue)[:, c_to_tbl])

        pts_c_unit = np.stack([g.ravel() for g in np.meshgrid(*([xi_1d] * dim), indexing="ij")], axis=0)
        w_c_unit = w_1d
        for _ in range(dim - 1):
            w_c_unit = np.multiply.outer(w_c_unit, w_1d)
        w_c_unit = w_c_unit.ravel()

        n_boxes_total = int(box_levels_host.size)
        full_bids = np.flatnonzero(np.asarray(raw_counts) == n_q)
        box_to_active = _match_starts_to_compact(box_gidx_c, box_starts_src_host, full_bids, n_boxes_total)
        box_to_tgt_pos = _match_starts_to_compact(tgt_gidx_c, box_starts_tgt_host, full_bids, n_boxes_total)

        tbox_levels = np.empty(plan0.n_tboxes, dtype=np.int32)
        tbox_active_idx = np.empty(plan0.n_tboxes, dtype=np.int32)
        tgt_bids = np.flatnonzero(box_to_tgt_pos >= 0)
        if tgt_bids.size > 0:
            tp_arr = box_to_tgt_pos[tgt_bids]
            tbox_levels[tp_arr] = box_levels_host[tgt_bids].astype(np.int32, copy=False)
            tbox_active_idx[tp_arr] = box_to_active[tgt_bids]
        tbox_ext = float(root_extent) * (0.5 ** tbox_levels.astype(np.float64))

        active_bids = np.flatnonzero(box_to_active >= 0)
        active_src_levels = np.unique(box_levels_host[active_bids]).astype(int).tolist() if active_bids.size else []
        active_tgt_levels = np.unique(tbox_levels).astype(int).tolist() if tbox_levels.size else []

        tgt_pos_by_lev_dev: dict[int, cla.Array] = {}
        tgt_act_by_lev_dev: dict[int, cla.Array] = {}
        tgt_gidx_by_lev_dev: dict[int, cla.Array] = {}
        if not is_homogeneous:
            for lv in active_tgt_levels:
                pos_lv = np.flatnonzero(tbox_levels == lv).astype(np.int32)
                tgt_pos_by_lev_dev[lv] = cla.to_device(queue, np.ascontiguousarray(pos_lv))
                tgt_act_by_lev_dev[lv] = cla.to_device(queue, np.ascontiguousarray(tbox_active_idx[pos_lv], dtype=np.int32))
                tgt_gidx_by_lev_dev[lv] = cla.to_device(queue, _compact_index_array(tgt_gidx_c[pos_lv]))

        oct_meta = _build_octant_butterfly_meta(queue, dim, q, self.dtype)
        self._oct_meta = oct_meta

        # Source Chebyshev modal basis + optional oblique muted-bubble stripping
        modes_src = select_chebyshev_mode_indices(dim, q, cfg.source_truncation)
        mode_flat_idx = np.array([sum(m[a] * int(strides[a]) for a in range(dim)) for m in modes_src], dtype=np.int32)
        n_src_raw = len(modes_src)
        src_raw_par = [_mode_parity(m) for m in modes_src]
        all_deriv_alphas = list(dict.fromkeys([pk.total_deriv_alpha for pk in parsed_tgts]))
        pde_basis_kw = {
            "deriv_alphas": all_deriv_alphas,
            "pde_kind": ref0.pde_kind,
            "tensor_comps": ref0.tensor_comps,
            "mu": ref0.mu,
            "nu": ref0.nu,
        }

        use_strip = bool(cfg.strip_muted) and (is_homogeneous or len(active_src_levels) <= 1)
        if use_strip:
            strip_sigma = 0.0 if is_homogeneous else ((float(root_extent) * (0.5 ** active_src_levels[0])) ** 2) * sigma
            P_act, R_act, P_mut, U_mut_by_alpha = _strip_muted_bubbles_basis(
                dim, modes_src, pts_c_unit, sigma_hat=strip_sigma, **pde_basis_kw
            )
        else:
            P_act = R_act = np.eye(n_src_raw, dtype=np.float64)
            P_mut = np.zeros((0, n_src_raw), dtype=np.float64)
            U_mut_by_alpha = {a: np.zeros((n_q, 0), dtype=np.float64) for a in all_deriv_alphas}
        n_src = R_act.shape[1]

        V_axes = [chebvander(2.0 * pts_c_unit[a], q - 1) for a in range(dim)]
        V_src_raw = np.column_stack([np.prod([V_axes[a][:, m[a]] for a in range(dim)], axis=0) for m in modes_src])
        V_src = np.ascontiguousarray(V_src_raw @ R_act)

        # Determine whether active source modes form a pure column selection for orbit-resident B_d tables
        nnz_per_col = np.sum(np.abs(R_act) > 1e-14, axis=0)
        is_pure_src_sel = bool(
            np.all(nnz_per_col == 1) and np.allclose(R_act[np.abs(R_act) > 1e-14], 1.0)
        )
        modes_src_act: list[tuple[int, ...]] | None = None
        if is_pure_src_sel:
            modes_src_act = [
                modes_src[int(np.flatnonzero(np.abs(R_act[:, col_i]) > 1e-14)[0])]
                for col_i in range(n_src)
            ]

        use_orbit_resident = False
        if is_pure_src_sel and cfg.orbit_resident_tables is not False:
            if cfg.orbit_resident_tables is True:
                use_orbit_resident = True
            elif dim == 3 and int(cfg.list1_stream_threshold_bytes) >= 1024:
                max_uniq_cases = 0
                for _, _, _, _, raw_plan, _ in per_knl_raw:
                    if raw_plan.n_pairs > 0:
                        cids_p = raw_plan.pair_case_dev.get(queue=queue)[: raw_plan.n_pairs]
                        max_uniq_cases = max(max_uniq_cases, int(np.unique(cids_p).size))
                use_orbit_resident = max_uniq_cases > 27
        self.uses_folded_list1 = wants_orbit_fold(
            cfg, dim=dim, quad_order=q, dtype=self.dtype,
            precision_mode=self.precision_mode, pure_modes=is_pure_src_sel,
        )
        use_orbit_resident = use_orbit_resident or self.uses_folded_list1

        # Build undifferentiated target basis H_{deg_H}.
        # For 3D Laplace/Yukawa and real-k 3D Helmholtz with deg_H > 28 (where
        # Sumpy's monomial Taylor basis loses float64 conditioning), evaluate
        # via the exact L^2(B^3)-orthonormal solid-harmonic / Miller
        # spherical-Bessel recurrences.
        can_use_recurrence_3d = (
            dim == 3
            and ref0.pde_order == 2
            and (
                ref0.pde_kind == "laplace"
                or (
                    ref0.pde_kind == "yukawa"
                    and abs(complex(sigma).imag) == 0.0
                    and float(np.real(sigma)) >= 0.0
                )
                or (
                    ref0.pde_kind == "helmholtz"
                    and abs(complex(sigma).imag) == 0.0
                    and float(np.real(sigma)) <= 0.0
                )
            )
        )
        eff_pde_kind = ref0.pde_kind if can_use_recurrence_3d else None
        deg_H = (
            _default_harm_deg(dim, q, ref0.pde_order, pde_kind=eff_pde_kind)
            if cfg.harm_deg is None
            else int(cfg.harm_deg)
        )
        required_hd = _required_harm_deg(dim, q, ref0.pde_order, pde_kind=eff_pde_kind)
        if required_hd is not None and deg_H < required_hd:
            warnings.warn(
                f"PDE-conforming harm_deg={deg_H} is below the {dim}D accuracy "
                f"rule {required_hd} for quad_order={q}: the compressed "
                "List 1 then truncates smooth remainder content and its node "
                "error can exceed the plain tables' by orders of magnitude",
                UserWarning,
                skip_file_prefixes=(_PACKAGE_DIR,),
            )
        use_recurrence_3d = (
            can_use_recurrence_3d and deg_H > _MAX_3D_SECOND_ORDER_HARM_DEG
        )
        basis_dt = (
            np.dtype(np.complex128)
            if np.dtype(dtype).kind == "c"
            else np.dtype(np.float64)
        )
        if use_recurrence_3d:
            loc_H = None
            n_tgt_H_raw = (deg_H + 1) * (deg_H + 1)
            n_tgt_H = n_tgt_H_raw
            if n_tgt_H > n_q:
                raise ValueError(
                    f"PDE-conforming basis H_{deg_H} has {n_tgt_H} modes, exceeding "
                    f"{q}^{dim}={n_q} Gauss-Legendre nodes; reduce harm_deg."
                )
            h_ids: list[tuple[int, ...]] = []
            h_par = _solid_harmonic_axis_parities_3d(deg_H)
        else:
            loc_H = sel.LinearPDEConformingVolumeTaylorLocalExpansion(
                base_knl, deg_H, use_rscale=True
            )
            n_tgt_H_raw = len(loc_H)
            n_tgt_H = n_tgt_H_raw
            if n_tgt_H > n_q:
                raise ValueError(
                    f"PDE-conforming basis H_{deg_H} has {n_tgt_H} modes, exceeding "
                    f"{q}^{dim}={n_q} Gauss-Legendre nodes; reduce harm_deg."
                )
            h_ids = list(loc_H.get_coefficient_identifiers())
            h_par = [_mode_parity(mi) for mi in h_ids]

        def _probe_raw_vh(b_l: float | None, lv: int | None) -> np.ndarray:
            if use_recurrence_3d:
                return _eval_3d_recurrence_target_basis(
                    pts_c_unit,
                    deg_H,
                    ref0.pde_kind,
                    sigma=sigma,
                    box_extent=b_l,
                    out_dtype=basis_dt,
                )
            return probe_conforming_basis(
                loc_H, base_knl, pts_c_unit, deg_H, n_tgt_H_raw, b_l, lv
            )

        def _make_vh_raw_and_orth(
            b_l: float | None, lv: int | None
        ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, list[int]]:
            v_mat = _probe_raw_vh(b_l, lv)
            p_mat, q_orth, p_orth, q_par = _build_equilibrated_projector_with_orthonormal(
                v_mat, w_c_unit, deg_H, q, dim, col_parities=h_par
            )
            self._check_node_projection(q_orth, p_orth, deg_H, n_basis_cols=v_mat.shape[1])
            return v_mat, p_mat, q_orth, p_orth, q_par

        # u_p is taken of the whole density, not of its active part alone. The 3D
        # fourth-order default degree is too low for this: it truncates more of
        # the whole density's remainder than of the split form's, so those
        # kernels keep the split form.
        use_whole_density = dim == 2 or ref0.pde_order == 2

        def _make_sup_map(
            s_hat: float | complex, q_proj: np.ndarray, p_proj: np.ndarray
        ) -> dict[tuple[int, ...], tuple[np.ndarray, np.ndarray]]:
            up_map = _build_particular_solver_derivatives(
                dim, modes_src, pts_c_unit, sigma_hat=s_hat, **pde_basis_kw
            )
            out_m: dict[tuple[int, ...], tuple[np.ndarray, np.ndarray]] = {}
            for d_a, s_oh in up_map.items():
                s_act = np.ascontiguousarray(s_oh @ R_act)
                if use_whole_density:
                    s_raw = _whole_density_particular_operator(
                        s_oh, R_act, P_act, U_mut_by_alpha[d_a], P_mut, q_proj, p_proj
                    )
                else:
                    s_raw = np.ascontiguousarray(s_act @ P_act + U_mut_by_alpha[d_a] @ P_mut)
                out_m[d_a] = (s_act, s_raw)
            return out_m

        V_H_base_unit: np.ndarray | None = None
        P_H_base_unit: np.ndarray | None = None
        V_H_oct_unit_dev: _ParitySparseMatrixDev | None = None
        V_H_base_by_lev: dict[int, np.ndarray] = {}
        P_H_base_by_lev: dict[int, np.ndarray] = {}
        V_H_oct_by_lev_dev: dict[int, _ParitySparseMatrixDev] = {}
        S_up_unit_by_alpha: dict[tuple[int, ...], tuple[np.ndarray, np.ndarray]] = {}
        S_up_lev_by_alpha: dict[tuple[int, tuple[int, ...]], tuple[np.ndarray, np.ndarray]] = {}
        tgt_par_eff: list[int] = list(h_par)
        tgt_perm_mats_unit: Sequence[np.ndarray | None] | None = None
        tgt_perm_mats_by_lev: dict[int, Sequence[np.ndarray | None]] = {}
        m_h_to_q_unit: np.ndarray | None = None
        m_h_to_q_by_lev: dict[int, np.ndarray] = {}

        if use_orbit_resident:
            if is_homogeneous:
                v_raw_u = _probe_raw_vh(None, None)
                bd_u = build_bd_equivariant_target_basis(v_raw_u, w_c_unit, q, dim, h_par)
                self._check_node_projection(bd_u.Q_H, bd_u.P_Q, deg_H, n_basis_cols=v_raw_u.shape[1])
                n_tgt_H = bd_u.n_orth
                tgt_par_eff = list(bd_u.q_par)
                V_H_base_unit, P_H_base_unit = bd_u.Q_H, bd_u.P_Q
                V_H_oct_unit_dev = self._fold_and_pack_octant(bd_u.Q_H, tgt_par_eff, self.dtype, oct_meta=oct_meta)
                tgt_perm_mats_unit = bd_u.A_Q_by_perm
                m_h_to_q_unit = bd_u.M_H_to_Q
                S_up_unit_by_alpha = _make_sup_map(0.0, bd_u.Q_H, bd_u.P_Q)
            else:
                bd_by_lev = {}
                for lv in active_tgt_levels:
                    b_l = float(root_extent) * (0.5**lv)
                    v_raw_lv = _probe_raw_vh(b_l, lv)
                    bd_by_lev[lv] = build_bd_equivariant_target_basis(v_raw_lv, w_c_unit, q, dim, h_par)
                par_sigs = {(bd_lv.n_orth, bd_lv.q_par) for bd_lv in bd_by_lev.values()}
                if len(par_sigs) <= 1 and bd_by_lev:
                    rep_bd = next(iter(bd_by_lev.values()))
                    n_tgt_H = rep_bd.n_orth
                    tgt_par_eff = list(rep_bd.q_par)
                    for lv in active_tgt_levels:
                        b_l = float(root_extent) * (0.5**lv)
                        bd_lv = bd_by_lev[lv]
                        self._check_node_projection(bd_lv.Q_H, bd_lv.P_Q, deg_H, n_basis_cols=n_tgt_H_raw)
                        V_H_base_by_lev[lv], P_H_base_by_lev[lv] = bd_lv.Q_H, bd_lv.P_Q
                        V_H_oct_by_lev_dev[lv] = self._fold_and_pack_octant(
                            bd_lv.Q_H, tgt_par_eff, self.dtype, oct_meta=oct_meta
                        )
                        tgt_perm_mats_by_lev[lv] = bd_lv.A_Q_by_perm
                        m_h_to_q_by_lev[lv] = bd_lv.M_H_to_Q
                        for d_a, pair in _make_sup_map((b_l * b_l) * sigma, bd_lv.Q_H, bd_lv.P_Q).items():
                            S_up_lev_by_alpha[(lv, d_a)] = pair
                else:
                    use_orbit_resident = False
                    self.uses_folded_list1 = False
                    if cfg.list1_fold is True:
                        raise List1FoldUnsupportedError(
                            "the folded List 1 needs one target basis size on all "
                            "levels, and the levels of this tree differ"
                        )

        if not use_orbit_resident:
            # Promote the stored target basis to the parity-blocked L2(w)-orthonormal
            # pair (Q_orth, P_orth) whenever the raw Taylor basis is ill-conditioned
            # or rank-deficient on the GL grid (e.g. 3D q >= 6), avoiding multi-digit
            # cancellation in V_H @ (P_H @ x) and improving FP32/FP64 dynamic range.
            if is_homogeneous:
                v_u, p_u, q_orth_u, p_orth_u, q_par_u = _make_vh_raw_and_orth(None, None)
                raw_amp_u = float(np.max(np.abs(v_u))) * float(np.max(np.abs(p_u)))
                if raw_amp_u > 1e3 or q_orth_u.shape[1] < n_tgt_H:
                    n_tgt_H = int(q_orth_u.shape[1])
                    tgt_par_eff = list(q_par_u)
                    V_H_base_unit, P_H_base_unit = q_orth_u, p_orth_u
                    V_H_oct_unit_dev = self._fold_and_pack_octant(
                        q_orth_u, tgt_par_eff, self.dtype, oct_meta=oct_meta
                    )
                    m_h_to_q_unit = np.ascontiguousarray(p_orth_u @ v_u)
                else:
                    V_H_base_unit, P_H_base_unit = v_u, p_u
                    V_H_oct_unit_dev = self._fold_and_pack_octant(
                        v_u, h_par, self.dtype, oct_meta=oct_meta
                    )
                S_up_unit_by_alpha = _make_sup_map(0.0, q_orth_u, p_orth_u)
            else:
                lev_entries = {
                    lv: _make_vh_raw_and_orth(float(root_extent) * (0.5**lv), lv)
                    for lv in active_tgt_levels
                }
                need_orth = any(
                    float(np.max(np.abs(v_lv))) * float(np.max(np.abs(p_lv))) > 1e3
                    or q_orth_lv.shape[1] < n_tgt_H
                    for v_lv, p_lv, q_orth_lv, _, _ in lev_entries.values()
                )
                par_sigs_nr = {
                    (int(q_orth_lv.shape[1]), tuple(q_par_lv))
                    for _, _, q_orth_lv, _, q_par_lv in lev_entries.values()
                }
                use_orth_all = need_orth and len(par_sigs_nr) <= 1 and bool(lev_entries)
                if use_orth_all:
                    rep_n, rep_par = next(iter(par_sigs_nr))
                    n_tgt_H = rep_n
                    tgt_par_eff = list(rep_par)
                for lv in active_tgt_levels:
                    b_l = float(root_extent) * (0.5**lv)
                    v_lv, p_lv, q_orth_lv, p_orth_lv, _q_par_lv = lev_entries[lv]
                    if use_orth_all:
                        V_H_base_by_lev[lv], P_H_base_by_lev[lv] = q_orth_lv, p_orth_lv
                        V_H_oct_by_lev_dev[lv] = self._fold_and_pack_octant(
                            q_orth_lv, tgt_par_eff, self.dtype, oct_meta=oct_meta
                        )
                        m_h_to_q_by_lev[lv] = np.ascontiguousarray(p_orth_lv @ v_lv)
                    else:
                        V_H_base_by_lev[lv], P_H_base_by_lev[lv] = v_lv, p_lv
                        V_H_oct_by_lev_dev[lv] = self._fold_and_pack_octant(
                            v_lv, h_par, self.dtype, oct_meta=oct_meta
                        )
                    for d_a, pair in _make_sup_map((b_l * b_l) * sigma, q_orth_lv, p_orth_lv).items():
                        S_up_lev_by_alpha[(lv, d_a)] = pair

        sw_tbl = np.ascontiguousarray(np.sqrt(w_c_unit[tbl_to_c]), dtype=np.float64)
        tf_kind_svd = resolve_transform_kind(queue, cfg.transform)[0]
        eff_svd_tol = resolve_orbit_svd_tol(
            cfg.orbit_svd_tol,
            precision_mode=self.precision_mode,
            precision_tol=cfg.precision_tol,
            list1_svd_tol=cfg.list1_svd_tol,
            dim=dim,
            quad_order=q,
            device_kind=tf_kind_svd,
            orbit_resident=use_orbit_resident,
        )
        self.resolved_orbit_svd_tol: float | None = eff_svd_tol
        use_svd_attempt = eff_svd_tol is not None
        R_H_base_unit = (
            np.ascontiguousarray(np.linalg.qr(V_H_base_unit, mode="r"))
            if (use_svd_attempt and not use_orbit_resident and is_homogeneous and V_H_base_unit is not None)
            else None
        )
        R_H_base_by_lev = (
            {lv: np.ascontiguousarray(np.linalg.qr(v_lv, mode="r")) for lv, v_lv in V_H_base_by_lev.items()}
            if (use_svd_attempt and not use_orbit_resident and not is_homogeneous)
            else {}
        )

        target_states: list[_TargetKernelState] = []
        total_table_bytes = total_table_dense_bytes = total_table_device_bytes = 0
        for pk, raw_entry in zip(parsed_tgts, per_knl_raw, strict=True):
            st, tb_k, td_k, tdev_k = self._build_target_kernel_state(
                pk,
                raw_entry,
                dim=dim,
                q=q,
                n_q=n_q,
                n_src=n_src,
                n_tgt_H=n_tgt_H,
                root_extent=root_extent,
                inv_scale_factor=inv_scale_factor,
                is_homogeneous=is_homogeneous,
                src_raw_par=src_raw_par,
                oct_meta=oct_meta,
                tbox_levels=tbox_levels,
                tbox_ext=tbox_ext,
                active_tgt_levels=active_tgt_levels,
                c_to_tbl=c_to_tbl,
                w_c_unit=w_c_unit,
                sw_tbl=sw_tbl,
                V_src=V_src,
                V_H_base_unit=V_H_base_unit,
                P_H_base_unit=P_H_base_unit,
                P_H_base_by_lev=P_H_base_by_lev,
                R_H_base_unit=R_H_base_unit,
                R_H_base_by_lev=R_H_base_by_lev,
                S_up_unit_by_alpha=S_up_unit_by_alpha,
                S_up_lev_by_alpha=S_up_lev_by_alpha,
                use_svd_attempt=use_svd_attempt,
                svd_tol=eff_svd_tol,
                use_orbit_resident=use_orbit_resident,
                modes_src_act=modes_src_act,
                tgt_parities=tgt_par_eff,
                tgt_perm_mats_unit=tgt_perm_mats_unit,
                tgt_perm_mats_by_lev=tgt_perm_mats_by_lev,
            )
            target_states.append(st)
            total_table_bytes += tb_k
            total_table_dense_bytes += td_k
            total_table_device_bytes += tdev_k

        compact_plan0 = target_states[0].plan
        self.dim, self.q, self.n_q = dim, q, n_q
        self.n_src, self.n_src_raw, self.n_tgt_H, self.harm_deg = n_src, n_src_raw, n_tgt_H, deg_H
        self.is_homogeneous, self.pde_kind = is_homogeneous, ref0.pde_kind
        self.n_target_kernels = len(target_states)
        self.n_comp_cases = target_states[0].n_comp_cases
        self.plan = compact_plan0
        self.table_bytes = total_table_bytes
        self.table_dense_bytes = total_table_dense_bytes
        fp64_item = 16 if self.wrangler_dtype.kind == "c" else 8
        work_item = max(1, int(self.dtype.itemsize))
        self.fp64_table_dense_bytes = int(total_table_dense_bytes * (fp64_item // work_item))
        self.table_device_bytes = total_table_device_bytes
        self.uses_orbit_resident_list1 = any(st.orbit_tables is not None for st in target_states)
        self.uses_streamed_list1 = any(
            st.T_cases_T_host is not None
            or (st.svd_factors is not None and st.svd_factors.factors_host is not None)
            or (st.T_cases_fp16_bits is not None and any(isinstance(v, np.ndarray) for v in st.T_cases_fp16_bits.values()))
            for st in target_states
        )
        self.uses_svd_list1 = any(
            (st.svd_factors is not None and bool(st.svd_factors.ranks))
            or (st.orbit_tables is not None and st.orbit_tables.uses_svd)
            for st in target_states
        )
        st0 = target_states[0]
        if st0.orbit_tables is not None and st0.orbit_tables.uses_svd:
            self.orbit_svd_ranks: dict[int, int] = dict(st0.orbit_tables.svd_orbit_ranks)
            self.svd_case_ranks = {
                cid: int(st0.orbit_tables.svd_orbit_ranks[int(st0.orbit_tables.case_orbit_id[cid])])
                for cid in range(st0.n_comp_cases)
                if int(st0.orbit_tables.case_orbit_id[cid]) in st0.orbit_tables.svd_orbit_ranks
            }
        elif st0.svd_factors is not None:
            self.orbit_svd_ranks = {}
            self.svd_case_ranks = dict(st0.svd_factors.ranks)
        else:
            self.orbit_svd_ranks = {}
            self.svd_case_ranks = {}

        self._target_states = target_states
        self._parsed_tgts = parsed_tgts
        self._active_src_levels = active_src_levels
        self._active_tgt_levels = active_tgt_levels
        self._box_to_active = box_to_active
        self._box_to_tgt_pos = box_to_tgt_pos
        self._tbox_active_dev = cla.to_device(queue, tbox_active_idx)
        max_range = max(compact_plan0.n_tboxes, compact_plan0.n_active_boxes, 1)
        self._box_range_dev = cla.to_device(queue, np.arange(max_range, dtype=np.int32))
        self._box_range_slices: dict[int, cla.Array] = {
            compact_plan0.n_tboxes: self._box_range_dev[: compact_plan0.n_tboxes],
            compact_plan0.n_active_boxes: self._box_range_dev[: compact_plan0.n_active_boxes],
        }
        self._tgt_pos_by_lev_dev = tgt_pos_by_lev_dev
        self._tgt_act_by_lev_dev = tgt_act_by_lev_dev
        self._tgt_gidx_by_lev_dev = tgt_gidx_by_lev_dev
        self._tgt_gidx_c_host = _compact_index_array(tgt_gidx_c)
        self._box_gidx_c_dev = cla.to_device(queue, box_gidx_c)
        self._tgt_gidx_c_dev = (
            self._box_gidx_c_dev if np.array_equal(tgt_gidx_c, box_gidx_c) else cla.to_device(queue, tgt_gidx_c)
        )

        c1d_h = np.ascontiguousarray(C_gl_to_cheb_1d, dtype=self.dtype)
        c1d_w_h = np.ascontiguousarray(C_gl_to_cheb_1d / w_1d[None, :], dtype=self.dtype)
        self._c1d_dev = (attach_transposed_2d_cache(queue, cla.to_device(queue, c1d_h), host_mat=c1d_h),) * dim
        self._c1d_weighted_dev = (attach_transposed_2d_cache(queue, cla.to_device(queue, c1d_w_h), host_mat=c1d_w_h),) * dim
        self._mode_flat_idx_dev = cla.to_device(queue, mode_flat_idx)
        self._p_act_parity = (
            _pack_parity_matrix(queue, np.ascontiguousarray(P_act, dtype=self.dtype))
            if use_strip and n_src < n_src_raw
            else None
        )
        self._V_H_oct_unit_dev = V_H_oct_unit_dev
        self._V_H_oct_by_lev_dev = V_H_oct_by_lev_dev

        act_inv_vol = np.zeros(compact_plan0.n_active_boxes, dtype=np.float64)
        if active_bids.size > 0:
            b_l_arr = float(root_extent) * (0.5 ** box_levels_host[active_bids].astype(np.float64))
            act_inv_vol[box_to_active[active_bids]] = 1.0 / (b_l_arr**dim)
        self._act_inv_vol_f64_dev = cla.to_device(queue, np.ascontiguousarray(act_inv_vol, dtype=np.float64))
        self._act_inv_vol_dev = (
            self._act_inv_vol_f64_dev
            if self.dtype == np.float64
            else cla.to_device(queue, np.ascontiguousarray(act_inv_vol, dtype=self.dtype))
        )
        self._inv_w_unit_f64_dev = cla.to_device(queue, np.ascontiguousarray(1.0 / w_c_unit, dtype=np.float64))
        self._nsources = int(nsources)
        self._act_inv_vol_host = act_inv_vol
        self._w_c_unit_host = w_c_unit
        self._box_gidx_c_host = box_gidx_c
        self._inv_w_tree_host_cache: np.ndarray | None = None

        return {
            "pts_c_unit": pts_c_unit,
            "w_c_unit": w_c_unit,
            "V_src": V_src,
            "h_ids": h_ids,
            "target_basis_is_sumpy_taylor": not use_recurrence_3d,
            "tgt_par": tgt_par_eff,
            "m_h_to_q_unit": m_h_to_q_unit,
            "m_h_to_q_by_lev": m_h_to_q_by_lev,
            "V_H_base_unit": V_H_base_unit,
            "P_H_base_unit": P_H_base_unit,
            "V_H_base_by_lev": V_H_base_by_lev,
            "P_H_base_by_lev": P_H_base_by_lev,
        }

    @property
    def _inv_w_tree_host(self) -> np.ndarray:
        """Lazily materialized host inverse canonical GL weights (for FMMLib host checks)."""
        if self._inv_w_tree_host_cache is None:
            inv_w_tree = np.zeros(self._nsources, dtype=self.dtype)
            if self._act_inv_vol_host.size > 0:
                inv_w_tree[self._box_gidx_c_host] = (
                    self._act_inv_vol_host[:, None] * (1.0 / self._w_c_unit_host)[None, :]
                ).astype(self.dtype, copy=False)
            self._inv_w_tree_host_cache = inv_w_tree
        return self._inv_w_tree_host_cache

    def _get_box_range(self, n: int) -> cla.Array:
        """Return cached ``arange(n, dtype=int32)`` slice on device."""
        n_int = int(n)
        sl = self._box_range_slices.get(n_int)
        if sl is None:
            if n_int > int(self._box_range_dev.size):
                self._box_range_dev = cla.to_device(
                    self.wrangler.queue, np.arange(n_int, dtype=np.int32)
                )
                self._box_range_slices.clear()
            sl = self._box_range_dev[:n_int]
            self._box_range_slices[n_int] = sl
        return sl

    def _build_l2p_level_box_cache(
        self,
        lev_tboxes: np.ndarray,
        tgt_lev_start_ibox: int,
        *,
        loc_ids_on_device: bool,
    ) -> tuple[cla.Array, Any, cla.Array | None]:
        """Build cached ``(tgt_pos_dev, loc_ids, tgt_gidx_lv_dev)`` for one L2P level."""
        queue = self.wrangler.queue
        tboxes = lev_tboxes.astype(np.int32)
        tgt_pos = self._box_to_tgt_pos[tboxes].astype(np.int32)
        valid = tgt_pos >= 0
        tboxes, tgt_pos = tboxes[valid], tgt_pos[valid]
        loc_ids = np.ascontiguousarray(tboxes - int(tgt_lev_start_ibox), dtype=np.int32)
        tgt_gidx_lv_dev = (
            None
            if self.is_homogeneous
            else cla.to_device(queue, _compact_index_array(self._tgt_gidx_c_host[tgt_pos]))
        )
        return (
            cla.to_device(queue, np.ascontiguousarray(tgt_pos)),
            cla.to_device(queue, loc_ids) if loc_ids_on_device else loc_ids,
            tgt_gidx_lv_dev,
        )

    def _get_box_range_host(self, n: int) -> np.ndarray:
        """Return cached host ``arange(n, dtype=int32)`` slice for Native-C."""
        n_int = int(n)
        sl = self._nc_box_range_slices.get(n_int)
        if sl is None:
            if self._nc_box_range_host is None or n_int > int(
                self._nc_box_range_host.size
            ):
                self._nc_box_range_host = np.arange(max(n_int, 1), dtype=np.int32)
                self._nc_box_range_slices.clear()
            sl = self._nc_box_range_host[:n_int]
            self._nc_box_range_slices[n_int] = sl
        return sl

    @property
    def _nc_calls(self) -> SolverCalls:
        """Arrays and calls that stay from one solve of the wrangler to the next."""
        calls = getattr(self.wrangler, "_solver_calls", None)
        if calls is None:
            calls = self._nc_own_calls
        return calls

    def _ensure_native_c_host_state(self) -> None:
        """Lazily mirror static device tables to host once for ``backend='loopty-c'``."""
        if self._nc_host_ready:
            return
        q = self.wrangler.queue
        self._nc_scratch = self._nc_calls.new_pool()
        self._nc_c1d_host = tuple(
            np.ascontiguousarray(to_host(q, m), dtype=self.dtype)
            for m in self._c1d_dev
        )
        self._nc_c1d_weighted_host = tuple(
            np.ascontiguousarray(to_host(q, m), dtype=self.dtype)
            for m in self._c1d_weighted_dev
        )
        self._nc_mode_flat_idx_host = np.ascontiguousarray(
            to_host(q, self._mode_flat_idx_dev), dtype=np.int32
        )
        self._nc_act_inv_vol_dt_host = np.ascontiguousarray(
            self._act_inv_vol_host, dtype=self.dtype
        )
        self._nc_inv_w_unit_f64_host = np.ascontiguousarray(
            1.0 / self._w_c_unit_host, dtype=np.float64
        )
        self._nc_oct_idx_host = np.ascontiguousarray(
            self._oct_meta.node_oct_idx_host, dtype=np.int32
        )
        self._nc_par_signs_host = np.ascontiguousarray(
            self._oct_meta.node_par_signs_host, dtype=self.dtype
        )
        self._nc_tbox_active_host = np.ascontiguousarray(
            to_host(q, self._tbox_active_dev), dtype=np.int32
        )
        self._nc_tgt_pos_by_lev_host = {
            lv: np.ascontiguousarray(to_host(q, arr), dtype=np.int32)
            for lv, arr in self._tgt_pos_by_lev_dev.items()
        }
        self._nc_tgt_act_by_lev_host = {
            lv: np.ascontiguousarray(to_host(q, arr), dtype=np.int32)
            for lv, arr in self._tgt_act_by_lev_dev.items()
        }
        self._nc_tgt_gidx_by_lev_host = {
            lv: _compact_index_array(to_host(q, arr))
            for lv, arr in self._tgt_gidx_by_lev_dev.items()
        }
        self._nc_target_host: dict[int, dict[str, Any]] = {}
        for idx_st, st in enumerate(self._target_states):
            info: dict[str, Any] = {
                "tbox_up_scale": (
                    np.ascontiguousarray(
                        to_host(q, st.tbox_up_scale_dev), dtype=self.dtype
                    )
                    if st.tbox_up_scale_dev is not None
                    else None
                ),
                "disp_w_src": (
                    np.ascontiguousarray(
                        to_host(q, st.disp_w_src_dev), dtype=self.dtype
                    )
                    if st.disp_w_src_dev is not None
                    else None
                ),
                "disp_source_factor": (
                    np.ascontiguousarray(
                        to_host(q, st.disp_source_factor_dev), dtype=self.dtype
                    )
                    if st.disp_source_factor_dev is not None
                    else None
                ),
                "csr_starts": (
                    _compact_index_array(to_host(q, st.plan.csr_starts_dev))
                    if st.plan.csr_starts_dev is not None
                    else None
                ),
                "pair_sbox": (
                    np.ascontiguousarray(
                        to_host(q, st.plan.pair_sbox_dev), dtype=np.int32
                    )
                    if st.plan.pair_sbox_dev is not None
                    else None
                ),
                "pair_cid": (
                    np.ascontiguousarray(to_host(q, st.pair_cid_dev), dtype=np.int32)
                    if st.pair_cid_dev is not None
                    else None
                ),
                "pair_scale": (
                    np.ascontiguousarray(
                        to_host(q, st.pair_scale_dev), dtype=self.dtype
                    )
                    if st.pair_scale_dev is not None
                    else None
                ),
                "T_cases_T": (
                    np.ascontiguousarray(st.T_cases_T_host, dtype=self.dtype)
                    if isinstance(st.T_cases_T_host, np.ndarray)
                    else (
                        {
                            int(c): np.ascontiguousarray(a, dtype=self.dtype)
                            for c, a in st.T_cases_T_host.items()
                        }
                        if isinstance(st.T_cases_T_host, dict)
                        else (
                            np.ascontiguousarray(
                                to_host(q, st.T_cases_T_dev), dtype=self.dtype
                            )
                            if isinstance(st.T_cases_T_dev, cla.Array)
                            else (
                                {
                                    int(c): np.ascontiguousarray(
                                        to_host(q, a), dtype=self.dtype
                                    )
                                    for c, a in st.T_cases_T_dev.items()
                                }
                                if isinstance(st.T_cases_T_dev, dict)
                                else None
                            )
                        )
                    )
                ),
                "fp16_bits": (
                    {
                        int(c): np.ascontiguousarray(to_host(q, b), dtype=np.uint16)
                        for c, b in st.T_cases_fp16_bits.items()
                    }
                    if st.T_cases_fp16_bits is not None
                    else None
                ),
                "fp16_scales": (
                    {
                        int(c): np.ascontiguousarray(to_host(q, s), dtype=np.float32)
                        for c, s in st.T_cases_fp16_scales.items()
                    }
                    if st.T_cases_fp16_scales is not None
                    else None
                ),
                "svd_factors_host": (
                    {
                        int(c): (
                            np.ascontiguousarray(u, dtype=self.dtype),
                            np.ascontiguousarray(v, dtype=self.dtype),
                        )
                        for c, (u, v) in st.svd_factors.factors_host.items()
                    }
                    if st.svd_factors is not None
                    and st.svd_factors.factors_host is not None
                    else (
                        {
                            int(c): (
                                np.ascontiguousarray(to_host(q, u), dtype=self.dtype),
                                np.ascontiguousarray(to_host(q, v), dtype=self.dtype),
                            )
                            for c, (u, v) in st.svd_factors.factors_dev.items()
                        }
                        if st.svd_factors is not None
                        and st.svd_factors.factors_dev is not None
                        else None
                    )
                ),
            }
            self._nc_target_host[idx_st] = info
        self._nc_host_ready = True

    def _encode_src_modes_native_c(
        self, values_tree_host: np.ndarray, *, is_weighted: bool
    ) -> tuple[np.ndarray, np.ndarray]:
        """Host Native-C separable Chebyshev source encode with zero OpenCL launches."""
        from volumential._runtime.native_c_backend import (
            gather_leaf_particles_native_c,
            per_box_rescale_native_c,
            per_box_unscale_native_c,
            tensor_contract_nd_native_c,
        )
        from volumential.fmm._exp_m2l_native_c import flush_fp32_subnormals_native_c
        from volumential.fmm.pde_conforming._native_c import (
            run_extract_modes_native_c,
            run_parity_matvec_native_c,
        )

        self._ensure_native_c_host_state()
        n_act = self.plan.n_active_boxes
        empty, hold = self._nc_calls.empty, self._nc_calls.hold
        vals_arr = np.ascontiguousarray(values_tree_host)
        gidx = self._box_gidx_c_host
        f_flat = gather_leaf_particles_native_c(
            vals_arr.reshape(1, int(vals_arr.size)),
            gidx,
            out=empty("leaf f", (len(gidx), 1, gidx.shape[1]), vals_arr.dtype),
        )

        def rounded(name: str, x: np.ndarray) -> np.ndarray:
            """Return *x* after a round trip through binary16."""
            x_f32 = hold(f"leaf {name} f32", x, np.float32)
            # Flush float32 subnormals before per-box FP16 rescaling so a
            # dynamically negligible tail box never produces a subnormal scale
            # whose reciprocal 1/scale overflows to +inf / NaN.
            x_f32 = flush_fp32_subnormals_native_c(
                x_f32,
                out=empty(f"leaf {name} f32 ftz", x_f32.shape, np.float32),
                thresh_buf=empty(f"leaf {name} f32 ftz thresh", (1,), np.float32),
            )
            bits, scales = per_box_rescale_native_c(x_f32, temporary=True)
            return per_box_unscale_native_c(
                bits, scales, out=empty(f"leaf {name} f16", x.shape, np.float32)
            )

        if self._use_fp16_storage and n_act > 0:
            self._last_precision_fallback_reason = None
            if np.dtype(f_flat.dtype) == np.dtype(np.float32):
                f_flat = rounded("re", f_flat.reshape(n_act, self.n_q))
            else:
                dr = self._precision_policy.check_dynamic_range(
                    f_flat.reshape(n_act, self.n_q), per_box=True
                )
                self._last_safety_margin = dr.safety_margin
                if not dr.fp16_safe and self._precision_policy.allow_fallback:
                    self._last_precision_fallback_reason = (
                        dr.reason or "fp16_dynamic_range_exceeded"
                    )
                    if not dr.fp32_safe:
                        raise OverflowError(
                            f"PDE-conforming FP16/FP32 leaf input failed dynamic-range "
                            f"check ({dr.reason}; max_abs={dr.max_abs:.3e}); "
                            "re-run with precision='fp64' or rescale input density"
                        )
                    f_flat = hold("leaf re f32", f_flat, np.float32)
                else:
                    f_flat = rounded("re", f_flat.reshape(n_act, self.n_q))
        elif self._use_fp16_complex_leaf and n_act > 0:
            fh = f_flat.reshape(n_act, self.n_q)
            rec_r = rounded("re", np.real(fh))
            rec_i = rounded("im", np.imag(fh))
            f_flat = hold("leaf f cast", rec_r + 1j * rec_i, np.complex64)
        elif np.dtype(f_flat.dtype) != self.dtype:
            f_flat = hold("leaf f cast", f_flat, self.dtype)

        if self.dtype == np.dtype(np.float32) and n_act > 0:
            f_flat = flush_fp32_subnormals_native_c(
                f_flat,
                out=empty("leaf f ftz", f_flat.shape, np.float32),
                thresh_buf=empty("leaf f ftz thresh", (1,), np.float32),
            )

        f_nd = f_flat.reshape(n_act, *((self.q,) * self.dim))
        cheb_nd = tensor_contract_nd_native_c(
            f_nd,
            self._nc_c1d_weighted_host if is_weighted else self._nc_c1d_host,
            empty=lambda axis, *spec: empty(f"leaf {axis}", *spec),
        )
        # The modes of the weights may still be in use for those of the values.
        kind = "weighted" if is_weighted else "plain"
        src_raw = empty(f"leaf raw {kind}", (n_act, self.n_src_raw), self.dtype)
        run_extract_modes_native_c(
            cheb_nd.reshape(n_act, self.n_q),
            self._nc_mode_flat_idx_host,
            src_raw,
            box_scale=(self._nc_act_inv_vol_dt_host if is_weighted else None),
        )
        if self._p_act_parity is None:
            return src_raw, src_raw
        src_act = empty(f"leaf modes {kind}", (n_act, self.n_src), self.dtype)
        run_parity_matvec_native_c(
            src_raw,
            self._p_act_parity,
            src_act,
            src_idx=self._get_box_range_host(n_act),
            dst_idx=self._get_box_range_host(n_act),
            accumulate=False,
            queue=self.wrangler.queue,
        )
        return src_raw, src_act

    def _decode_u_H_to_pot_native_c(
        self,
        u_H_host: np.ndarray,
        pot_host: np.ndarray,
        *,
        accumulate: bool,
        extra_tail_by_lev: dict[
            int,
            tuple[np.ndarray, _ParitySparseMatrixDev, np.ndarray, np.ndarray | None],
        ]
        | None,
    ) -> None:
        """Decode ``u_H_host`` (plus optional tail) into ``pot_host`` in Native-C."""
        from volumential.fmm.pde_conforming._native_c import (
            run_octant_butterfly_scatter_native_c,
            run_parity_matvec_native_c,
        )

        self._ensure_native_c_host_state()
        om = self._oct_meta
        plan = self.plan
        q = self.wrangler.queue
        if self.is_homogeneous:
            assert self._V_H_oct_unit_dev is not None
            y_oct_h = self._nc_scratch.get(
                "y_oct_h", (plan.n_tboxes, om.n_par * om.n_oct), self.dtype
            )
            br = self._get_box_range_host(plan.n_tboxes)
            run_parity_matvec_native_c(
                u_H_host,
                self._V_H_oct_unit_dev,
                y_oct_h,
                src_idx=br,
                dst_idx=br,
                accumulate=False,
                queue=q,
            )
            if extra_tail_by_lev:
                for tail_in, tail_pmat, tgt_pos_h, _ in extra_tail_by_lev.values():
                    n_lv = int(tgt_pos_h.size)
                    run_parity_matvec_native_c(
                        tail_in,
                        tail_pmat,
                        y_oct_h,
                        src_idx=self._get_box_range_host(n_lv),
                        dst_idx=tgt_pos_h,
                        accumulate=True,
                        queue=q,
                    )
            run_octant_butterfly_scatter_native_c(
                y_oct_h,
                self._nc_oct_idx_host,
                self._nc_par_signs_host,
                self._tgt_gidx_c_host,
                pot_host,
                accumulate=accumulate,
            )
            return

        for lv in self._active_tgt_levels:
            if extra_tail_by_lev and lv in extra_tail_by_lev:
                tail_in, tail_pmat, tgt_pos_lv, tgt_gidx_lv = extra_tail_by_lev[lv]
            else:
                tail_in, tail_pmat = None, None
                tgt_pos_lv = self._nc_tgt_pos_by_lev_host[lv]
                tgt_gidx_lv = self._nc_tgt_gidx_by_lev_host[lv]
            assert tgt_gidx_lv is not None
            n_lv = int(tgt_pos_lv.size)
            y_oct_lv = self._nc_scratch.get(
                f"y_oct_lv_{lv}", (n_lv, om.n_par * om.n_oct), self.dtype
            )
            br_lv = self._get_box_range_host(n_lv)
            run_parity_matvec_native_c(
                u_H_host,
                self._V_H_oct_by_lev_dev[lv],
                y_oct_lv,
                src_idx=tgt_pos_lv,
                dst_idx=br_lv,
                accumulate=False,
                queue=q,
            )
            if tail_in is not None and tail_pmat is not None:
                run_parity_matvec_native_c(
                    tail_in,
                    tail_pmat,
                    y_oct_lv,
                    src_idx=br_lv,
                    dst_idx=br_lv,
                    accumulate=True,
                    queue=q,
                )
            run_octant_butterfly_scatter_native_c(
                y_oct_lv,
                self._nc_oct_idx_host,
                self._nc_par_signs_host,
                tgt_gidx_lv,
                pot_host,
                accumulate=accumulate,
            )

    def _eval_direct_target_native_c(
        self,
        st_idx: int,
        src_raw_host: np.ndarray,
        src_act_host: np.ndarray,
        pot_host: np.ndarray,
        *,
        defer_decode: bool,
    ) -> np.ndarray | None:
        """Evaluate online ``u_p`` + List 1 on host NumPy arrays in Native-C."""
        from volumential.fmm.pde_conforming._native_c import (
            run_box_disp_mass_native_c,
            run_compressed_list1_csr_native_c,
            run_octant_butterfly_scatter_native_c,
            run_orbit_resident_list1_native_c,
            run_parity_matvec_native_c,
            run_stream_plan_list1_native_c,
        )
        from volumential.fmm.pde_conforming._orbit_fold import (
            run_folded_orbit_list1_native_c,
        )

        self._ensure_native_c_host_state()
        st = self._target_states[st_idx]
        st_h = self._nc_target_host[st_idx]
        om = self._oct_meta
        plan = st.plan
        q = self.wrangler.queue

        if self.is_homogeneous:
            assert st.S_up_oct_unit is not None
            y_oct_up = self._nc_scratch.get(
                "y_oct_up", (plan.n_tboxes, om.n_par * om.n_oct), self.dtype
            )
            run_parity_matvec_native_c(
                src_raw_host,
                st.S_up_oct_unit,
                y_oct_up,
                src_idx=self._nc_tbox_active_host,
                dst_idx=self._get_box_range_host(plan.n_tboxes),
                box_scale=st_h["tbox_up_scale"],
                accumulate=False,
                queue=q,
            )
            run_octant_butterfly_scatter_native_c(
                y_oct_up,
                self._nc_oct_idx_host,
                self._nc_par_signs_host,
                self._tgt_gidx_c_host,
                pot_host,
                accumulate=False,
            )
        else:
            for lv in self._active_tgt_levels:
                tgt_act_lv = self._nc_tgt_act_by_lev_host[lv]
                tgt_gidx_lv = self._nc_tgt_gidx_by_lev_host[lv]
                n_lv = int(tgt_act_lv.size)
                y_oct_up = self._nc_scratch.get(
                    f"y_oct_up_{lv}", (n_lv, om.n_par * om.n_oct), self.dtype
                )
                run_parity_matvec_native_c(
                    src_raw_host,
                    st.S_up_oct_by_lev[lv],
                    y_oct_up,
                    src_idx=tgt_act_lv,
                    dst_idx=self._get_box_range_host(n_lv),
                    accumulate=False,
                    queue=q,
                )
                run_octant_butterfly_scatter_native_c(
                    y_oct_up,
                    self._nc_oct_idx_host,
                    self._nc_par_signs_host,
                    tgt_gidx_lv,
                    pot_host,
                    accumulate=False,
                )

        box_disp_mass: np.ndarray | None = None
        if st_h["disp_w_src"] is not None:
            assert st_h["disp_source_factor"] is not None
            box_disp_buf = self._nc_scratch.get(
                "box_disp_mass", (plan.n_active_boxes,), self.dtype
            )
            run_box_disp_mass_native_c(
                src_act_host,
                st_h["disp_w_src"],
                st_h["disp_source_factor"],
                box_disp_buf,
            )
            box_disp_mass = box_disp_buf

        if st.orbit_tables is not None and st.orbit_plan is not None:
            u_H_full = self._nc_scratch.get(
                f"u_H_full_{st_idx}",
                (plan.n_tboxes + st.orbit_plan.pad_rows, self.n_tgt_H),
                self.dtype,
            )
            run_list1 = (
                run_folded_orbit_list1_native_c
                if self.uses_folded_list1
                else run_orbit_resident_list1_native_c
            )
            run_list1(
                src_act_host,
                st.orbit_tables,
                st.orbit_plan,
                u_H_full,
                queue=q,
                box_disp_mass=box_disp_mass,
                csr_starts=st_h["csr_starts"],
                pair_sbox=st_h["pair_sbox"],
                n_pairs=plan.n_pairs,
            )
            u_H = u_H_full[: plan.n_tboxes]
        elif st.stream_plan is not None:
            u_H_full = self._nc_scratch.get(
                f"u_H_stream_{st_idx}",
                (plan.n_tboxes + st.stream_plan.pad_rows, self.n_tgt_H),
                self.dtype,
            )
            run_stream_plan_list1_native_c(
                src_act_host,
                st.stream_plan,
                u_H_full,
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
            u_H = u_H_full[: plan.n_tboxes]
        elif (
            isinstance(st_h["T_cases_T"], np.ndarray)
            and st_h["csr_starts"] is not None
            and st_h["pair_sbox"] is not None
            and st_h["pair_cid"] is not None
            and st_h["pair_scale"] is not None
        ):
            u_H = self._nc_scratch.get(
                f"u_H_csr_{st_idx}", (plan.n_tboxes, self.n_tgt_H), self.dtype
            )
            run_compressed_list1_csr_native_c(
                src_act_host,
                st_h["T_cases_T"],
                st_h["csr_starts"],
                st_h["pair_sbox"],
                st_h["pair_cid"],
                st_h["pair_scale"],
                u_H,
                n_pairs=plan.n_pairs,
                box_disp_mass=box_disp_mass,
            )
        else:
            # Defensive fallback for custom plan types
            src_raw_d = cla.to_device(q, np.ascontiguousarray(src_raw_host))
            src_act_d = cla.to_device(q, np.ascontiguousarray(src_act_host))
            pot_d = cla.to_device(q, np.ascontiguousarray(pot_host))
            u_h_d, evt = self._eval_direct_target(
                st,
                src_raw_d,
                src_act_d,
                pot_d,
                defer_decode=defer_decode,
                evt=cl.enqueue_marker(q),
            )
            evt.wait()
            pot_host[:] = pot_d.get(queue=q)
            return u_h_d.get(queue=q) if u_h_d is not None else None

        if defer_decode:
            return u_H
        self._decode_u_H_to_pot_native_c(
            u_H, pot_host, accumulate=True, extra_tail_by_lev=None
        )
        return None


    def _encode_src_modes(
        self, values_tree_dev: cla.Array, *, is_weighted: bool
    ) -> tuple[cla.Array, cla.Array, cl.Event]:
        """Separable :math:`O(q^{d+1})` 1D Chebyshev transform returning ``(src_raw, src_act, evt)``."""
        queue = self.wrangler.queue
        tf = self.config.transform
        alloc = self._mem_pool
        n_act = self.plan.n_active_boxes

        f_flat, evt = gather_leaf_particles(
            queue,
            values_tree_dev.reshape(1, int(values_tree_dev.size)),
            self._box_gidx_c_dev,
            weights_dev=None,
            transform=tf,
            allocator=alloc,
        )
        if self._use_fp16_storage and n_act > 0:
            self._last_precision_fallback_reason = None
            if np.dtype(f_flat.dtype) == np.dtype(np.float32):
                bits_f, sc_f, evt = per_box_rescale_device(
                    queue, f_flat.reshape(n_act, self.n_q), transform=tf, wait_for=[evt], allocator=alloc
                )
                del f_flat
                f_flat, evt = per_box_unscale_device(
                    queue, bits_f, sc_f, transform=tf, wait_for=[evt], allocator=alloc
                )
                del bits_f, sc_f
            else:
                evt.wait()
                f_host = f_flat.get(queue=queue)
                dr = self._precision_policy.check_dynamic_range(
                    f_host.reshape(n_act, self.n_q), per_box=True
                )
                self._last_safety_margin = dr.safety_margin
                if not dr.fp16_safe and self._precision_policy.allow_fallback:
                    self._last_precision_fallback_reason = (
                        dr.reason or "fp16_dynamic_range_exceeded"
                    )
                    if not dr.fp32_safe:
                        raise OverflowError(
                            f"PDE-conforming FP16/FP32 leaf input failed dynamic-range "
                            f"check ({dr.reason}; max_abs={dr.max_abs:.3e}); "
                            "re-run with precision='fp64' or rescale input density"
                        )
                    f_flat = cla.to_device(
                        queue, np.ascontiguousarray(f_host.astype(np.float32))
                    )
                    evt = cl.enqueue_marker(queue)
                else:
                    f32_tiny = float(np.finfo(np.float32).tiny)
                    f_f32_h = np.where(
                        np.abs(f_host) >= f32_tiny, f_host, 0.0
                    ).astype(np.float32)
                    f_f32 = cla.to_device(
                        queue, np.ascontiguousarray(f_f32_h)
                    )
                    bits_f, sc_f, evt = per_box_rescale_device(
                        queue, f_f32.reshape(n_act, self.n_q), transform=tf, allocator=alloc
                    )
                    del f_flat, f_f32
                    f_flat, evt = per_box_unscale_device(
                        queue, bits_f, sc_f, transform=tf, wait_for=[evt], allocator=alloc
                    )
                    del bits_f, sc_f
        elif self._use_fp16_complex_leaf and n_act > 0:
            evt.wait()
            f_h = f_flat.get(queue=queue).reshape(n_act, self.n_q)
            del f_flat
            recs: list[np.ndarray] = []
            for part in (f_h.real, f_h.imag):
                bits_p, sc_p, ev_p = per_box_rescale_device(
                    queue, np.ascontiguousarray(part, dtype=np.float32), transform=tf, allocator=alloc
                )
                rec_p, ev_p = per_box_unscale_device(
                    queue, bits_p, sc_p, transform=tf, wait_for=[ev_p], allocator=alloc
                )
                ev_p.wait()
                recs.append(rec_p.get(queue=queue))
                del bits_p, sc_p, rec_p
            f_flat = cla.to_device(
                queue, np.ascontiguousarray((recs[0] + 1j * recs[1]).astype(np.complex64, copy=False))
            )
            evt = cl.enqueue_marker(queue)
        elif np.dtype(f_flat.dtype) != self.dtype:
            evt.wait()
            f_flat = f_flat.with_queue(queue).astype(self.dtype, queue=queue)
            evt = cl.enqueue_marker(queue, wait_for=getattr(f_flat, "events", None) or None)

        f_nd = f_flat.reshape(n_act, *((self.q,) * self.dim))
        cheb_nd, evt = tensor_contract_nd(
            queue, f_nd, self._c1d_weighted_dev if is_weighted else self._c1d_dev,
            transform=tf, wait_for=[evt], allocator=alloc,
        )
        del f_flat, f_nd

        src_raw = cla.empty(queue, (n_act, self.n_src_raw), dtype=self.dtype, allocator=alloc)
        evt = run_extract_modes(
            queue, cheb_nd.reshape(n_act, self.n_q), self._mode_flat_idx_dev, src_raw,
            box_scale_dev=(self._act_inv_vol_dev if is_weighted else None),
            transform=tf, wait_for=[evt],
        )
        del cheb_nd
        if self._p_act_parity is None:
            return src_raw, src_raw, evt

        src_act = cla.empty(queue, (n_act, self.n_src), dtype=self.dtype, allocator=alloc)
        evt = self._run_parity_matvec(
            src_raw, self._p_act_parity, src_act, n_boxes=n_act, accumulate=False, wait_for=[evt]
        )
        return src_raw, src_act, evt

    def _run_parity_matvec(
        self,
        x_dev: cla.Array,
        pmat: _ParitySparseMatrixDev,
        out_dev: cla.Array,
        *,
        n_boxes: int,
        src_idx_dev: cla.Array | None = None,
        dst_idx_dev: cla.Array | None = None,
        box_scale_dev: cla.Array | None = None,
        out_scale_dev: cla.Array | None = None,
        accumulate: bool = False,
        wait_for: list[cl.Event] | None = None,
    ) -> cl.Event:
        """Execute a parity-blocked CSR matvec via Loopty ``pde_parity_matvec*``."""
        return run_parity_matvec(
            self.wrangler.queue,
            x_dev,
            pmat,
            out_dev,
            src_idx_dev=self._get_box_range(n_boxes) if src_idx_dev is None else src_idx_dev,
            dst_idx_dev=self._get_box_range(n_boxes) if dst_idx_dev is None else dst_idx_dev,
            box_scale_dev=box_scale_dev,
            out_scale_dev=out_scale_dev,
            accumulate=accumulate,
            transform=self.config.transform,
            wait_for=wait_for,
        )

    def _run_octant_butterfly_scatter(
        self,
        y_oct_dev: cla.Array,
        pot_dev: cla.Array,
        *,
        accumulate: bool,
        tgt_gidx_dev: cla.Array | None = None,
        oct_meta: _OctantButterflyMeta | None = None,
        wait_for: list[cl.Event] | None = None,
    ) -> cl.Event:
        """Reconstruct ``q^d`` GL nodes from positive-octant parity sectors and scatter."""
        return run_octant_butterfly_scatter(
            self.wrangler.queue,
            y_oct_dev,
            self._oct_meta if oct_meta is None else oct_meta,
            self._tgt_gidx_c_dev if tgt_gidx_dev is None else tgt_gidx_dev,
            pot_dev,
            accumulate=accumulate,
            transform=self.config.transform,
            wait_for=wait_for,
        )

    def _decode_u_H_to_pot(
        self,
        u_H: cla.Array,
        pot_dev: cla.Array,
        *,
        accumulate: bool,
        extra_tail_by_lev: dict[
            int, tuple[cla.Array, _ParitySparseMatrixDev, cla.Array, cla.Array | None]
        ] | None,
        wait_for: list[cl.Event],
    ) -> cl.Event:
        """Decode ``u_H (n_tboxes, n_tgt_H)`` (plus optional per-level tail) into ``pot_dev``."""
        queue, alloc, om, plan = self.wrangler.queue, self._mem_pool, self._oct_meta, self.plan
        evt = (
            wait_for[0]
            if len(wait_for) == 1
            else cl.enqueue_marker(queue, wait_for=wait_for)
        )

        if self.is_homogeneous:
            assert self._V_H_oct_unit_dev is not None
            y_oct_h = cla.empty(queue, (plan.n_tboxes, om.n_par * om.n_oct), dtype=self.dtype, allocator=alloc)
            evt = self._run_parity_matvec(
                u_H, self._V_H_oct_unit_dev, y_oct_h, n_boxes=plan.n_tboxes, accumulate=False, wait_for=[evt]
            )
            if extra_tail_by_lev:
                for tail_in, tail_pmat, tgt_pos_dev, _ in extra_tail_by_lev.values():
                    n_lv = int(tgt_pos_dev.size)
                    evt = self._run_parity_matvec(
                        tail_in, tail_pmat, y_oct_h, n_boxes=n_lv,
                        src_idx_dev=self._get_box_range(n_lv), dst_idx_dev=tgt_pos_dev,
                        accumulate=True, wait_for=[evt],
                    )
            evt = self._run_octant_butterfly_scatter(y_oct_h, pot_dev, accumulate=accumulate, wait_for=[evt])
            del y_oct_h
            return evt

        for lv in self._active_tgt_levels:
            if extra_tail_by_lev and lv in extra_tail_by_lev:
                tail_in, tail_pmat, tgt_pos_lv, tgt_gidx_lv = extra_tail_by_lev[lv]
            else:
                tail_in, tail_pmat = None, None
                tgt_pos_lv, tgt_gidx_lv = self._tgt_pos_by_lev_dev[lv], self._tgt_gidx_by_lev_dev[lv]
            n_lv = int(tgt_pos_lv.size)
            y_oct_lv = cla.empty(queue, (n_lv, om.n_par * om.n_oct), dtype=self.dtype, allocator=alloc)
            evt = self._run_parity_matvec(
                u_H, self._V_H_oct_by_lev_dev[lv], y_oct_lv, n_boxes=n_lv,
                src_idx_dev=tgt_pos_lv, dst_idx_dev=self._get_box_range(n_lv),
                accumulate=False, wait_for=[evt],
            )
            if tail_in is not None and tail_pmat is not None:
                evt = self._run_parity_matvec(
                    tail_in, tail_pmat, y_oct_lv, n_boxes=n_lv, accumulate=True, wait_for=[evt]
                )
            evt = self._run_octant_butterfly_scatter(
                y_oct_lv, pot_dev, accumulate=accumulate, tgt_gidx_dev=tgt_gidx_lv, wait_for=[evt]
            )
            del y_oct_lv
        return evt

    def _decode_extra_tail(
        self,
        extra_tail_by_lev: dict[int, tuple[cla.Array, _ParitySparseMatrixDev, cla.Array, cla.Array | None]],
        pot_dev: cla.Array,
        oct_meta: _OctantButterflyMeta,
        *,
        dtype: np.dtype,
        wait_for: list[cl.Event],
    ) -> cl.Event:
        """Decode standalone per-level octant tail contributions into *pot_dev*."""
        queue, alloc, plan = self.wrangler.queue, self._mem_pool, self.plan
        evt = (
            wait_for[0]
            if len(wait_for) == 1
            else cl.enqueue_marker(queue, wait_for=wait_for)
        )
        if self.is_homogeneous:
            y_oct_t = cla.zeros(queue, (plan.n_tboxes, oct_meta.n_par * oct_meta.n_oct), dtype=dtype, allocator=alloc)
            for tail_in, tail_pmat, tgt_pos_lv, _ in extra_tail_by_lev.values():
                n_lv = int(tgt_pos_lv.size)
                evt = self._run_parity_matvec(
                    tail_in, tail_pmat, y_oct_t, n_boxes=n_lv,
                    src_idx_dev=self._get_box_range(n_lv), dst_idx_dev=tgt_pos_lv,
                    accumulate=True, wait_for=[evt],
                )
            evt = self._run_octant_butterfly_scatter(
                y_oct_t, pot_dev, accumulate=True, oct_meta=oct_meta, wait_for=[evt]
            )
            del y_oct_t
            return evt
        for tail_in, tail_pmat, tgt_pos_lv, tgt_gidx_lv in extra_tail_by_lev.values():
            assert tgt_gidx_lv is not None
            n_lv = int(tgt_pos_lv.size)
            y_oct_t = cla.empty(queue, (n_lv, oct_meta.n_par * oct_meta.n_oct), dtype=dtype, allocator=alloc)
            evt = self._run_parity_matvec(
                tail_in, tail_pmat, y_oct_t, n_boxes=n_lv, accumulate=False, wait_for=[evt]
            )
            evt = self._run_octant_butterfly_scatter(
                y_oct_t, pot_dev, accumulate=True, tgt_gidx_dev=tgt_gidx_lv, oct_meta=oct_meta, wait_for=[evt]
            )
            del y_oct_t
        return evt

    def _eval_direct_target(
        self,
        st: _TargetKernelState,
        src_raw_dev: cla.Array,
        src_act_dev: cla.Array,
        pot_dev: cla.Array,
        *,
        defer_decode: bool,
        evt: cl.Event,
    ) -> tuple[cla.Array | None, cl.Event]:
        """Evaluate online ``u_p`` + compressed List 1 CSR for one target kernel."""
        queue, alloc, om, plan, tf = self.wrangler.queue, self._mem_pool, self._oct_meta, st.plan, self.config.transform

        if self.is_homogeneous:
            assert st.S_up_oct_unit is not None
            y_oct_up = cla.empty(queue, (plan.n_tboxes, om.n_par * om.n_oct), dtype=self.dtype, allocator=alloc)
            evt = self._run_parity_matvec(
                src_raw_dev, st.S_up_oct_unit, y_oct_up, n_boxes=plan.n_tboxes,
                src_idx_dev=self._tbox_active_dev, dst_idx_dev=self._get_box_range(plan.n_tboxes),
                box_scale_dev=st.tbox_up_scale_dev, accumulate=False, wait_for=[evt],
            )
            evt = self._run_octant_butterfly_scatter(y_oct_up, pot_dev, accumulate=False, wait_for=[evt])
            del y_oct_up
        else:
            for lv in self._active_tgt_levels:
                tgt_act_lv, tgt_gidx_lv = self._tgt_act_by_lev_dev[lv], self._tgt_gidx_by_lev_dev[lv]
                n_lv = int(tgt_act_lv.size)
                y_oct_up = cla.empty(queue, (n_lv, om.n_par * om.n_oct), dtype=self.dtype, allocator=alloc)
                evt = self._run_parity_matvec(
                    src_raw_dev, st.S_up_oct_by_lev[lv], y_oct_up, n_boxes=n_lv,
                    src_idx_dev=tgt_act_lv, dst_idx_dev=self._get_box_range(n_lv),
                    accumulate=False, wait_for=[evt],
                )
                evt = self._run_octant_butterfly_scatter(
                    y_oct_up, pot_dev, accumulate=False, tgt_gidx_dev=tgt_gidx_lv, wait_for=[evt]
                )
                del y_oct_up

        box_disp_mass: cla.Array | None = None
        if st.disp_w_src_dev is not None:
            assert st.disp_source_factor_dev is not None
            box_disp_mass = cla.empty(queue, (plan.n_active_boxes,), dtype=self.dtype, allocator=alloc)
            evt = run_box_disp_mass(
                queue, src_act_dev, st.disp_w_src_dev, st.disp_source_factor_dev, box_disp_mass,
                transform=tf, wait_for=[evt],
            )

        common_disp_kw = {
            "box_disp_mass_dev": box_disp_mass,
            "csr_starts_dev": plan.csr_starts_dev,
            "pair_sbox_dev": plan.pair_sbox_dev,
            "n_pairs": plan.n_pairs,
            "wait_for": [evt],
        }
        if st.orbit_tables is not None and st.orbit_plan is not None:
            u_H_full = cla.empty(
                queue, (plan.n_tboxes + st.orbit_plan.pad_rows, self.n_tgt_H), dtype=self.dtype, allocator=alloc
            )
            evt = run_orbit_resident_list1(
                queue,
                src_act_dev,
                st.orbit_tables,
                st.orbit_plan,
                u_H_full,
                transform=tf,
                allocator=alloc,
                backend=self.config.effective_backend,
                fold=self.uses_folded_list1,
                **common_disp_kw,
            )
            u_H = u_H_full[: plan.n_tboxes]
        elif st.stream_plan is not None:
            u_H_full = cla.empty(
                queue, (plan.n_tboxes + st.stream_plan.pad_rows, self.n_tgt_H), dtype=self.dtype, allocator=alloc
            )
            if st.T_cases_fp16_bits is not None and st.T_cases_fp16_scales is not None:
                evt = run_fp16_case_list1(
                    queue, src_act_dev, st.T_cases_fp16_bits, st.T_cases_fp16_scales,
                    st.stream_plan, u_H_full, svd_factors=st.svd_factors,
                    transform=tf, allocator=alloc, **common_disp_kw,
                )
            elif st.T_cases_T_host is not None or (st.svd_factors is not None and st.svd_factors.factors_host is not None):
                evt = run_streamed_list1(
                    queue, src_act_dev, st.T_cases_T_host, st.stream_plan, u_H_full,
                    svd_factors=st.svd_factors, transform=tf,
                    gemm_threshold_bytes=self.config.list1_stream_gemm_threshold_bytes,
                    allocator=alloc, **common_disp_kw,
                )
            elif st.svd_factors is not None:
                evt = run_resident_hybrid_list1(
                    queue, src_act_dev, st.T_cases_T_dev, st.stream_plan, u_H_full,
                    svd_factors=st.svd_factors, transform=tf,
                    gemm_threshold_bytes=self.config.list1_stream_gemm_threshold_bytes,
                    allocator=alloc, **common_disp_kw,
                )
            else:
                assert isinstance(st.T_cases_T_dev, cla.Array)
                evt = run_resident_case_list1_gpu(
                    queue, src_act_dev, st.T_cases_T_dev, st.stream_plan, u_H_full, **common_disp_kw
                )
            u_H = u_H_full[: plan.n_tboxes]
        else:
            assert isinstance(st.T_cases_T_dev, cla.Array)
            assert plan.csr_starts_dev is not None and plan.pair_sbox_dev is not None
            assert st.pair_cid_dev is not None and st.pair_scale_dev is not None
            u_H = cla.empty(queue, (plan.n_tboxes, self.n_tgt_H), dtype=self.dtype, allocator=alloc)
            evt = run_compressed_list1_csr(
                queue, src_act_dev, st.T_cases_T_dev, plan.csr_starts_dev, plan.pair_sbox_dev,
                st.pair_cid_dev, st.pair_scale_dev, u_H, n_pairs=plan.n_pairs,
                box_disp_mass_dev=box_disp_mass, gpu_plan=st.gpu_plan, cpu_plan=st.cpu_plan,
                transform=tf, wait_for=[evt],
            )
        if box_disp_mass is not None:
            del box_disp_mass

        if defer_decode:
            u_H.add_event(evt)
            return u_H, evt

        evt = self._decode_u_H_to_pot(u_H, pot_dev, accumulate=True, extra_tail_by_lev=None, wait_for=[evt])
        del u_H
        return None, evt

    def clear_transient_state(self) -> None:
        """Drop any cached per-pass buffers and release held pool VRAM."""
        self._pending_h_accum = None
        self._cached_src_raw = None
        self._cached_src_act = None
        self._pending_h_accum_batch = None
        self._cached_src_raw_batch = None
        self._cached_src_act_batch = None
        self._mem_pool.free_held()

    def _get_batch_box_indices(
        self, base_idx_dev: cla.Array | None, n_boxes: int, n_rhs: int
    ) -> cla.Array:
        """Expand box index map ``base_idx`` to interleaved ``(b, k) -> base_idx[b]*K + k``."""
        if base_idx_dev is None:
            return self._get_box_range(n_boxes * n_rhs)
        key = (id(base_idx_dev), int(n_boxes), int(n_rhs))
        cached = self._batch_idx_cache.get(key)
        if cached is not None:
            return cached
        queue = self.wrangler.queue
        base_h = base_idx_dev.get(queue=queue).astype(np.int64, copy=False)
        expanded = (
            base_h[:, None] * np.int64(n_rhs)
            + np.arange(n_rhs, dtype=np.int64)[None, :]
        ).ravel()
        arr_dev = cla.to_device(queue, _compact_index_array(expanded))
        self._batch_idx_cache[key] = arr_dev
        return arr_dev

    def _get_batch_box_scales(
        self, base_scale_dev: cla.Array, n_rhs: int
    ) -> cla.Array:
        """Repeat per-box scale vector across ``n_rhs`` contiguous RHS slots."""
        key = (id(base_scale_dev), int(n_rhs))
        cached = self._batch_scale_cache.get(key)
        if cached is not None:
            return cached
        queue = self.wrangler.queue
        rep = np.repeat(base_scale_dev.get(queue=queue), int(n_rhs))
        arr_dev = cla.to_device(queue, np.ascontiguousarray(rep))
        self._batch_scale_cache[key] = arr_dev
        return arr_dev

    def _normalize_batch_rhs_input(
        self, arr: Any, *, rhs_axis: int
    ) -> tuple[cla.Array, bool, bool]:
        """Normalize a 2D multi-RHS density array to contiguous ``(K, n_pts)`` on device."""
        if rhs_axis not in (0, 1, -1):
            raise ValueError(f"rhs_axis must be 0 or -1 (or 1), got {rhs_axis!r}")
        queue = self.wrangler.queue
        is_dev = isinstance(arr, cla.Array)
        is_trailing = rhs_axis in (1, -1)
        if is_dev:
            if arr.ndim != 2:
                raise ValueError(
                    f"multi-RHS input must be 2D of shape (K, N) or (N, K), got {arr.shape}"
                )
            if is_trailing:
                host = np.ascontiguousarray(arr.get(queue=queue).T)
                return cla.to_device(queue, host), True, True
            arr_q = arr.with_queue(queue)
            if arr_q.flags.c_contiguous:
                return arr_q, True, False
            return (
                cla.to_device(queue, np.ascontiguousarray(arr_q.get(queue=queue))),
                True,
                False,
            )
        host_np = np.asarray(arr)
        if host_np.ndim != 2:
            raise ValueError(
                f"multi-RHS input must be 2D of shape (K, N) or (N, K), got {host_np.shape}"
            )
        host_kn = np.ascontiguousarray(host_np.T if is_trailing else host_np)
        return cla.to_device(queue, host_kn), False, is_trailing

    def _encode_src_modes_batch(
        self, values_kn_dev: cla.Array, *, is_weighted: bool
    ) -> tuple[cla.Array, cla.Array, cl.Event]:
        """Batched separable :math:`O(K q^{d+1})` Chebyshev encode returning ``(n_act, K, n_src)``."""
        queue = self.wrangler.queue
        tf = self.config.transform
        alloc = self._mem_pool
        n_rhs = int(values_kn_dev.shape[0])
        n_act = self.plan.n_active_boxes

        f_flat, evt = gather_leaf_particles(
            queue,
            values_kn_dev,
            self._box_gidx_c_dev,
            weights_dev=None,
            transform=tf,
            allocator=alloc,
        )
        # f_flat has shape (n_act, n_rhs, n_q)
        n_total = n_act * n_rhs
        if self._use_fp16_storage and n_total > 0:
            self._last_precision_fallback_reason = None
            if np.dtype(f_flat.dtype) == np.dtype(np.float32):
                bits_f, sc_f, evt = per_box_rescale_device(
                    queue,
                    f_flat.reshape(n_total, self.n_q),
                    transform=tf,
                    wait_for=[evt],
                    allocator=alloc,
                )
                del f_flat
                f_flat, evt = per_box_unscale_device(
                    queue, bits_f, sc_f, transform=tf, wait_for=[evt], allocator=alloc
                )
                del bits_f, sc_f
            else:
                evt.wait()
                f_host = f_flat.get(queue=queue)
                dr = self._precision_policy.check_dynamic_range(
                    f_host.reshape(n_total, self.n_q), per_box=True
                )
                self._last_safety_margin = dr.safety_margin
                if not dr.fp16_safe and self._precision_policy.allow_fallback:
                    self._last_precision_fallback_reason = (
                        dr.reason or "fp16_dynamic_range_exceeded"
                    )
                    if not dr.fp32_safe:
                        raise OverflowError(
                            f"PDE-conforming FP16/FP32 leaf input failed dynamic-range "
                            f"check ({dr.reason}; max_abs={dr.max_abs:.3e})"
                        )
                    f_flat = cla.to_device(
                        queue, np.ascontiguousarray(f_host.astype(np.float32))
                    )
                    evt = cl.enqueue_marker(queue)
                else:
                    f32_tiny = float(np.finfo(np.float32).tiny)
                    f_f32_h = np.where(
                        np.abs(f_host) >= f32_tiny, f_host, 0.0
                    ).astype(np.float32)
                    f_f32 = cla.to_device(
                        queue, np.ascontiguousarray(f_f32_h)
                    )
                    bits_f, sc_f, evt = per_box_rescale_device(
                        queue,
                        f_f32.reshape(n_total, self.n_q),
                        transform=tf,
                        allocator=alloc,
                    )
                    del f_flat, f_f32
                    f_flat, evt = per_box_unscale_device(
                        queue, bits_f, sc_f, transform=tf, wait_for=[evt], allocator=alloc
                    )
                    del bits_f, sc_f
        elif self._use_fp16_complex_leaf and n_total > 0:
            evt.wait()
            f_h = f_flat.get(queue=queue).reshape(n_total, self.n_q)
            del f_flat
            recs: list[np.ndarray] = []
            for part in (f_h.real, f_h.imag):
                bits_p, sc_p, ev_p = per_box_rescale_device(
                    queue,
                    np.ascontiguousarray(part, dtype=np.float32),
                    transform=tf,
                    allocator=alloc,
                )
                rec_p, ev_p = per_box_unscale_device(
                    queue, bits_p, sc_p, transform=tf, wait_for=[ev_p], allocator=alloc
                )
                ev_p.wait()
                recs.append(rec_p.get(queue=queue))
                del bits_p, sc_p, rec_p
            f_flat = cla.to_device(
                queue,
                np.ascontiguousarray(
                    (recs[0] + 1j * recs[1]).astype(np.complex64, copy=False)
                ),
            )
            evt = cl.enqueue_marker(queue)
        elif np.dtype(f_flat.dtype) != self.dtype:
            evt.wait()
            f_flat = f_flat.with_queue(queue).astype(self.dtype, queue=queue)
            evt = cl.enqueue_marker(
                queue, wait_for=getattr(f_flat, "events", None) or None
            )

        f_nd = f_flat.reshape(n_total, *((self.q,) * self.dim))
        cheb_nd, evt = tensor_contract_nd(
            queue,
            f_nd,
            self._c1d_weighted_dev if is_weighted else self._c1d_dev,
            transform=tf,
            wait_for=[evt],
            allocator=alloc,
        )
        del f_flat, f_nd

        src_raw = cla.empty(
            queue, (n_act, n_rhs, self.n_src_raw), dtype=self.dtype, allocator=alloc
        )
        evt = run_extract_modes_batch(
            queue,
            cheb_nd.reshape(n_act, n_rhs, self.n_q),
            self._mode_flat_idx_dev,
            src_raw,
            box_scale_dev=(self._act_inv_vol_dev if is_weighted else None),
            transform=tf,
            wait_for=[evt],
        )
        del cheb_nd
        if self._p_act_parity is None:
            return src_raw, src_raw, evt

        src_act = cla.empty(
            queue, (n_act, n_rhs, self.n_src), dtype=self.dtype, allocator=alloc
        )
        evt = self._run_parity_matvec(
            src_raw.reshape(n_total, self.n_src_raw),
            self._p_act_parity,
            src_act.reshape(n_total, self.n_src),
            n_boxes=n_total,
            accumulate=False,
            wait_for=[evt],
        )
        return src_raw, src_act, evt

    def _decode_u_H_to_pot_batch(
        self,
        u_H_batch: cla.Array,
        pot_kn_dev: cla.Array,
        *,
        accumulate: bool,
        extra_tail_by_lev: dict[
            int, tuple[cla.Array, _ParitySparseMatrixDev, cla.Array, cla.Array | None]
        ]
        | None,
        wait_for: list[cl.Event],
    ) -> cl.Event:
        """Decode batched ``u_H (n_tboxes, K, n_tgt_H)`` into ``pot_kn_dev (K, n_pts)``."""
        queue, alloc, om, plan, tf = (
            self.wrangler.queue,
            self._mem_pool,
            self._oct_meta,
            self.plan,
            self.config.transform,
        )
        n_rhs = int(u_H_batch.shape[1])
        evt = (
            wait_for[0]
            if len(wait_for) == 1
            else cl.enqueue_marker(queue, wait_for=wait_for)
        )

        if self.is_homogeneous:
            assert self._V_H_oct_unit_dev is not None
            n_tot = plan.n_tboxes * n_rhs
            y_oct_h = cla.empty(
                queue,
                (plan.n_tboxes, n_rhs, om.n_par * om.n_oct),
                dtype=self.dtype,
                allocator=alloc,
            )
            evt = self._run_parity_matvec(
                u_H_batch.reshape(n_tot, self.n_tgt_H),
                self._V_H_oct_unit_dev,
                y_oct_h.reshape(n_tot, om.n_par * om.n_oct),
                n_boxes=n_tot,
                accumulate=False,
                wait_for=[evt],
            )
            if extra_tail_by_lev:
                for tail_in, tail_pmat, tgt_pos_dev, _ in extra_tail_by_lev.values():
                    n_lv = int(tgt_pos_dev.size)
                    n_lv_k = n_lv * n_rhs
                    evt = self._run_parity_matvec(
                        tail_in.reshape(n_lv_k, tail_pmat.n_in),
                        tail_pmat,
                        y_oct_h.reshape(n_tot, om.n_par * om.n_oct),
                        n_boxes=n_lv_k,
                        src_idx_dev=self._get_box_range(n_lv_k),
                        dst_idx_dev=self._get_batch_box_indices(
                            tgt_pos_dev, n_lv, n_rhs
                        ),
                        accumulate=True,
                        wait_for=[evt],
                    )
            evt = run_octant_butterfly_scatter_batch(
                queue,
                y_oct_h,
                om,
                self._tgt_gidx_c_dev,
                pot_kn_dev,
                accumulate=accumulate,
                transform=tf,
                wait_for=[evt],
            )
            del y_oct_h
            return evt

        n_tot = plan.n_tboxes * n_rhs
        for lv in self._active_tgt_levels:
            if extra_tail_by_lev and lv in extra_tail_by_lev:
                tail_in, tail_pmat, tgt_pos_lv, tgt_gidx_lv = extra_tail_by_lev[lv]
            else:
                tail_in, tail_pmat = None, None
                tgt_pos_lv, tgt_gidx_lv = (
                    self._tgt_pos_by_lev_dev[lv],
                    self._tgt_gidx_by_lev_dev[lv],
                )
            n_lv = int(tgt_pos_lv.size)
            n_lv_k = n_lv * n_rhs
            y_oct_lv = cla.empty(
                queue,
                (n_lv, n_rhs, om.n_par * om.n_oct),
                dtype=self.dtype,
                allocator=alloc,
            )
            evt = self._run_parity_matvec(
                u_H_batch.reshape(n_tot, self.n_tgt_H),
                self._V_H_oct_by_lev_dev[lv],
                y_oct_lv.reshape(n_lv_k, om.n_par * om.n_oct),
                n_boxes=n_lv_k,
                src_idx_dev=self._get_batch_box_indices(tgt_pos_lv, n_lv, n_rhs),
                dst_idx_dev=self._get_box_range(n_lv_k),
                accumulate=False,
                wait_for=[evt],
            )
            if tail_in is not None and tail_pmat is not None:
                evt = self._run_parity_matvec(
                    tail_in.reshape(n_lv_k, tail_pmat.n_in),
                    tail_pmat,
                    y_oct_lv.reshape(n_lv_k, om.n_par * om.n_oct),
                    n_boxes=n_lv_k,
                    accumulate=True,
                    wait_for=[evt],
                )
            assert tgt_gidx_lv is not None
            evt = run_octant_butterfly_scatter_batch(
                queue,
                y_oct_lv,
                om,
                tgt_gidx_lv,
                pot_kn_dev,
                accumulate=accumulate,
                transform=tf,
                wait_for=[evt],
            )
            del y_oct_lv
        return evt

    def _eval_direct_target_batch(
        self,
        st: _TargetKernelState,
        src_raw_batch: cla.Array,
        src_act_batch: cla.Array,
        pot_kn_dev: cla.Array,
        *,
        defer_decode: bool,
        evt: cl.Event,
    ) -> tuple[cla.Array | None, cl.Event]:
        """Evaluate batched online ``u_p`` + orbit-resident/case List 1 for one target kernel."""
        queue, alloc, om, plan, tf = (
            self.wrangler.queue,
            self._mem_pool,
            self._oct_meta,
            st.plan,
            self.config.transform,
        )
        n_rhs = int(src_act_batch.shape[1])
        n_act_tot = plan.n_active_boxes * n_rhs

        if self.is_homogeneous:
            assert st.S_up_oct_unit is not None
            n_tb_k = plan.n_tboxes * n_rhs
            y_oct_up = cla.empty(
                queue,
                (plan.n_tboxes, n_rhs, om.n_par * om.n_oct),
                dtype=self.dtype,
                allocator=alloc,
            )
            evt = self._run_parity_matvec(
                src_raw_batch.reshape(n_act_tot, self.n_src_raw),
                st.S_up_oct_unit,
                y_oct_up.reshape(n_tb_k, om.n_par * om.n_oct),
                n_boxes=n_tb_k,
                src_idx_dev=self._get_batch_box_indices(
                    self._tbox_active_dev, plan.n_tboxes, n_rhs
                ),
                dst_idx_dev=self._get_box_range(n_tb_k),
                box_scale_dev=(
                    self._get_batch_box_scales(st.tbox_up_scale_dev, n_rhs)
                    if st.tbox_up_scale_dev is not None
                    else None
                ),
                accumulate=False,
                wait_for=[evt],
            )
            evt = run_octant_butterfly_scatter_batch(
                queue,
                y_oct_up,
                om,
                self._tgt_gidx_c_dev,
                pot_kn_dev,
                accumulate=False,
                transform=tf,
                wait_for=[evt],
            )
            del y_oct_up
        else:
            for lv in self._active_tgt_levels:
                tgt_act_lv, tgt_gidx_lv = (
                    self._tgt_act_by_lev_dev[lv],
                    self._tgt_gidx_by_lev_dev[lv],
                )
                n_lv = int(tgt_act_lv.size)
                n_lv_k = n_lv * n_rhs
                y_oct_up = cla.empty(
                    queue,
                    (n_lv, n_rhs, om.n_par * om.n_oct),
                    dtype=self.dtype,
                    allocator=alloc,
                )
                evt = self._run_parity_matvec(
                    src_raw_batch.reshape(n_act_tot, self.n_src_raw),
                    st.S_up_oct_by_lev[lv],
                    y_oct_up.reshape(n_lv_k, om.n_par * om.n_oct),
                    n_boxes=n_lv_k,
                    src_idx_dev=self._get_batch_box_indices(tgt_act_lv, n_lv, n_rhs),
                    dst_idx_dev=self._get_box_range(n_lv_k),
                    accumulate=False,
                    wait_for=[evt],
                )
                evt = run_octant_butterfly_scatter_batch(
                    queue,
                    y_oct_up,
                    om,
                    tgt_gidx_lv,
                    pot_kn_dev,
                    accumulate=False,
                    transform=tf,
                    wait_for=[evt],
                )
                del y_oct_up

        box_disp_mass: cla.Array | None = None
        if st.disp_w_src_dev is not None:
            assert st.disp_source_factor_dev is not None
            box_disp_mass = cla.empty(
                queue, (plan.n_active_boxes, n_rhs), dtype=self.dtype, allocator=alloc
            )
            evt = run_box_disp_mass_batch(
                queue,
                src_act_batch,
                st.disp_w_src_dev,
                st.disp_source_factor_dev,
                box_disp_mass,
                transform=tf,
                wait_for=[evt],
            )

        common_disp_kw = {
            "box_disp_mass_dev": box_disp_mass,
            "csr_starts_dev": plan.csr_starts_dev,
            "pair_sbox_dev": plan.pair_sbox_dev,
            "n_pairs": plan.n_pairs,
            "wait_for": [evt],
        }
        u_H = cla.empty(
            queue, (plan.n_tboxes, n_rhs, self.n_tgt_H), dtype=self.dtype, allocator=alloc
        )
        if st.orbit_tables is not None and st.orbit_plan is not None:
            evt = run_orbit_resident_list1_batch(
                queue,
                src_act_batch,
                st.orbit_tables,
                st.orbit_plan,
                u_H,
                transform=tf,
                allocator=alloc,
                backend=self.config.effective_backend,
                fold=self.uses_folded_list1,
                **common_disp_kw,
            )
        elif (
            st.stream_plan is not None
            and st.T_cases_fp16_bits is None
            and st.svd_factors is None
        ):
            evt = run_case_list1_batch(
                queue,
                src_act_batch,
                st.T_cases_T_dev,
                st.T_cases_T_host,
                st.stream_plan,
                u_H,
                transform=tf,
                allocator=alloc,
                **common_disp_kw,
            )
        else:
            # Fallback for non-orbit FP16/SVD/CSR plans: preserve exact parity per RHS.
            evt.wait()
            src_act_h = src_act_batch.get(queue=queue)
            u_H_h = np.empty((plan.n_tboxes, n_rhs, self.n_tgt_H), dtype=self.dtype)
            disp_h = (
                box_disp_mass.get(queue=queue) if box_disp_mass is not None else None
            )
            for k_i in range(n_rhs):
                s_k = cla.to_device(
                    queue, np.ascontiguousarray(src_act_h[:, k_i, :]), allocator=alloc
                )
                d_k = (
                    cla.to_device(
                        queue, np.ascontiguousarray(disp_h[:, k_i]), allocator=alloc
                    )
                    if disp_h is not None
                    else None
                )
                disp_kw_k = {
                    "box_disp_mass_dev": d_k,
                    "csr_starts_dev": plan.csr_starts_dev,
                    "pair_sbox_dev": plan.pair_sbox_dev,
                    "n_pairs": plan.n_pairs,
                    "wait_for": None,
                }
                if st.stream_plan is not None:
                    u_k_full = cla.empty(
                        queue,
                        (plan.n_tboxes + st.stream_plan.pad_rows, self.n_tgt_H),
                        dtype=self.dtype,
                        allocator=alloc,
                    )
                    if (
                        st.T_cases_fp16_bits is not None
                        and st.T_cases_fp16_scales is not None
                    ):
                        ev_k = run_fp16_case_list1(
                            queue,
                            s_k,
                            st.T_cases_fp16_bits,
                            st.T_cases_fp16_scales,
                            st.stream_plan,
                            u_k_full,
                            svd_factors=st.svd_factors,
                            transform=tf,
                            allocator=alloc,
                            **disp_kw_k,
                        )
                    elif st.T_cases_T_host is not None or (
                        st.svd_factors is not None
                        and st.svd_factors.factors_host is not None
                    ):
                        ev_k = run_streamed_list1(
                            queue,
                            s_k,
                            st.T_cases_T_host,
                            st.stream_plan,
                            u_k_full,
                            svd_factors=st.svd_factors,
                            transform=tf,
                            gemm_threshold_bytes=self.config.list1_stream_gemm_threshold_bytes,
                            allocator=alloc,
                            **disp_kw_k,
                        )
                    else:
                        ev_k = run_resident_hybrid_list1(
                            queue,
                            s_k,
                            st.T_cases_T_dev,
                            st.stream_plan,
                            u_k_full,
                            svd_factors=st.svd_factors,
                            transform=tf,
                            gemm_threshold_bytes=self.config.list1_stream_gemm_threshold_bytes,
                            allocator=alloc,
                            **disp_kw_k,
                        )
                    u_k = u_k_full[: plan.n_tboxes]
                else:
                    assert isinstance(st.T_cases_T_dev, cla.Array)
                    assert (
                        plan.csr_starts_dev is not None
                        and plan.pair_sbox_dev is not None
                    )
                    assert st.pair_cid_dev is not None and st.pair_scale_dev is not None
                    u_k = cla.empty(
                        queue,
                        (plan.n_tboxes, self.n_tgt_H),
                        dtype=self.dtype,
                        allocator=alloc,
                    )
                    ev_k = run_compressed_list1_csr(
                        queue,
                        s_k,
                        st.T_cases_T_dev,
                        plan.csr_starts_dev,
                        plan.pair_sbox_dev,
                        st.pair_cid_dev,
                        st.pair_scale_dev,
                        u_k,
                        n_pairs=plan.n_pairs,
                        box_disp_mass_dev=d_k,
                        gpu_plan=st.gpu_plan,
                        cpu_plan=st.cpu_plan,
                        transform=tf,
                    )
                ev_k.wait()
                u_H_h[:, k_i, :] = u_k.get(queue=queue)
                del s_k, u_k, d_k
            cl.enqueue_copy(queue, u_H.data, np.ascontiguousarray(u_H_h))
            evt = cl.enqueue_marker(queue)

        if box_disp_mass is not None:
            del box_disp_mass

        if defer_decode:
            u_H.add_event(evt)
            return u_H, evt

        evt = self._decode_u_H_to_pot_batch(
            u_H, pot_kn_dev, accumulate=True, extra_tail_by_lev=None, wait_for=[evt]
        )
        del u_H
        return None, evt


class PDEConformingBoxcodeEngine(BasePDEConformingEngine):
    """Self-contained leaf-stage accelerator attached to an
    :class:`~volumential.fmm.sumpy.FPNDSumpyExpansionWrangler`.

    Supports 2D and 3D Laplace, Helmholtz, Yukawa, Biharmonic, Stokeslet,
    Stresslet, Elasticity (Navier--Cauchy), and Brinkmanlet potentials,
    including single- and multi-kernel axis target/source derivatives and
    multi-source-kernel P2M.
    """

    def __init__(self, wrangler: Any, config: PDEConformingConfig) -> None:
        """Initialize the Sumpy PDE-conforming engine."""
        super().__init__(wrangler, config)
        self._cached_src_w0_dev: cla.Array | None = None
        self._p2m_level_starts_host: np.ndarray | None = None
        self._p2m_src_boxes_host: np.ndarray | None = None
        self._l2p_level_starts_host: np.ndarray | None = None
        self._l2p_tgt_boxes_host: np.ndarray | None = None

    def clear_transient_state(self) -> None:
        """Drop any cached per-pass buffers (safe to call in ``finally`` blocks)."""
        super().clear_transient_state()
        self._cached_src_w0_dev = None

    @staticmethod
    def check_compatibility(wrangler: Any) -> tuple[bool, str]:
        """Return ``(is_compatible, reason)`` for a Sumpy *wrangler*."""
        import sumpy.expansion.local as sel
        import sumpy.expansion.multipole as sem

        tree = wrangler.tree
        dim = int(tree.dimensions)
        dtype = np.dtype(wrangler.dtype)
        if dtype.kind not in ("f", "c"):
            return False, f"unsupported dtype={dtype}"
        if getattr(wrangler, "screened_mixed_split", False):
            return False, "screened_mixed_split is active"

        ok, reason, parsed_tgts = BasePDEConformingEngine._check_common_compatibility(
            wrangler,
            device_tree=tree,
            root_extent=float(tree.root_extent),
            dim=dim,
            counts=tree.box_target_counts_nonchild.get(wrangler.queue),
            box_levels=tree.box_levels.get(wrangler.queue),
        )
        if not ok:
            return False, reason

        ref0 = parsed_tgts[0]
        target_kernels = wrangler.tree_indep.target_kernels
        kkw = wrangler.kernel_extra_kwargs or {}
        needs_complex = (
            any(isinstance(v, complex) and v.imag != 0.0 for v in (ref0.sigma, ref0.mu, ref0.nu))
            or any(k.is_complex_valued for k in target_kernels)
        )
        if needs_complex and dtype.kind != "c":
            return False, f"complex kernel requires complex wrangler dtype, got {dtype}"

        source_kernels = getattr(wrangler.tree_indep, "expansion_source_kernels", None)
        if not source_kernels:
            return False, "missing expansion source kernels"
        parsed_srcs: list[_ParsedPDEKernel] = []
        for sknl in source_kernels:
            ps = _parse_pde_kernel(sknl, kkw)
            if ps is None or ps.base_kernel != ref0.base_kernel or ps.tgt_deriv_order != 0:
                return False, f"unsupported expansion source kernel {sknl!r}"
            parsed_srcs.append(ps)
        strength_usage = getattr(wrangler.tree_indep, "strength_usage", None)
        if strength_usage is not None and (
            len(strength_usage) != len(parsed_srcs)
            or any(isinstance(u, bool) or not isinstance(u, (int, np.integer)) or int(u) < 0 for u in strength_usage)
        ):
            return False, f"unsupported strength_usage={strength_usage!r}"
        if len(parsed_srcs) == 1:
            src_axes_sorted = sorted(parsed_srcs[0].src_axes)
            for pk in parsed_tgts:
                if sorted(pk.src_axes) != src_axes_sorted:
                    return False, f"source-derivative mismatch between target {pk.kernel!r} and source {source_kernels[0]!r}"
        else:
            allowed_src_axes = {tuple(sorted(ps.src_axes)) for ps in parsed_srcs}
            for pk in parsed_tgts:
                if pk.src_deriv_order != 0 and tuple(sorted(pk.src_axes)) not in allowed_src_axes:
                    return False, f"source-derivative mismatch between target {pk.kernel!r} and sources {source_kernels!r}"

        for ord_val in sorted({int(o) for o in wrangler.level_orders}):
            mp_exp = wrangler.tree_indep.multipole_expansion(ord_val)
            loc_exp = wrangler.tree_indep.local_expansion(ord_val)
            if not isinstance(mp_exp, sem.LinearPDEConformingVolumeTaylorMultipoleExpansion):
                return False, f"multipole expansion {type(mp_exp).__name__} is not LinearPDEConforming"
            if not isinstance(loc_exp, sel.LinearPDEConformingVolumeTaylorLocalExpansion):
                return False, f"local expansion {type(loc_exp).__name__} is not LinearPDEConforming"
        return True, "ok"

    def _probe_e2p(
        self,
        loc_exp: Any,
        out_knl: Any,
        pts_c_unit: np.ndarray,
        b_ext: float,
        rscale: float,
        col_indices: list[int] | None = None,
    ) -> np.ndarray:
        """Probe Sumpy ``E2PFromSingleBox(loc_exp, [out_knl])`` on a box of extent *b_ext*."""
        return self._probe_sumpy_e2p_basis(
            self.wrangler._actx,
            loc_exp,
            out_knl,
            pts_c_unit,
            b_ext,
            rscale,
            dim=int(self.wrangler.tree.dimensions),
            col_indices=col_indices,
            probe_dtype=np.complex128 if self.dtype.kind == "c" else np.float64,
            out_dtype=self.dtype,
        )

    def _probe_p2m(
        self,
        mp_exp: Any,
        source_kernels: list[Any],
        pts_c_unit: np.ndarray,
        w_c_unit: np.ndarray,
        V_src: np.ndarray,
        b_ext: float,
        rscale: float,
    ) -> np.ndarray:
        """Probe Sumpy ``P2EFromSingleBox(mp_exp, source_kernels)`` on a box of extent *b_ext*."""
        from sumpy.p2e import P2EFromSingleBox

        actx = self.wrangler._actx
        dim = int(self.wrangler.tree.dimensions)
        n_q, n_src = V_src.shape
        str_dtype = np.complex128 if self.dtype.kind == "c" else np.float64
        str_p = np.ascontiguousarray(((b_ext**dim) * w_c_unit[:, None] * V_src).T.ravel(), dtype=str_dtype)
        mp_dev = _unwrap_single(
            P2EFromSingleBox(mp_exp, source_kernels)(
                actx,
                centers=actx.from_numpy(np.zeros((dim, n_src), dtype=np.float64)),
                sources=actx.from_numpy(np.tile(b_ext * pts_c_unit, (1, n_src))),
                source_boxes=actx.from_numpy(np.arange(n_src, dtype=np.int32)),
                box_source_starts=actx.from_numpy(
                    _compact_index_array(np.arange(n_src + 1, dtype=np.int64) * int(n_q))
                ),
                box_source_counts_nonchild=actx.from_numpy(np.full(n_src, n_q, dtype=np.int32)),
                strengths=[actx.from_numpy(str_p)],
                rscale=float(rscale),
                nboxes=n_src,
                tgt_base_ibox=0,
                **(self.wrangler.kernel_extra_kwargs or {}),
            )
        )
        return np.ascontiguousarray(actx.to_numpy(mp_dev).T, dtype=self.dtype)

    def _ensure_setup(self) -> None:
        if self._setup_done:
            return

        import sumpy.expansion.local as sel

        w, cfg, queue, tree, trav = self.wrangler, self.config, self.wrangler.queue, self.wrangler.tree, self.wrangler.traversal
        dim, dtype, kkw = int(tree.dimensions), np.dtype(w.dtype), w.kernel_extra_kwargs or {}
        source_kernels = list(w.tree_indep.expansion_source_kernels)
        parsed_srcs = [p for k in source_kernels if (p := _parse_pde_kernel(k, kkw)) is not None]
        assert len(parsed_srcs) == len(source_kernels)
        raw_su = getattr(w.tree_indep, "strength_usage", None)
        strength_usage = tuple(int(u) for u in raw_su) if raw_su is not None else tuple(range(len(parsed_srcs)))

        def _probe_basis(
            loc_H: Any, base_knl: Any, pts_c_unit: np.ndarray, deg_H: int, n_tgt_H: int, b_l: float | None, lv: int | None
        ) -> np.ndarray:
            if lv is None or b_l is None:
                return self._probe_e2p(loc_H, base_knl, pts_c_unit, 1.0, 1.0)
            ord_lv = int(w.level_orders[lv])
            loc_lv_exp = w.tree_indep.local_expansion(ord_lv)
            use_rs = bool(getattr(loc_lv_exp, "use_rscale", getattr(loc_H, "use_rscale", True)))
            rs_l = float(w.level_to_rscale(lv)) if use_rs else 1.0
            if ord_lv >= deg_H:
                return self._probe_e2p(loc_lv_exp, base_knl, pts_c_unit, b_l, rs_l, col_indices=list(range(n_tgt_H)))
            return self._probe_e2p(
                sel.LinearPDEConformingVolumeTaylorLocalExpansion(base_knl, deg_H, use_rscale=use_rs),
                base_knl, pts_c_unit, b_l, rs_l,
            )

        trav_tboxes_host, trav_nstarts_host, trav_nlists_host, nlists_dev = (
            _resolve_list1_traversal_arrays(trav, tree, queue, cfg.traversal_mode)
        )
        common = self._setup_common(
            device_tree=tree,
            root_extent=float(tree.root_extent),
            nsources=int(tree.nsources),
            dim=dim,
            dtype=dtype,
            inv_scale_factor=1.0,
            raw_counts=tree.box_target_counts_nonchild.get(queue),
            box_centers_host=tree.box_centers.get(queue),
            box_levels_host=tree.box_levels.get(queue).astype(np.int32),
            box_starts_tgt_host=tree.box_target_starts.get(queue),
            box_starts_src_host=tree.box_source_starts.get(queue),
            trav_tboxes_host=trav_tboxes_host,
            trav_nstarts_host=trav_nstarts_host,
            trav_nlists_host=trav_nlists_host,
            nlists_dev=nlists_dev,
            probe_conforming_basis=_probe_basis,
            engine_name="PDEConformingBoxcodeEngine",
        )

        pts_c_unit, w_c_unit, V_src = common["pts_c_unit"], common["w_c_unit"], common["V_src"]
        h_ids = common["h_ids"]
        h_par_raw = [_mode_parity(mi) for mi in h_ids]
        h_par = list(common["tgt_par"])
        n_raw_H = len(h_ids)
        m_h_to_q_unit = common["m_h_to_q_unit"]
        m_h_to_q_by_lev = common["m_h_to_q_by_lev"]
        V_H_base_unit, P_H_base_unit = common["V_H_base_unit"], common["P_H_base_unit"]
        V_H_base_by_lev, P_H_base_by_lev = common["V_H_base_by_lev"], common["P_H_base_by_lev"]
        deg_H, far_dt = self.harm_deg, self.far_dtype

        # Probe P2M once per distinct order (homogeneous) or per active source level (inhomogeneous)
        self._p2m_by_order: dict[int, tuple[list[tuple[_ParitySparseMatrixDev, int]], np.ndarray, bool]] = {}
        self._p2m_by_lev: dict[int, list[_ParitySparseMatrixDev]] = {}
        if self.is_homogeneous:
            for ord_val in sorted({int(o) for o in w.level_orders}):
                mp_exp = w.tree_indep.multipole_expansion(ord_val)
                mp_degs = np.array([sum(mi) for mi in mp_exp.get_coefficient_identifiers()], dtype=np.int32)
                pmats_ord = [
                    (
                        _pack_parity_matrix(
                            queue,
                            self._probe_p2m(mp_exp, [sknl], pts_c_unit, w_c_unit, V_src, 1.0, 1.0).astype(far_dt, copy=False),
                        ),
                        psrc.src_deriv_order,
                    )
                    for sknl, psrc in zip(source_kernels, parsed_srcs, strict=True)
                ]
                self._p2m_by_order[ord_val] = (pmats_ord, mp_degs, bool(getattr(mp_exp, "use_rscale", True)))
        else:
            for lv in self._active_src_levels:
                mp_exp = w.tree_indep.multipole_expansion(int(w.level_orders[lv]))
                b_l = float(tree.root_extent) * (0.5**lv)
                rs_l = float(w.level_to_rscale(lv)) if bool(getattr(mp_exp, "use_rscale", True)) else 1.0
                self._p2m_by_lev[lv] = [
                    _pack_parity_matrix(
                        queue,
                        self._probe_p2m(mp_exp, [sknl], pts_c_unit, w_c_unit, V_src, b_l, rs_l).astype(far_dt, copy=False),
                    )
                    for sknl in source_kernels
                ]

        # Build L2P metadata per active target level for every target kernel
        def _build_tail_oct(
            loc_exp: Any, out_knl: Any, b_e: float, r_s: float, cols: list[int], par_flip: int, loc_ids: list[Any]
        ) -> _ParitySparseMatrixDev | None:
            if cfg.truncate_l2p or not cols:
                return None
            m_tail = self._probe_e2p(loc_exp, out_knl, pts_c_unit, b_e, r_s, col_indices=cols)
            return self._fold_and_pack_octant(m_tail, [_mode_parity(loc_ids[i]) ^ par_flip for i in cols], far_dt)

        def _pack_proj_d(p_h: np.ndarray, v_h: np.ndarray, v_k: np.ndarray, col_pars: list[int]) -> tuple[np.ndarray, _ParitySparseMatrixDev]:
            d_k = _sparsify_projected_matrix(
                _mask_cross_parity(p_h @ v_k, h_par, col_pars).astype(dtype, copy=False),
                v_h,
                w_c_unit,
                tol=1e-15,
            )
            return d_k, _pack_parity_matrix(queue, d_k.astype(far_dt, copy=False), tol=0.0)

        for st in self._target_states:
            pk = st.parsed
            out_knl, t_ord = pk.kernel, pk.tgt_deriv_order
            l2p_by_lev: dict[int, dict[str, Any]] = {}
            unit_cache: dict[int, dict[str, Any]] = {}
            for lv in self._active_tgt_levels:
                ord_lv = int(w.level_orders[lv])
                loc_exp = w.tree_indep.local_expansion(ord_lv)
                loc_ids = list(loc_exp.get_coefficient_identifiers())
                n_loc = len(loc_ids)
                loc_degs = np.array([sum(mi) for mi in loc_ids], dtype=np.int32)
                b_l = float(tree.root_extent) * (0.5**lv)
                rs_l = float(w.level_to_rscale(lv)) if bool(getattr(loc_exp, "use_rscale", True)) else 1.0

                if (
                    common.get("target_basis_is_sumpy_taylor", True)
                    and t_ord == 0
                    and (self.is_homogeneous or ord_lv >= deg_H)
                ):
                    n_copy = min(n_loc, n_raw_H)
                    if loc_ids[:n_copy] != h_ids[:n_copy]:
                        raise RuntimeError("Sumpy local expansion prefix does not match LinearPDEConforming basis")
                    tail_cols = list(range(n_raw_H, n_loc))
                    if self.is_homogeneous:
                        if ord_lv not in unit_cache:
                            entry_u: dict[str, Any] = {
                                "tail_oct": _build_tail_oct(loc_exp, out_knl, 1.0, 1.0, tail_cols, 0, loc_ids)
                            }
                            if m_h_to_q_unit is not None:
                                d_mq = _mask_cross_parity(
                                    m_h_to_q_unit[:, :n_copy], h_par, h_par_raw[:n_copy]
                                )
                                entry_u["D_pmat"] = _pack_parity_matrix(
                                    queue, d_mq.astype(far_dt, copy=False), tol=0.0
                                )
                            unit_cache[ord_lv] = entry_u
                        tail_oct_dev = unit_cache[ord_lv]["tail_oct"]
                        d_pmat_0 = unit_cache[ord_lv].get("D_pmat")
                        h_sc = ((b_l / rs_l) ** loc_degs[:n_copy]).astype(far_dt)
                        tail_sc = ((b_l / rs_l) ** loc_degs[n_raw_H:]).astype(far_dt)
                    else:
                        tail_oct_dev = _build_tail_oct(loc_exp, out_knl, b_l, rs_l, tail_cols, 0, loc_ids)
                        d_pmat_0 = None
                        if lv in m_h_to_q_by_lev:
                            d_mq = _mask_cross_parity(
                                m_h_to_q_by_lev[lv][:, :n_copy], h_par, h_par_raw[:n_copy]
                            )
                            d_pmat_0 = _pack_parity_matrix(
                                queue, d_mq.astype(far_dt, copy=False), tol=0.0
                            )
                        h_sc = np.ones(n_copy, dtype=far_dt)
                        tail_sc = np.ones(max(n_loc - n_raw_H, 0), dtype=far_dt)
                    l2p_by_lev[lv] = {
                        "is_direct_add": d_pmat_0 is None,
                        "n_copy": n_copy,
                        "h_scale_dev": cla.to_device(queue, h_sc),
                        "D_pmat": d_pmat_0,
                        "tail_offset": n_raw_H,
                        "tail_oct_pmat": tail_oct_dev,
                        "tail_scale_dev": cla.to_device(queue, tail_sc) if tail_oct_dev is not None else None,
                    }
                    continue

                max_copy_deg = deg_H + t_ord if self.is_homogeneous else deg_H
                copy_cols = [i for i, d in enumerate(loc_degs.tolist()) if d <= max_copy_deg]
                n_copy = len(copy_cols)
                assert copy_cols == list(range(n_copy)), "Expected ascending total-degree ordering in Sumpy local expansion"
                copy_pars = [_mode_parity(loc_ids[i]) ^ pk.tgt_parity_flip for i in copy_cols]
                if self.is_homogeneous:
                    if ord_lv not in unit_cache:
                        assert P_H_base_unit is not None and V_H_base_unit is not None
                        v_k = self._probe_e2p(loc_exp, out_knl, pts_c_unit, 1.0, 1.0, col_indices=copy_cols)
                        _, d_pmat = _pack_proj_d(P_H_base_unit, V_H_base_unit, v_k, copy_pars)
                        tail_oct_dev = _build_tail_oct(
                            loc_exp, out_knl, 1.0, 1.0, list(range(n_copy, n_loc)), pk.tgt_parity_flip, loc_ids
                        )
                        unit_cache[ord_lv] = {"D_pmat": d_pmat, "tail_oct": tail_oct_dev}
                    d_pmat = unit_cache[ord_lv]["D_pmat"]
                    tail_oct_dev = unit_cache[ord_lv]["tail_oct"]
                    slice_sc = ((b_l ** (-t_ord)) * ((b_l / rs_l) ** loc_degs[:n_copy])).astype(far_dt)
                    tail_sc_dev = (
                        cla.to_device(queue, ((b_l ** (-t_ord)) * ((b_l / rs_l) ** loc_degs[n_copy:])).astype(far_dt))
                        if tail_oct_dev is not None
                        else None
                    )
                    tail_offset = n_copy
                else:
                    p_lv, v_lv = P_H_base_by_lev[lv], V_H_base_by_lev[lv]
                    v_k_all = self._probe_e2p(
                        loc_exp, out_knl, pts_c_unit, b_l, rs_l,
                        col_indices=list(range(n_loc if not cfg.truncate_l2p else n_copy)),
                    )
                    d_k, d_pmat = _pack_proj_d(p_lv, v_lv, v_k_all[:, :n_copy], copy_pars)
                    slice_sc = np.ones(n_copy, dtype=far_dt)
                    tail_oct_dev, tail_sc_dev, tail_offset = None, None, 0
                    if not cfg.truncate_l2p:
                        m_rem = v_k_all.copy()
                        m_rem[:, :n_copy] -= v_lv @ d_k
                        if float(np.max(np.abs(m_rem))) > 1e-14 * max(float(np.max(np.abs(v_k_all))), 1.0):
                            rem_par = [_mode_parity(mi) ^ pk.tgt_parity_flip for mi in loc_ids]
                            # A residual: its parity is checked against the
                            # rounding of what it is the difference of, not
                            # against its own, smaller scale.
                            tail_oct_dev = self._fold_and_pack_octant(
                                m_rem, rem_par, far_dt,
                                verify_tol=_residual_fold_tol(m_rem, v_k_all, v_lv, d_k),
                            )
                            tail_sc_dev = cla.to_device(queue, np.ones(n_loc, dtype=far_dt))
                l2p_by_lev[lv] = {
                    "is_direct_add": False,
                    "n_copy": n_copy,
                    "h_scale_dev": cla.to_device(queue, slice_sc),
                    "D_pmat": d_pmat,
                    "tail_offset": tail_offset,
                    "tail_oct_pmat": tail_oct_dev,
                    "tail_scale_dev": tail_sc_dev,
                }
            st.l2p_by_lev = l2p_by_lev

        self._parsed_srcs = parsed_srcs
        self._strength_usage = strength_usage
        self._p2m_level_cache: dict[tuple[int, int], tuple[cla.Array, cla.Array, cla.Array | None]] = {}
        self._l2p_box_cache: dict[int, tuple[cla.Array, cla.Array, cla.Array | None]] = {}
        self._setup_done = True

    def _alloc_output_zeros(self) -> Any:
        """Allocate zeroed target-potential buffers in ``self.output_dtype``."""
        w = self.wrangler
        if self.output_dtype == self.wrangler_dtype:
            return w.output_zeros()
        return obj_array_1d(
            [cla.zeros(w.queue, (self._nsources,), dtype=self.output_dtype) for _ in range(self.n_target_kernels)]
        )

    def form_multipoles(self, level_start_source_box_nrs, source_boxes, src_weights):
        """Form Sumpy multipole expansions via parity-blocked Chebyshev modal P2M."""
        self._ensure_setup()
        w = self.wrangler
        timing_start = w._start_stage_timing()
        queue, actx = w.queue, w._actx
        mpoles = w.multipole_expansion_zeros(actx)

        if self._p2m_level_starts_host is None:
            self._p2m_level_starts_host = actx.to_numpy(level_start_source_box_nrs)
            self._p2m_src_boxes_host = actx.to_numpy(source_boxes)
        level_starts, src_boxes_host = self._p2m_level_starts_host, self._p2m_src_boxes_host
        assert src_boxes_host is not None

        self._cached_src_raw = self._cached_src_act = self._cached_src_w0_dev = None
        encoded_by_u: dict[int, tuple[cla.Array, cla.Array, cl.Event]] = {}
        for u_idx in dict.fromkeys(self._strength_usage):
            src_wu = src_weights[u_idx].with_queue(queue)
            s_raw, s_act, s_evt = self._encode_src_modes(src_wu, is_weighted=True)
            encoded_by_u[u_idx] = (s_raw, s_act, s_evt)
            if (
                len(self._parsed_srcs) == 1
                and self.config.reuse_encoded_src
                and getattr(w, "_pde_driver_pass_active", False)
            ):
                s_raw.add_event(s_evt)
                s_act.add_event(s_evt)
                self._cached_src_raw, self._cached_src_act, self._cached_src_w0_dev = s_raw, s_act, src_wu

        evt_last: cl.Event | None = None
        far_src_by_u: dict[int, tuple[cla.Array, cl.Event]] = {}
        for s_idx, u_idx in enumerate(self._strength_usage):
            if u_idx not in far_src_by_u:
                _, src_act_dev, s_evt = encoded_by_u[u_idx]
                if np.dtype(src_act_dev.dtype) != self.far_dtype:
                    s_evt.wait()
                    far_act = src_act_dev.with_queue(queue).astype(self.far_dtype, queue=queue)
                    far_src_by_u[u_idx] = (
                        far_act,
                        cl.enqueue_marker(queue, wait_for=list(getattr(far_act, "events", ())) or None),
                    )
                else:
                    far_src_by_u[u_idx] = (src_act_dev, s_evt)
            src_act_far, s_evt = far_src_by_u[u_idx]
            evt = (
                s_evt
                if evt_last is None
                else cl.enqueue_marker(queue, wait_for=[evt_last, s_evt])
            )
            for lev in range(w.tree.nlevels):
                start, stop = int(level_starts[lev]), int(level_starts[lev + 1])
                if start == stop:
                    continue
                src_lev_start_ibox, mp_view = w.multipole_expansions_view(mpoles, lev)
                cache_key = (lev, s_idx)
                if self.is_homogeneous:
                    pmats_ord, mp_degs, mp_use_rscale = self._p2m_by_order[int(w.level_orders[lev])]
                    pmat, src_d_ord = pmats_ord[s_idx]
                else:
                    pmat = self._p2m_by_lev[lev][s_idx]
                if cache_key not in self._p2m_level_cache:
                    lev_boxes = src_boxes_host[start:stop].astype(np.int32)
                    act_ids = self._box_to_active[lev_boxes].astype(np.int32)
                    dst_ids = (lev_boxes - int(src_lev_start_ibox)).astype(np.int32)
                    if self.is_homogeneous:
                        b_l = float(w.tree.root_extent) * (0.5**lev)
                        rs_l = float(w.level_to_rscale(lev)) if mp_use_rscale else 1.0
                        out_sc_dev = cla.to_device(
                            queue, ((b_l ** (self.dim - src_d_ord)) * ((b_l / rs_l) ** mp_degs)).astype(self.far_dtype)
                        )
                    else:
                        out_sc_dev = None
                    self._p2m_level_cache[cache_key] = (
                        cla.to_device(queue, act_ids),
                        cla.to_device(queue, dst_ids),
                        out_sc_dev,
                    )
                act_ids_dev, dst_ids_dev, out_sc_dev = self._p2m_level_cache[cache_key]
                evt = self._run_parity_matvec(
                    src_act_far, pmat, mp_view, n_boxes=stop - start,
                    src_idx_dev=act_ids_dev, dst_idx_dev=dst_ids_dev,
                    out_scale_dev=out_sc_dev, accumulate=(s_idx > 0), wait_for=[evt],
                )
                mp_view.add_event(evt)
            evt_last = evt

        return mpoles, w._stage_timing(timing_start)

    def eval_direct(self, mode_coefs, *, defer_decode: bool = False):
        """Evaluate near-field List 1 via compressed :math:`\\mathcal{H}_p` CSR and online :math:`u_p`."""
        self._ensure_setup()
        w = self.wrangler
        timing_start = w._start_stage_timing()
        queue = w.queue

        can_reuse = (
            self.config.reuse_encoded_src
            and getattr(w, "_pde_driver_pass_active", False)
            and self._cached_src_act is not None
            and self._cached_src_raw is not None
            and self._cached_src_w0_dev is not None
        )
        f_dev = mode_coefs.with_queue(queue)
        if can_reuse and self.config.verify_reuse_encoded_src and not getattr(w, "_pde_canonical_src_weights", False):
            assert self._cached_src_w0_dev is not None
            diff_max, ref_max = run_verify_canonical_weights(
                queue, self._cached_src_w0_dev, f_dev, self._box_gidx_c_dev,
                self._inv_w_unit_f64_dev, self._act_inv_vol_f64_dev,
                transform=self.config.transform, allocator=self._mem_pool,
            )
            is_narrow = np.dtype(f_dev.dtype) in (np.dtype(np.float32), np.dtype(np.complex64))
            can_reuse = diff_max <= ((1e-5 if is_narrow else 1e-12) * max(ref_max, 1.0) + (1e-6 if is_narrow else 1e-13))

        cached_raw, cached_act = self._cached_src_raw, self._cached_src_act
        self._cached_src_raw = self._cached_src_act = self._cached_src_w0_dev = None
        if can_reuse:
            assert cached_raw is not None and cached_act is not None
            src_raw_dev, src_act_dev = cached_raw, cached_act
            reuse_evts = list(
                dict.fromkeys(
                    (*getattr(src_raw_dev, "events", ()), *getattr(src_act_dev, "events", ()))
                )
            )
            evt = (
                reuse_evts[0]
                if len(reuse_evts) == 1
                else cl.enqueue_marker(queue, wait_for=reuse_evts)
            )
        else:
            src_raw_dev, src_act_dev, evt = self._encode_src_modes(f_dev, is_weighted=False)

        pot = self._alloc_output_zeros()
        pending_list: list[Any] = []
        for k_idx, st in enumerate(self._target_states):
            u_H, evt = self._eval_direct_target(st, src_raw_dev, src_act_dev, pot[k_idx], defer_decode=defer_decode, evt=evt)
            if u_H is not None:
                pending_list.append(u_H)
            pot[k_idx].add_event(evt)

        if src_raw_dev is not src_act_dev:
            del src_raw_dev
        del src_act_dev
        self._mem_pool.free_held()
        self._pending_h_accum = pending_list if defer_decode else None
        return pot, w._stage_timing(timing_start)

    def eval_locals(self, level_start_target_box_nrs, target_boxes, local_exps, *, out_pot: Any = None):
        """Fuse Sumpy local expansions into :math:`\\mathcal{H}_p` and decode once.

        When *out_pot* is provided, accumulates decoded potentials directly into
        *out_pot* in place, avoiding a duplicate ``O(N)`` output buffer.
        """
        self._ensure_setup()
        w = self.wrangler
        timing_start = w._start_stage_timing()
        queue, actx, alloc, plan, tf = w.queue, w._actx, self._mem_pool, self.plan, self.config.transform

        if self._l2p_level_starts_host is None:
            self._l2p_level_starts_host = actx.to_numpy(level_start_target_box_nrs)
            self._l2p_tgt_boxes_host = actx.to_numpy(target_boxes)
        level_starts, tboxes_host = self._l2p_level_starts_host, self._l2p_tgt_boxes_host
        assert tboxes_host is not None

        lev_views = []
        for lev in range(w.tree.nlevels):
            start, stop = int(level_starts[lev]), int(level_starts[lev + 1])
            if start == stop:
                continue
            tgt_lev_start_ibox, loc_view = w.local_expansions_view(local_exps, lev)
            if lev not in self._l2p_box_cache:
                self._l2p_box_cache[lev] = self._build_l2p_level_box_cache(
                    tboxes_host[start:stop], int(tgt_lev_start_ibox), loc_ids_on_device=True
                )
            tgt_pos_dev, loc_ids_dev, tgt_gidx_lv_dev = self._l2p_box_cache[lev]
            if int(tgt_pos_dev.size) > 0:
                lev_views.append((lev, loc_view, tgt_pos_dev, loc_ids_dev, tgt_gidx_lv_dev))

        pending_in = self._pending_h_accum
        self._pending_h_accum = None
        accumulate_pot = out_pot is not None
        pot = out_pot if accumulate_pot else self._alloc_output_zeros()

        for k_idx, st in enumerate(self._target_states):
            u_H = (
                pending_in[k_idx]
                if pending_in is not None
                else cla.zeros(queue, (plan.n_tboxes, self.n_tgt_H), dtype=self.dtype, allocator=alloc)
            )
            u_H_evts = list(getattr(u_H, "events", ()))
            evt = (
                u_H_evts[0]
                if len(u_H_evts) == 1
                else cl.enqueue_marker(queue, wait_for=u_H_evts)
            )
            extra_tail_by_lev = {}

            for lev, loc_view, tgt_pos_dev, loc_ids_dev, tgt_gidx_lv_dev in lev_views:
                info = st.l2p_by_lev[lev]
                n_lv, n_copy = int(tgt_pos_dev.size), int(info["n_copy"])
                wait_loc = [evt, *getattr(loc_view, "events", ())]

                if info["is_direct_add"]:
                    evt = run_direct_add_l2p(
                        queue, loc_view, tgt_pos_dev, loc_ids_dev, info["h_scale_dev"], u_H,
                        n_copy=n_copy, transform=tf, wait_for=wait_loc,
                    )
                else:
                    loc_in = cla.empty(queue, (n_lv, n_copy), dtype=self.far_dtype, allocator=alloc)
                    evt = run_gather_scale_slice(
                        queue, loc_view, loc_ids_dev, info["h_scale_dev"], loc_in,
                        slice_offset=0, n_slice=n_copy, transform=tf, wait_for=wait_loc,
                    )
                    evt = self._run_parity_matvec(
                        loc_in, info["D_pmat"], u_H, n_boxes=n_lv,
                        src_idx_dev=self._get_box_range(n_lv), dst_idx_dev=tgt_pos_dev,
                        accumulate=True, wait_for=[evt],
                    )
                    del loc_in

                tail_pmat, tail_sc_dev = info["tail_oct_pmat"], info["tail_scale_dev"]
                if tail_pmat is not None and tail_sc_dev is not None:
                    n_tail = tail_pmat.n_in
                    tail_in = cla.empty(queue, (n_lv, n_tail), dtype=self.far_dtype, allocator=alloc)
                    evt = run_gather_scale_slice(
                        queue, loc_view, loc_ids_dev, tail_sc_dev, tail_in,
                        slice_offset=int(info["tail_offset"]), n_slice=n_tail,
                        transform=tf, wait_for=[evt, *getattr(loc_view, "events", ())],
                    )
                    extra_tail_by_lev[lev] = (tail_in, tail_pmat, tgt_pos_dev, tgt_gidx_lv_dev)

            decode_wait = [evt, *(getattr(pot[k_idx], "events", ()) if accumulate_pot else ())]
            evt = self._decode_u_H_to_pot(
                u_H, pot[k_idx], accumulate=accumulate_pot,
                extra_tail_by_lev=extra_tail_by_lev or None, wait_for=decode_wait,
            )
            del u_H
            extra_tail_by_lev.clear()
            pot[k_idx].add_event(evt)

        del pending_in
        self._mem_pool.free_held()
        return pot, w._stage_timing(timing_start)

    def _alloc_batch_output_zeros(self, n_rhs: int) -> Any:
        """Allocate zero-initialized ``(n_rhs, ntargets)`` device outputs per target kernel."""
        w = self.wrangler
        queue = w.queue
        ntargets = int(w.tree.ntargets)
        arrs = [
            cla.zeros(queue, (n_rhs, ntargets), dtype=w.dtype)
            for _ in self._target_states
        ]
        return obj_array_1d(arrs)

    def eval_direct_batch(
        self,
        mode_coefs_batch: Any,
        *,
        defer_decode: bool = False,
        rhs_axis: int = 0,
    ) -> tuple[Any, Any]:
        """Evaluate near-field List 1 across ``K`` simultaneous source densities via GEMM.

        Accepts ``mode_coefs_batch`` of shape ``(K, n_pts)`` (``rhs_axis=0``) or
        ``(n_pts, K)`` (``rhs_axis=-1``) and shares Chebyshev encoding,
        particular-solution projection, canonical orbit table loads, and octant
        butterfly decoding across all ``K`` right-hand sides.
        """
        self._ensure_setup()
        w = self.wrangler
        timing_start = w._start_stage_timing()
        queue = w.queue

        f_kn_dev, in_is_dev, is_trailing = self._normalize_batch_rhs_input(
            mode_coefs_batch, rhs_axis=rhs_axis
        )
        n_rhs = int(f_kn_dev.shape[0])

        can_reuse = (
            self.config.reuse_encoded_src
            and getattr(w, "_pde_driver_pass_active", False)
            and self._cached_src_act_batch is not None
            and self._cached_src_raw_batch is not None
            and int(self._cached_src_act_batch.shape[1]) == n_rhs
        )
        c_raw, c_act = self._cached_src_raw_batch, self._cached_src_act_batch
        self._cached_src_raw_batch = self._cached_src_act_batch = None
        if can_reuse:
            assert c_raw is not None and c_act is not None
            src_raw_batch, src_act_batch = c_raw, c_act
            reuse_evts = list(
                dict.fromkeys(
                    (
                        *getattr(src_raw_batch, "events", ()),
                        *getattr(src_act_batch, "events", ()),
                    )
                )
            )
            evt = (
                reuse_evts[0]
                if len(reuse_evts) == 1
                else cl.enqueue_marker(queue, wait_for=reuse_evts)
            )
        else:
            src_raw_batch, src_act_batch, evt = self._encode_src_modes_batch(
                f_kn_dev, is_weighted=False
            )

        pot_kn = self._alloc_batch_output_zeros(n_rhs)
        pending_list: list[Any] = []
        for k_idx, st in enumerate(self._target_states):
            u_H, evt = self._eval_direct_target_batch(
                st,
                src_raw_batch,
                src_act_batch,
                pot_kn[k_idx],
                defer_decode=defer_decode,
                evt=evt,
            )
            if u_H is not None:
                pending_list.append(u_H)
            pot_kn[k_idx].add_event(evt)

        if src_raw_batch is not src_act_batch:
            del src_raw_batch
        del src_act_batch
        self._mem_pool.free_held()
        self._pending_h_accum_batch = pending_list if defer_decode else None

        if is_trailing:
            evt.wait()
            out_arrs = []
            for p_k in pot_kn:
                host_nk = np.ascontiguousarray(p_k.get(queue=queue).T)
                out_arrs.append(cla.to_device(queue, host_nk) if in_is_dev else host_nk)
            pot_out = obj_array_1d(out_arrs)
        elif not in_is_dev:
            evt.wait()
            pot_out = obj_array_1d([p_k.get(queue=queue) for p_k in pot_kn])
        else:
            pot_out = pot_kn
        return pot_out, w._stage_timing(timing_start)

    def form_multipoles_batch(
        self,
        level_start_source_box_nrs: Any,
        source_boxes: Any,
        src_weights_batch: Any,
        *,
        rhs_axis: int = 0,
    ) -> tuple[list[Any], Any]:
        """Form Sumpy multipole expansions across ``K`` simultaneous RHSs via batched P2M."""
        self._ensure_setup()
        w = self.wrangler
        timing_start = w._start_stage_timing()
        queue, actx = w.queue, w._actx

        if self._p2m_level_starts_host is None:
            self._p2m_level_starts_host = actx.to_numpy(level_start_source_box_nrs)
            self._p2m_src_boxes_host = actx.to_numpy(source_boxes)
        level_starts, src_boxes_host = (
            self._p2m_level_starts_host,
            self._p2m_src_boxes_host,
        )
        assert src_boxes_host is not None

        # Normalize list of source-weight fields (one (K, N) array per source strength).
        if (
            isinstance(src_weights_batch, np.ndarray)
            and src_weights_batch.dtype == object
        ) or isinstance(src_weights_batch, (list, tuple)):
            field_list = list(src_weights_batch)
        else:
            field_list = [src_weights_batch]

        self._cached_src_raw_batch = self._cached_src_act_batch = None
        encoded_by_u: dict[int, tuple[cla.Array, cla.Array, cl.Event]] = {}
        n_rhs = 0
        for u_idx in dict.fromkeys(self._strength_usage):
            src_wu_kn, _, _ = self._normalize_batch_rhs_input(
                field_list[u_idx], rhs_axis=rhs_axis
            )
            n_rhs = int(src_wu_kn.shape[0])
            s_raw, s_act, s_evt = self._encode_src_modes_batch(
                src_wu_kn, is_weighted=True
            )
            encoded_by_u[u_idx] = (s_raw, s_act, s_evt)
            if (
                len(self._parsed_srcs) == 1
                and self.config.reuse_encoded_src
                and getattr(w, "_pde_driver_pass_active", False)
            ):
                s_raw.add_event(s_evt)
                s_act.add_event(s_evt)
                self._cached_src_raw_batch, self._cached_src_act_batch = s_raw, s_act

        mpoles_list = [w.multipole_expansion_zeros(actx) for _ in range(n_rhs)]
        if n_rhs == 0:
            return mpoles_list, w._stage_timing(timing_start)

        evt_last: cl.Event | None = None
        for s_idx, u_idx in enumerate(self._strength_usage):
            _, src_act_batch, s_evt = encoded_by_u[u_idx]
            if np.dtype(src_act_batch.dtype) != self.far_dtype:
                s_evt.wait()
                src_act_far = src_act_batch.with_queue(queue).astype(
                    self.far_dtype, queue=queue
                )
                s_evt = cl.enqueue_marker(
                    queue, wait_for=list(getattr(src_act_far, "events", ())) or None
                )
            else:
                src_act_far = src_act_batch
            evt = (
                s_evt
                if evt_last is None
                else cl.enqueue_marker(queue, wait_for=[evt_last, s_evt])
            )
            n_act_tot = self.plan.n_active_boxes * n_rhs
            for lev in range(w.tree.nlevels):
                start, stop = int(level_starts[lev]), int(level_starts[lev + 1])
                if start == stop:
                    continue
                n_lv = stop - start
                src_lev_start_ibox, _ = w.multipole_expansions_view(mpoles_list[0], lev)
                cache_key = (lev, s_idx)
                if self.is_homogeneous:
                    pmats_ord, mp_degs, mp_use_rscale = self._p2m_by_order[
                        int(w.level_orders[lev])
                    ]
                    pmat, src_d_ord = pmats_ord[s_idx]
                else:
                    pmat = self._p2m_by_lev[lev][s_idx]
                if cache_key not in self._p2m_level_cache:
                    lev_boxes = src_boxes_host[start:stop].astype(np.int32)
                    act_ids = self._box_to_active[lev_boxes].astype(np.int32)
                    dst_ids = (lev_boxes - int(src_lev_start_ibox)).astype(np.int32)
                    if self.is_homogeneous:
                        b_l = float(w.tree.root_extent) * (0.5**lev)
                        rs_l = float(w.level_to_rscale(lev)) if mp_use_rscale else 1.0
                        out_sc_dev = cla.to_device(
                            queue,
                            (
                                (b_l ** (self.dim - src_d_ord))
                                * ((b_l / rs_l) ** mp_degs)
                            ).astype(self.far_dtype),
                        )
                    else:
                        out_sc_dev = None
                    self._p2m_level_cache[cache_key] = (
                        cla.to_device(queue, act_ids),
                        cla.to_device(queue, dst_ids),
                        out_sc_dev,
                    )
                act_ids_dev, dst_ids_dev, out_sc_dev = self._p2m_level_cache[cache_key]
                n_lv_k = n_lv * n_rhs
                mp_batch_dev = cla.empty(
                    queue, (n_lv, n_rhs, pmat.n_out), dtype=self.far_dtype, allocator=self._mem_pool
                )
                evt = self._run_parity_matvec(
                    src_act_far.reshape(n_act_tot, self.n_src),
                    pmat,
                    mp_batch_dev.reshape(n_lv_k, pmat.n_out),
                    n_boxes=n_lv_k,
                    src_idx_dev=self._get_batch_box_indices(act_ids_dev, n_lv, n_rhs),
                    dst_idx_dev=self._get_box_range(n_lv_k),
                    out_scale_dev=out_sc_dev,
                    accumulate=False,
                    wait_for=[evt],
                )
                evt.wait()
                mp_batch_h = mp_batch_dev.get(queue=queue)
                dst_ids_h = dst_ids_dev.get(queue=queue)
                del mp_batch_dev
                for k_i in range(n_rhs):
                    _, mp_view = w.multipole_expansions_view(mpoles_list[k_i], lev)
                    mp_h = mp_view.get(queue=queue)
                    if s_idx > 0:
                        mp_h[dst_ids_h] += mp_batch_h[:, k_i, :]
                    else:
                        mp_h[dst_ids_h] = mp_batch_h[:, k_i, :]
                    mp_view.set(np.ascontiguousarray(mp_h), queue=queue)
                evt = cl.enqueue_marker(queue)
            evt_last = evt

        return mpoles_list, w._stage_timing(timing_start)

    def eval_locals_batch(
        self,
        level_start_target_box_nrs: Any,
        target_boxes: Any,
        local_exps_list: Sequence[Any],
        *,
        out_pot_batch: Any = None,
    ) -> tuple[Any, Any]:
        """Fuse batched Sumpy local expansions into :math:`\\mathcal{H}_p` and decode once."""
        self._ensure_setup()
        w = self.wrangler
        timing_start = w._start_stage_timing()
        queue, actx, alloc, plan, tf = (
            w.queue,
            w._actx,
            self._mem_pool,
            self.plan,
            self.config.transform,
        )
        n_rhs = len(local_exps_list)

        if self._l2p_level_starts_host is None:
            self._l2p_level_starts_host = actx.to_numpy(level_start_target_box_nrs)
            self._l2p_tgt_boxes_host = actx.to_numpy(target_boxes)
        level_starts, tboxes_host = (
            self._l2p_level_starts_host,
            self._l2p_tgt_boxes_host,
        )
        assert tboxes_host is not None

        lev_views = []
        for lev in range(w.tree.nlevels):
            start, stop = int(level_starts[lev]), int(level_starts[lev + 1])
            if start == stop:
                continue
            tgt_lev_start_ibox, _loc0 = w.local_expansions_view(local_exps_list[0], lev)
            if lev not in self._l2p_box_cache:
                self._l2p_box_cache[lev] = self._build_l2p_level_box_cache(
                    tboxes_host[start:stop],
                    int(tgt_lev_start_ibox),
                    loc_ids_on_device=True,
                )
            tgt_pos_dev, loc_ids_dev, tgt_gidx_lv_dev = self._l2p_box_cache[lev]
            if int(tgt_pos_dev.size) > 0:
                stacked_h = np.stack(
                    [
                        w.local_expansions_view(le, lev)[1].get(queue=queue)
                        for le in local_exps_list
                    ],
                    axis=0,
                )
                loc_stacked_dev = cla.to_device(
                    queue, np.ascontiguousarray(stacked_h), allocator=alloc
                )
                lev_views.append(
                    (lev, loc_stacked_dev, tgt_pos_dev, loc_ids_dev, tgt_gidx_lv_dev)
                )

        pending_in = self._pending_h_accum_batch
        self._pending_h_accum_batch = None
        accumulate_pot = out_pot_batch is not None
        pot_kn = (
            out_pot_batch if accumulate_pot else self._alloc_batch_output_zeros(n_rhs)
        )

        n_tot = plan.n_tboxes * n_rhs
        for k_idx, st in enumerate(self._target_states):
            u_H = (
                pending_in[k_idx]
                if pending_in is not None
                else cla.zeros(
                    queue,
                    (plan.n_tboxes, n_rhs, self.n_tgt_H),
                    dtype=self.dtype,
                    allocator=alloc,
                )
            )
            u_H_evts = list(getattr(u_H, "events", ()))
            evt = (
                u_H_evts[0]
                if len(u_H_evts) == 1
                else cl.enqueue_marker(queue, wait_for=u_H_evts)
            )
            extra_tail_by_lev: dict[
                int,
                tuple[cla.Array, _ParitySparseMatrixDev, cla.Array, cla.Array | None],
            ] = {}

            for lev, loc_stacked_dev, tgt_pos_dev, loc_ids_dev, tgt_gidx_lv_dev in lev_views:
                info = st.l2p_by_lev[lev]
                n_lv, n_copy = int(tgt_pos_dev.size), int(info["n_copy"])
                n_lv_k = n_lv * n_rhs
                wait_loc = [evt, *getattr(loc_stacked_dev, "events", ())]

                if info["is_direct_add"]:
                    evt = run_direct_add_l2p_batch(
                        queue,
                        loc_stacked_dev,
                        tgt_pos_dev,
                        loc_ids_dev,
                        info["h_scale_dev"],
                        u_H,
                        n_copy=n_copy,
                        transform=tf,
                        wait_for=wait_loc,
                    )
                else:
                    loc_in = cla.empty(
                        queue,
                        (n_lv, n_rhs, n_copy),
                        dtype=self.far_dtype,
                        allocator=alloc,
                    )
                    evt = run_gather_scale_slice_batch(
                        queue,
                        loc_stacked_dev,
                        loc_ids_dev,
                        info["h_scale_dev"],
                        loc_in,
                        slice_offset=0,
                        n_slice=n_copy,
                        transform=tf,
                        wait_for=wait_loc,
                    )
                    evt = self._run_parity_matvec(
                        loc_in.reshape(n_lv_k, n_copy),
                        info["D_pmat"],
                        u_H.reshape(n_tot, self.n_tgt_H),
                        n_boxes=n_lv_k,
                        src_idx_dev=self._get_box_range(n_lv_k),
                        dst_idx_dev=self._get_batch_box_indices(
                            tgt_pos_dev, n_lv, n_rhs
                        ),
                        accumulate=True,
                        wait_for=[evt],
                    )
                    del loc_in

                tail_pmat, tail_sc_dev = info["tail_oct_pmat"], info["tail_scale_dev"]
                if tail_pmat is not None and tail_sc_dev is not None:
                    n_tail = tail_pmat.n_in
                    tail_in = cla.empty(
                        queue,
                        (n_lv, n_rhs, n_tail),
                        dtype=self.far_dtype,
                        allocator=alloc,
                    )
                    evt = run_gather_scale_slice_batch(
                        queue,
                        loc_stacked_dev,
                        loc_ids_dev,
                        tail_sc_dev,
                        tail_in,
                        slice_offset=int(info["tail_offset"]),
                        n_slice=n_tail,
                        transform=tf,
                        wait_for=[evt, *getattr(loc_stacked_dev, "events", ())],
                    )
                    extra_tail_by_lev[lev] = (
                        tail_in,
                        tail_pmat,
                        tgt_pos_dev,
                        tgt_gidx_lv_dev,
                    )

            decode_wait = [
                evt,
                *(getattr(pot_kn[k_idx], "events", ()) if accumulate_pot else ()),
            ]
            evt = self._decode_u_H_to_pot_batch(
                u_H,
                pot_kn[k_idx],
                accumulate=accumulate_pot,
                extra_tail_by_lev=extra_tail_by_lev or None,
                wait_for=decode_wait,
            )
            del u_H
            extra_tail_by_lev.clear()
            pot_kn[k_idx].add_event(evt)

        lev_views.clear()
        del pending_in
        self._mem_pool.free_held()
        return pot_kn, w._stage_timing(timing_start)


class FMMLibPDEConformingEngine(BasePDEConformingEngine):
    """Self-contained leaf-stage accelerator attached to an
    :class:`~volumential.fmm.fmmlib.FPNDFMMLibExpansionWrangler`.

    Supports 2D and 3D Laplace and Helmholtz volume potentials, including
    scalar potentials and ``AxisTargetDerivative`` (``ifgrad=True``) targets,
    while keeping all expansion arrays in FMMLib's native host NumPy format.
    """

    def __init__(self, wrangler: Any, config: PDEConformingConfig) -> None:
        """Initialize the FMMLib PDE-conforming engine."""
        super().__init__(wrangler, config)
        self._p2m_setup_done = False
        self._l2p_setup_done = False
        self._cached_p2m_f_host: np.ndarray | None = None
        self._cached_src_raw_im: cla.Array | None = None
        self._cached_src_act_im: cla.Array | None = None
        self._pending_h_accum_im: list[cla.Array | None] | None = None
        self._oct_meta_expn: _OctantButterflyMeta | None = None

    def clear_transient_state(self) -> None:
        """Drop any cached per-pass buffers (safe to call in ``finally`` blocks)."""
        super().clear_transient_state()
        self._cached_p2m_f_host = None
        self._cached_src_raw_im = None
        self._cached_src_act_im = None
        self._pending_h_accum_im = None

    @staticmethod
    def check_compatibility(wrangler: Any) -> tuple[bool, str]:
        """Return ``(is_compatible, reason)`` for an FMMLib *wrangler*."""
        if getattr(wrangler, "use_dipoles", False):
            return False, "dipole sources (DirectionalSourceDerivative) are not supported"
        if wrangler.tree_indep.eqn_letter not in ("l", "h"):
            return False, f"unsupported eqn_letter={wrangler.tree_indep.eqn_letter!r}"

        def _fmmlib_filter(pk: _ParsedPDEKernel) -> str | None:
            if pk.src_deriv_order != 0:
                return f"source derivatives not supported in FMMLib PDE-conforming ({pk.kernel!r})"
            if pk.tgt_deriv_order > 1:
                return f"higher-order target derivatives not supported ({pk.kernel!r})"
            return None

        host_tree = wrangler.tree
        ok, reason, _ = BasePDEConformingEngine._check_common_compatibility(
            wrangler,
            device_tree=wrangler.device_tree,
            root_extent=float(host_tree.root_extent),
            dim=int(wrangler.dim),
            counts=np.asarray(host_tree.box_target_counts_nonchild),
            box_levels=np.asarray(host_tree.box_levels),
            target_filter=_fmmlib_filter,
            check_custom_table_extent=True,
        )
        return ok, reason

    def _probe_sumpy_e2p(
        self, loc_exp: Any, base_knl: Any, pts_c_unit: np.ndarray, b_ext: float, rscale: float
    ) -> np.ndarray:
        """Probe Sumpy's ``LinearPDEConformingVolumeTaylorLocalExpansion`` basis."""
        probe_dt = np.complex128 if base_knl.is_complex_valued else np.float64
        return self._probe_sumpy_e2p_basis(
            SumpyPyOpenCLArrayContext(self.wrangler.queue),
            loc_exp,
            base_knl,
            pts_c_unit,
            b_ext,
            rscale,
            dim=int(self.wrangler.dim),
            probe_dtype=probe_dt,
            out_dtype=np.dtype(probe_dt),
        )

    def _probe_fmmlib_formmp(
        self, pts_c_unit: np.ndarray, w_c_unit: np.ndarray, V_src: np.ndarray,
        b_ext: float, rscale: float, nterms: int,
    ) -> np.ndarray:
        """Probe FMMLib ``formmp`` on the *V_src* modal columns at extent *b_ext*."""
        w = self.wrangler
        formmp = w.tree_indep.get_routine("%ddformmp")
        n_mp = int(np.prod(w.expansion_shape(int(nterms))))
        n_src = V_src.shape[1]
        pts_scaled = np.asfortranarray(b_ext * pts_c_unit, dtype=np.float64)
        center = np.zeros(int(w.dim), dtype=np.float64)
        charges = np.ascontiguousarray((b_ext ** int(w.dim)) * w_c_unit[:, None] * V_src, dtype=np.complex128)
        mat = np.empty((n_mp, n_src), dtype=np.complex128)
        for col in range(n_src):
            ier, mpole = formmp(
                rscale=float(rscale), source=pts_scaled, center=center,
                charge=np.ascontiguousarray(charges[:, col], dtype=np.complex128),
                nterms=int(nterms), **w.kernel_kwargs,
            )
            if np.any(np.asarray(ier) != 0):
                raise RuntimeError(f"FMMLib formmp probe failed with ier={ier!r}")
            mat[:, col] = np.asarray(mpole, dtype=np.complex128).T.ravel()
        return mat

    def _probe_fmmlib_taeval(
        self, pts_c_unit: np.ndarray, b_ext: float, rscale: float, nterms: int
    ) -> list[np.ndarray]:
        """Probe FMMLib ``taeval`` across all local-expansion basis entries for all outputs."""
        w = self.wrangler
        taeval = w.tree_indep.get_expn_eval_routine("ta")
        expn_shape = w.expansion_shape(int(nterms))
        n_loc = int(np.prod(expn_shape))
        pts_scaled = np.asfortranarray(b_ext * pts_c_unit, dtype=np.float64)
        center = np.zeros(int(w.dim), dtype=np.float64)
        mats = [np.zeros((pts_c_unit.shape[1], n_loc), dtype=np.complex128) for _ in w.outputs]
        unit = np.zeros(expn_shape, dtype=np.complex128)
        for j in range(n_loc):
            unit.flat[j] = 1.0
            pot, grad = taeval(
                rscale=float(rscale), center=center, expn=np.asfortranarray(unit.T),
                ztarg=pts_scaled, **w.kernel_kwargs,
            )
            for k_idx, axes in enumerate(w.outputs):
                mats[k_idx][:, j] = grad[axes[0]] if axes else pot
            unit.flat[j] = 0.0
        return mats

    def _verify_laplace_p2m_scaling(
        self, M_unit: np.ndarray, mp_degs: np.ndarray, pts_c_unit: np.ndarray,
        w_c_unit: np.ndarray, V_src: np.ndarray, b_ext: float, rscale: float, nterms: int,
    ) -> np.ndarray | None:
        """Detect exact Laplace ``rscale`` exponent (+1 or -1) and verify on one test vector."""
        w, dim = self.wrangler, int(self.wrangler.dim)
        c_test = np.random.default_rng(20260401).standard_normal(V_src.shape[1])
        ier, mp_ref = w.tree_indep.get_routine("%ddformmp")(
            rscale=float(rscale),
            source=np.asfortranarray(b_ext * pts_c_unit, dtype=np.float64),
            center=np.zeros(dim, dtype=np.float64),
            charge=np.ascontiguousarray((b_ext**dim) * w_c_unit * (V_src @ c_test), dtype=np.complex128),
            nterms=int(nterms),
            **w.kernel_kwargs,
        )
        if np.any(np.asarray(ier) != 0):
            return None
        ref_vec = np.asarray(mp_ref, dtype=np.complex128).T.ravel()
        ref_norm = max(float(np.linalg.norm(ref_vec)), 1e-30)
        base_vec = M_unit @ c_test
        for rs_sign in (-1.0, 1.0):
            out_sc = ((b_ext**dim) * ((b_ext * (rscale**rs_sign)) ** mp_degs)).astype(np.complex128)
            if float(np.linalg.norm(out_sc * base_vec - ref_vec)) / ref_norm < 1e-11:
                return out_sc
        return None

    def _verify_laplace_l2p_scaling(
        self, V_unit_by_k: list[np.ndarray], loc_degs: np.ndarray, pts_c_unit: np.ndarray,
        b_ext: float, rscale: float, nterms: int, tgt_deriv_orders: list[int],
    ) -> list[np.ndarray] | None:
        """Detect exact Laplace ``taeval`` scaling across all outputs via one test expansion."""
        w = self.wrangler
        expn_shape = w.expansion_shape(int(nterms))
        rng = np.random.default_rng(20260402)
        n_loc = int(np.prod(expn_shape))
        expn_vec = (rng.standard_normal(n_loc) + 1j * rng.standard_normal(n_loc)).astype(np.complex128)
        pot, grad = w.tree_indep.get_expn_eval_routine("ta")(
            rscale=float(rscale),
            center=np.zeros(int(w.dim), dtype=np.float64),
            expn=np.asfortranarray(expn_vec.reshape(expn_shape).T),
            ztarg=np.asfortranarray(b_ext * pts_c_unit, dtype=np.float64),
            **w.kernel_kwargs,
        )
        ref_list = [np.asarray(grad[axes[0]] if axes else pot, dtype=np.complex128) for axes in w.outputs]
        for rs_sign in (-1.0, 1.0):
            scales: list[np.ndarray] = []
            for V_u, ref_v, t_ord in zip(V_unit_by_k, ref_list, tgt_deriv_orders, strict=True):
                sc = ((b_ext ** (-t_ord)) * ((b_ext * (rscale**rs_sign)) ** loc_degs)).astype(np.complex128)
                if float(np.linalg.norm(V_u @ (sc * expn_vec) - ref_v)) / max(float(np.linalg.norm(ref_v)), 1e-30) >= 1e-11:
                    break
                scales.append(sc)
            else:
                return scales
        return None

    def _ensure_setup(self) -> None:
        if self._setup_done:
            return
        w, queue, host_tree, host_trav = self.wrangler, self.wrangler.queue, self.wrangler.tree, self.wrangler.traversal
        trav_tboxes_host, trav_nstarts_host, trav_nlists_host, nlists_dev = (
            _resolve_list1_traversal_arrays(
                host_trav, host_tree, queue, self.config.traversal_mode
            )
        )

        def _probe_basis(
            loc_H: Any, base_knl: Any, pts_c_unit: np.ndarray, _deg_H: int, _n_tgt_H: int, b_l: float | None, lv: int | None
        ) -> np.ndarray:
            ext = 1.0 if (lv is None or b_l is None) else b_l
            return self._probe_sumpy_e2p(loc_H, base_knl, pts_c_unit, ext, ext)

        self._expn_dtype = np.dtype(w.tree_indep.dtype)
        self._is_real_pde = w.tree_indep.eqn_letter == "l"
        common = self._setup_common(
            device_tree=w.device_tree,
            root_extent=float(host_tree.root_extent),
            nsources=int(host_tree.nsources),
            dim=int(w.dim),
            dtype=np.dtype(np.float64) if self._is_real_pde else self._expn_dtype,
            inv_scale_factor=1.0 / float(w.get_scale_factor()),
            raw_counts=np.asarray(host_tree.box_target_counts_nonchild, dtype=np.int32),
            box_centers_host=np.asarray(host_tree.box_centers, dtype=np.float64),
            box_levels_host=np.asarray(host_tree.box_levels, dtype=np.int32),
            box_starts_tgt_host=np.asarray(host_tree.box_target_starts, dtype=np.int64),
            box_starts_src_host=np.asarray(host_tree.box_source_starts, dtype=np.int64),
            trav_tboxes_host=trav_tboxes_host,
            trav_nstarts_host=trav_nstarts_host,
            trav_nlists_host=trav_nlists_host,
            nlists_dev=nlists_dev,
            probe_conforming_basis=_probe_basis,
            engine_name="FMMLibPDEConformingEngine",
        )
        self._pts_c_unit, self._w_c_unit, self._V_src = common["pts_c_unit"], common["w_c_unit"], common["V_src"]
        self._V_H_base_unit, self._P_H_base_unit = common["V_H_base_unit"], common["P_H_base_unit"]
        self._V_H_base_by_lev, self._P_H_base_by_lev = common["V_H_base_by_lev"], common["P_H_base_by_lev"]
        self._p2m_by_lev: dict[int, tuple[_ParitySparseMatrixDev, cla.Array | None]] = {}
        self._p2m_level_cache: dict[int, tuple[cla.Array, np.ndarray]] = {}
        self._l2p_box_cache: dict[int, tuple[cla.Array, np.ndarray, cla.Array | None]] = {}
        self._setup_done = True

    def _ensure_p2m_setup(self) -> None:
        """Lazily probe FMMLib ``formmp`` matrices on first P2M call."""
        self._ensure_setup()
        if self._p2m_setup_done:
            return
        w, queue, dtype = self.wrangler, self.wrangler.queue, self._expn_dtype
        unit_cache: dict[int, tuple[np.ndarray, _ParitySparseMatrixDev, np.ndarray]] = {}
        for lv in self._active_src_levels:
            ord_lv = int(w.level_orders[lv])
            b_l, rs_l = float(w.tree.root_extent) * (0.5**lv), float(w.level_to_rscale(lv))
            if self.is_homogeneous:
                if ord_lv not in unit_cache:
                    m_u = self._probe_fmmlib_formmp(self._pts_c_unit, self._w_c_unit, self._V_src, 1.0, 1.0, ord_lv)
                    unit_cache[ord_lv] = (
                        m_u,
                        _pack_parity_matrix(queue, m_u.astype(dtype)),
                        _fmmlib_expansion_degrees(self.dim, w.tree_indep.eqn_letter, ord_lv),
                    )
                m_u, pmat_u, mp_degs = unit_cache[ord_lv]
                out_sc = self._verify_laplace_p2m_scaling(
                    m_u, mp_degs, self._pts_c_unit, self._w_c_unit, self._V_src, b_l, rs_l, ord_lv
                )
                if out_sc is not None:
                    self._p2m_by_lev[lv] = (pmat_u, cla.to_device(queue, out_sc.astype(dtype)))
                    continue
            m_lv = self._probe_fmmlib_formmp(self._pts_c_unit, self._w_c_unit, self._V_src, b_l, rs_l, ord_lv)
            self._p2m_by_lev[lv] = (_pack_parity_matrix(queue, m_lv.astype(dtype)), None)
        self._p2m_setup_done = True

    def _ensure_l2p_setup(self) -> None:
        """Lazily probe FMMLib ``taeval`` matrices on first L2P call."""
        self._ensure_setup()
        if self._l2p_setup_done:
            return
        w, cfg, queue, dtype = self.wrangler, self.config, self.wrangler.queue, self._expn_dtype
        tgt_deriv_orders = [pk.tgt_deriv_order for pk in self._parsed_tgts]
        unit_probe: dict[int, tuple[list[np.ndarray], np.ndarray]] = {}
        l2p_mats_by_lev: dict[int, tuple[list[np.ndarray], list[np.ndarray] | None]] = {}
        for lv in self._active_tgt_levels:
            ord_lv = int(w.level_orders[lv])
            b_l, rs_l = float(w.tree.root_extent) * (0.5**lv), float(w.level_to_rscale(lv))
            if self.is_homogeneous:
                if ord_lv not in unit_probe:
                    unit_probe[ord_lv] = (
                        self._probe_fmmlib_taeval(self._pts_c_unit, 1.0, 1.0, ord_lv),
                        _fmmlib_expansion_degrees(self.dim, w.tree_indep.eqn_letter, ord_lv),
                    )
                v_u, loc_degs = unit_probe[ord_lv]
                scales = self._verify_laplace_l2p_scaling(v_u, loc_degs, self._pts_c_unit, b_l, rs_l, ord_lv, tgt_deriv_orders)
                if scales is not None:
                    l2p_mats_by_lev[lv] = (v_u, scales)
                    continue
            l2p_mats_by_lev[lv] = (self._probe_fmmlib_taeval(self._pts_c_unit, b_l, rs_l, ord_lv), None)

        unit_pmat_cache: dict[tuple[int, int], tuple[_ParitySparseMatrixDev, _ParitySparseMatrixDev | None]] = {}
        for k_idx, st in enumerate(self._target_states):
            l2p_by_lev: dict[int, dict[str, Any]] = {}
            for lv in self._active_tgt_levels:
                ord_lv = int(w.level_orders[lv])
                v_list, scales_list = l2p_mats_by_lev[lv]
                v_loc_k = v_list[k_idx]
                use_uc = scales_list is not None and self.is_homogeneous
                p_h = self._P_H_base_unit if self.is_homogeneous else self._P_H_base_by_lev[lv]
                v_h = self._V_H_base_unit if self.is_homogeneous else self._V_H_base_by_lev[lv]
                assert p_h is not None and v_h is not None

                if use_uc and (k_idx, ord_lv) in unit_pmat_cache:
                    d_pmat, tail_oct_pmat = unit_pmat_cache[(k_idx, ord_lv)]
                else:
                    d_k = _sparsify_projected_matrix(
                        (p_h @ v_loc_k).astype(dtype, copy=False),
                        v_h,
                        self._w_c_unit,
                        tol=1e-15,
                    )
                    d_pmat = _pack_parity_matrix(queue, d_k, tol=0.0)
                    tail_oct_pmat = None
                    if not cfg.truncate_l2p:
                        m_rem = v_loc_k - v_h @ d_k
                        max_v = max(float(np.max(np.abs(v_loc_k))) if v_loc_k.size else 1.0, 1.0)
                        if m_rem.size and float(np.max(np.abs(m_rem))) > 1e-14 * max_v:
                            m_rem_oct = _fold_general_to_octant_matrix(m_rem, self._oct_meta)
                            tail_oct_pmat = _pack_parity_matrix(
                                queue, m_rem_oct.astype(dtype), tol=0.0, n_par_blocks=self._oct_meta.n_par
                            )
                    if use_uc:
                        unit_pmat_cache[(k_idx, ord_lv)] = (d_pmat, tail_oct_pmat)

                l2p_by_lev[lv] = {
                    "n_loc": int(v_loc_k.shape[1]),
                    "in_scale_dev": cla.to_device(queue, scales_list[k_idx].astype(dtype)) if scales_list is not None else None,
                    "D_pmat": d_pmat,
                    "tail_oct_pmat": tail_oct_pmat,
                }
            st.l2p_by_lev = l2p_by_lev
        self._l2p_setup_done = True

    def _to_device_1d(self, ary: Any) -> cla.Array:
        queue = self.wrangler.queue
        if isinstance(ary, cla.Array):
            dev = ary.with_queue(queue)
            return dev if dev.dtype == self.dtype else dev.astype(self.dtype, queue=queue)
        return cla.to_device(queue, np.ascontiguousarray(ary, dtype=self.dtype))

    def _split_input_to_device_1d(self, ary: Any) -> tuple[cla.Array, cla.Array | None]:
        """Convert *ary* into ``(re_dev, im_dev)`` matching ``self.dtype``."""
        queue = self.wrangler.queue
        if not self._is_real_pde:
            return self._to_device_1d(ary), None
        is_dev = isinstance(ary, cla.Array)
        if is_dev and not np.issubdtype(ary.dtype, np.complexfloating):
            return self._to_device_1d(ary), None
        ary_np = ary.get(queue=queue) if is_dev else np.asarray(ary)
        if not np.iscomplexobj(ary_np):
            return cla.to_device(queue, np.ascontiguousarray(ary_np, dtype=self.dtype)), None
        re_dev = cla.to_device(queue, np.ascontiguousarray(ary_np.real, dtype=self.dtype))
        im_dev = (
            cla.to_device(queue, np.ascontiguousarray(ary_np.imag, dtype=self.dtype))
            if bool(np.any(ary_np.imag != 0))
            else None
        )
        return re_dev, im_dev

    def _clear_cached_src(self) -> None:
        self._cached_src_raw = self._cached_src_act = None
        self._cached_src_raw_im = self._cached_src_act_im = None
        self._cached_p2m_f_host = None

    def form_multipoles(
        self, level_start_source_box_nrs: Any, source_boxes: Any, src_weights: Any
    ) -> tuple[np.ndarray, SumpyTimingFuture]:
        """Form FMMLib multipole expansions via Chebyshev modal P2M."""
        self._ensure_p2m_setup()
        w, queue, alloc = self.wrangler, self.wrangler.queue, self._mem_pool
        t0 = cl.enqueue_marker(queue)
        mpoles = w.multipole_expansion_zeros()
        if self.plan.n_active_boxes == 0:
            return mpoles, SumpyTimingFuture(queue, [], markers=(t0, cl.enqueue_marker(queue)))

        (src_w0_raw,) = src_weights
        src_w0_re, src_w0_im = self._split_input_to_device_1d(src_w0_raw)
        src_raw_dev, src_act_dev, evt = self._encode_src_modes(src_w0_re, is_weighted=True)
        src_raw_im_dev = src_act_im_dev = None
        if src_w0_im is not None:
            src_raw_im_dev, src_act_im_dev, evt_im = self._encode_src_modes(src_w0_im, is_weighted=True)
            evt = cl.enqueue_marker(queue, wait_for=[evt, evt_im])

        self._clear_cached_src()
        if self.config.reuse_encoded_src and getattr(w, "_pde_driver_pass_active", False):
            for arr in (src_raw_dev, src_act_dev, src_raw_im_dev, src_act_im_dev):
                if arr is not None:
                    arr.add_event(evt)
            self._cached_src_raw, self._cached_src_act = src_raw_dev, src_act_dev
            self._cached_src_raw_im, self._cached_src_act_im = src_raw_im_dev, src_act_im_dev
            if self.config.verify_reuse_encoded_src:
                w0_h = src_w0_raw.get(queue=queue) if isinstance(src_w0_raw, cla.Array) else np.asarray(src_w0_raw)
                self._cached_p2m_f_host = (w0_h * self._inv_w_tree_host).astype(self._expn_dtype, copy=False)

        if self.dtype != self._expn_dtype:
            evt.wait()
            src_act_h = src_act_dev.get(queue=queue)
            src_act_c = (
                (src_act_h + 1j * src_act_im_dev.get(queue=queue)).astype(self._expn_dtype, copy=False)
                if src_act_im_dev is not None
                else np.ascontiguousarray(src_act_h, dtype=self._expn_dtype)
            )
            src_act_p2m_dev = cla.to_device(queue, src_act_c)
        else:
            src_act_p2m_dev = src_act_dev

        level_starts, src_boxes_host = np.asarray(level_start_source_box_nrs), np.asarray(source_boxes)
        for lev in range(w.tree.nlevels):
            start, stop = int(level_starts[lev]), int(level_starts[lev + 1])
            if start == stop:
                continue
            src_lev_start_ibox, mp_view = w.multipole_expansions_view(mpoles, lev)
            if lev not in self._p2m_level_cache:
                lev_boxes = src_boxes_host[start:stop].astype(np.int32)
                act_ids = self._box_to_active[lev_boxes].astype(np.int32)
                valid = act_ids >= 0
                self._p2m_level_cache[lev] = (
                    cla.to_device(queue, np.ascontiguousarray(act_ids[valid])),
                    (lev_boxes[valid] - int(src_lev_start_ibox)).astype(np.int32),
                )
            act_ids_dev, dst_ids_host = self._p2m_level_cache[lev]
            n_lv = int(dst_ids_host.size)
            if n_lv == 0:
                continue
            pmat, out_sc_dev = self._p2m_by_lev[lev]
            mp_lev_dev = cla.empty(queue, (n_lv, pmat.n_out), dtype=self._expn_dtype, allocator=alloc)
            evt = self._run_parity_matvec(
                src_act_p2m_dev, pmat, mp_lev_dev, n_boxes=n_lv,
                src_idx_dev=act_ids_dev, dst_idx_dev=self._get_box_range(n_lv),
                out_scale_dev=out_sc_dev, accumulate=False, wait_for=[evt],
            )
            mp_lev_dev.add_event(evt)
            mp_view[dst_ids_host] = mp_lev_dev.get(queue=queue).reshape(n_lv, *w.expansion_shape(int(w.level_orders[lev])))
            del mp_lev_dev

        if src_act_p2m_dev is not src_act_dev:
            del src_act_p2m_dev
        return mpoles, SumpyTimingFuture(queue, [], markers=(t0, cl.enqueue_marker(queue, wait_for=[evt])))

    def eval_direct(self, mode_coefs: Any, *, defer_decode: bool = False) -> tuple[Any, SumpyTimingFuture]:
        """Evaluate near-field List 1 via compressed :math:`\\mathcal{H}_p` CSR and online :math:`u_p`."""
        self._ensure_setup()
        w, queue, alloc = self.wrangler, self.wrangler.queue, self._mem_pool
        t0 = cl.enqueue_marker(queue)

        if self.plan.n_tboxes == 0:
            self._pending_h_accum = self._pending_h_accum_im = None
            return w.output_zeros(), SumpyTimingFuture(queue, [], markers=(t0, cl.enqueue_marker(queue)))

        can_reuse = (
            self.config.reuse_encoded_src
            and getattr(w, "_pde_driver_pass_active", False)
            and self._cached_src_act is not None
            and self._cached_src_raw is not None
        )
        if can_reuse and self.config.verify_reuse_encoded_src and not getattr(w, "_pde_canonical_src_weights", False):
            if self._cached_p2m_f_host is None:
                can_reuse = False
            else:
                mc_h = (
                    mode_coefs.get(queue=queue).astype(self._expn_dtype, copy=False)
                    if isinstance(mode_coefs, cla.Array)
                    else np.asarray(mode_coefs, dtype=self._expn_dtype)
                )
                active_mask = self._inv_w_tree_host != 0
                can_reuse = mc_h.shape == self._cached_p2m_f_host.shape and bool(
                    np.allclose(mc_h[active_mask], self._cached_p2m_f_host[active_mask], rtol=1e-12, atol=1e-13)
                )

        c_raw, c_act, c_raw_im, c_act_im = (
            self._cached_src_raw, self._cached_src_act, self._cached_src_raw_im, self._cached_src_act_im
        )
        self._clear_cached_src()
        if can_reuse:
            assert c_raw is not None and c_act is not None
            src_raw_dev, src_act_dev, src_raw_im_dev, src_act_im_dev = c_raw, c_act, c_raw_im, c_act_im
            wait_evts = [
                e for arr in (src_raw_dev, src_act_dev, src_raw_im_dev, src_act_im_dev)
                if arr is not None for e in getattr(arr, "events", ())
            ]
            evt = cl.enqueue_marker(queue, wait_for=wait_evts)
        else:
            f_re_dev, f_im_dev = self._split_input_to_device_1d(mode_coefs)
            src_raw_dev, src_act_dev, evt = self._encode_src_modes(f_re_dev, is_weighted=False)
            src_raw_im_dev = src_act_im_dev = None
            if f_im_dev is not None:
                src_raw_im_dev, src_act_im_dev, evt_im = self._encode_src_modes(f_im_dev, is_weighted=False)
                evt = cl.enqueue_marker(queue, wait_for=[evt, evt_im])

        ntargets = int(w.tree.ntargets)
        host_pots: list[np.ndarray] = []
        pending_list: list[cla.Array] = []
        pending_im_list: list[cla.Array | None] = []

        for st in self._target_states:
            pot_dev = cla.zeros(queue, (ntargets,), dtype=self.dtype, allocator=alloc)
            u_H, evt = self._eval_direct_target(st, src_raw_dev, src_act_dev, pot_dev, defer_decode=defer_decode, evt=evt)
            if u_H is not None:
                pending_list.append(u_H)
            pot_dev.add_event(evt)
            pot_re_h = pot_dev.get(queue=queue)
            del pot_dev

            if src_raw_im_dev is not None and src_act_im_dev is not None:
                pot_im_dev = cla.zeros(queue, (ntargets,), dtype=self.dtype, allocator=alloc)
                u_H_im, evt = self._eval_direct_target(st, src_raw_im_dev, src_act_im_dev, pot_im_dev, defer_decode=defer_decode, evt=evt)
                if defer_decode:
                    pending_im_list.append(u_H_im)
                pot_im_dev.add_event(evt)
                host_pots.append((pot_re_h + 1j * pot_im_dev.get(queue=queue)).astype(self._expn_dtype))
                del pot_im_dev
            else:
                if defer_decode:
                    pending_im_list.append(None)
                host_pots.append(pot_re_h.astype(self._expn_dtype, copy=False))

        for arr in (src_raw_dev, src_act_dev, src_raw_im_dev, src_act_im_dev):
            if arr is not None:
                del arr

        self._pending_h_accum = pending_list if defer_decode else None
        self._pending_h_accum_im = pending_im_list if defer_decode else None
        result = host_pots[0] if len(host_pots) == 1 else obj_array_1d(host_pots)
        return result, SumpyTimingFuture(queue, [], markers=(t0, cl.enqueue_marker(queue, wait_for=[evt])))

    def eval_direct_batch(
        self,
        mode_coefs_batch: Any,
        *,
        defer_decode: bool = False,
        rhs_axis: int = 0,
    ) -> tuple[Any, SumpyTimingFuture]:
        """Evaluate near-field List 1 across ``K`` simultaneous RHSs for FMMLib wrangler."""
        self._ensure_setup()
        w, queue, alloc = self.wrangler, self.wrangler.queue, self._mem_pool
        t0 = cl.enqueue_marker(queue)

        f_kn_dev, _, is_trailing = self._normalize_batch_rhs_input(
            mode_coefs_batch, rhs_axis=rhs_axis
        )
        n_rhs = int(f_kn_dev.shape[0])
        ntargets = int(w.tree.ntargets)
        if self.plan.n_tboxes == 0 or n_rhs == 0:
            shape = (ntargets, n_rhs) if is_trailing else (n_rhs, ntargets)
            zeros = [np.zeros(shape, dtype=self._expn_dtype) for _ in self._target_states]
            res = zeros[0] if len(zeros) == 1 else obj_array_1d(zeros)
            return res, SumpyTimingFuture(queue, [], markers=(t0, cl.enqueue_marker(queue)))

        f_h = f_kn_dev.get(queue=queue)
        if self._is_real_pde and np.iscomplexobj(f_h):
            f_re_dev = cla.to_device(queue, np.ascontiguousarray(f_h.real, dtype=self.dtype))
            f_im_dev: cla.Array | None = cla.to_device(
                queue, np.ascontiguousarray(f_h.imag, dtype=self.dtype)
            )
        else:
            f_re_dev = cla.to_device(queue, np.ascontiguousarray(f_h, dtype=self.dtype))
            f_im_dev = None

        src_raw_dev, src_act_dev, evt = self._encode_src_modes_batch(
            f_re_dev, is_weighted=False
        )
        src_raw_im_dev = src_act_im_dev = None
        if f_im_dev is not None:
            src_raw_im_dev, src_act_im_dev, evt_im = self._encode_src_modes_batch(
                f_im_dev, is_weighted=False
            )
            evt = cl.enqueue_marker(queue, wait_for=[evt, evt_im])

        host_pots: list[np.ndarray] = []
        for st in self._target_states:
            pot_dev = cla.zeros(queue, (n_rhs, ntargets), dtype=self.dtype, allocator=alloc)
            _, evt = self._eval_direct_target_batch(
                st, src_raw_dev, src_act_dev, pot_dev, defer_decode=defer_decode, evt=evt
            )
            pot_dev.add_event(evt)
            pot_re_h = pot_dev.get(queue=queue)
            del pot_dev

            if src_raw_im_dev is not None and src_act_im_dev is not None:
                pot_im_dev = cla.zeros(
                    queue, (n_rhs, ntargets), dtype=self.dtype, allocator=alloc
                )
                _, evt = self._eval_direct_target_batch(
                    st,
                    src_raw_im_dev,
                    src_act_im_dev,
                    pot_im_dev,
                    defer_decode=defer_decode,
                    evt=evt,
                )
                pot_im_dev.add_event(evt)
                pot_kn_h = (pot_re_h + 1j * pot_im_dev.get(queue=queue)).astype(
                    self._expn_dtype
                )
                del pot_im_dev
            else:
                pot_kn_h = pot_re_h.astype(self._expn_dtype, copy=False)
            host_pots.append(
                np.ascontiguousarray(pot_kn_h.T) if is_trailing else pot_kn_h
            )

        for arr in (src_raw_dev, src_act_dev, src_raw_im_dev, src_act_im_dev):
            if arr is not None:
                del arr

        result = host_pots[0] if len(host_pots) == 1 else obj_array_1d(host_pots)
        return result, SumpyTimingFuture(
            queue, [], markers=(t0, cl.enqueue_marker(queue, wait_for=[evt]))
        )

    def eval_locals(
        self, level_start_target_box_nrs: Any, target_boxes: Any, local_exps: Any
    ) -> tuple[Any, SumpyTimingFuture]:
        """Project FMMLib local expansions into :math:`\\mathcal{H}_p` and decode once."""
        self._ensure_l2p_setup()
        w, queue, alloc, plan, tf = self.wrangler, self.wrangler.queue, self._mem_pool, self.plan, self.config.transform
        t0 = cl.enqueue_marker(queue)

        pending_in, pending_im_in = self._pending_h_accum, self._pending_h_accum_im
        self._pending_h_accum = self._pending_h_accum_im = None
        if plan.n_tboxes == 0:
            return w.output_zeros(), SumpyTimingFuture(queue, [], markers=(t0, cl.enqueue_marker(queue)))

        level_starts, tboxes_host = np.asarray(level_start_target_box_nrs), np.asarray(target_boxes)
        lev_uploads = []
        for lev in range(w.tree.nlevels):
            start, stop = int(level_starts[lev]), int(level_starts[lev + 1])
            if start == stop:
                continue
            tgt_lev_start_ibox, loc_view = w.local_expansions_view(local_exps, lev)
            if lev not in self._l2p_box_cache:
                self._l2p_box_cache[lev] = self._build_l2p_level_box_cache(
                    tboxes_host[start:stop], int(tgt_lev_start_ibox), loc_ids_on_device=False
                )
            tgt_pos_dev, loc_ids_host, tgt_gidx_lv_dev = self._l2p_box_cache[lev]
            n_lv = int(loc_ids_host.size)
            if n_lv > 0:
                loc_flat = np.ascontiguousarray(loc_view[loc_ids_host].reshape(n_lv, -1), dtype=self._expn_dtype)
                lev_uploads.append((lev, cla.to_device(queue, loc_flat), tgt_pos_dev, tgt_gidx_lv_dev))

        ntargets = int(w.tree.ntargets)
        host_pots: list[np.ndarray] = []
        last_evt = t0

        for k_idx, st in enumerate(self._target_states):
            u_H = (
                pending_in[k_idx]
                if (not self._is_real_pde and pending_in is not None)
                else cla.zeros(queue, (plan.n_tboxes, self.n_tgt_H), dtype=self._expn_dtype, allocator=alloc)
            )
            u_H_evts = list(getattr(u_H, "events", ()))
            evt = (
                u_H_evts[0]
                if len(u_H_evts) == 1
                else cl.enqueue_marker(queue, wait_for=u_H_evts)
            )
            extra_tail_by_lev = {}
            keep_alive: list[cla.Array] = []

            for lev, loc_lv_dev, tgt_pos_dev, tgt_gidx_lv_dev in lev_uploads:
                info = st.l2p_by_lev[lev]
                n_lv, n_loc, in_sc_dev = int(tgt_pos_dev.size), int(info["n_loc"]), info["in_scale_dev"]
                if in_sc_dev is not None:
                    loc_in = cla.empty(queue, (n_lv, n_loc), dtype=self._expn_dtype, allocator=alloc)
                    evt = run_gather_scale_slice(
                        queue, loc_lv_dev, self._get_box_range(n_lv), in_sc_dev, loc_in,
                        slice_offset=0, n_slice=n_loc, transform=tf,
                        wait_for=[evt, *getattr(loc_lv_dev, "events", ())],
                    )
                else:
                    loc_in = loc_lv_dev
                evt = self._run_parity_matvec(
                    loc_in, info["D_pmat"], u_H, n_boxes=n_lv,
                    src_idx_dev=self._get_box_range(n_lv), dst_idx_dev=tgt_pos_dev,
                    accumulate=True, wait_for=[evt],
                )
                if info["tail_oct_pmat"] is not None:
                    extra_tail_by_lev[lev] = (loc_in, info["tail_oct_pmat"], tgt_pos_dev, tgt_gidx_lv_dev)
                    keep_alive.append(loc_in)
                elif loc_in is not loc_lv_dev:
                    del loc_in

            if not self._is_real_pde:
                pot_dev = cla.zeros(queue, (ntargets,), dtype=self._expn_dtype, allocator=alloc)
                evt = self._decode_u_H_to_pot(
                    u_H, pot_dev, accumulate=False, extra_tail_by_lev=extra_tail_by_lev or None, wait_for=[evt]
                )
                del u_H
                extra_tail_by_lev.clear()
                keep_alive.clear()
                pot_dev.add_event(evt)
                host_pots.append(pot_dev.get(queue=queue))
                del pot_dev
                last_evt = evt
                continue

            # Real PDE (Laplace): combine real/imag parts and decode through real V_H_oct
            u_H.add_event(evt)
            u_H_loc_h = u_H.get(queue=queue)
            del u_H
            u_H_re_h = np.ascontiguousarray(u_H_loc_h.real, dtype=self.dtype)
            u_H_im_h = np.ascontiguousarray(u_H_loc_h.imag, dtype=self.dtype)
            if pending_in is not None:
                u_H_re_h = u_H_re_h + pending_in[k_idx].get(queue=queue)
            p_im_present = pending_im_in is not None and pending_im_in[k_idx] is not None
            if p_im_present:
                assert pending_im_in is not None and pending_im_in[k_idx] is not None
                u_H_im_h = u_H_im_h + pending_im_in[k_idx].get(queue=queue)  # type: ignore[union-attr]

            def _decode_real_part(u_part_h: np.ndarray, wait_ev: cl.Event) -> tuple[np.ndarray, cl.Event]:
                u_dev = cla.to_device(queue, u_part_h)
                p_dev = cla.zeros(queue, (ntargets,), dtype=self.dtype, allocator=alloc)
                ev = self._decode_u_H_to_pot(u_dev, p_dev, accumulate=False, extra_tail_by_lev=None, wait_for=[wait_ev])
                del u_dev
                p_dev.add_event(ev)
                out_h = p_dev.get(queue=queue)
                del p_dev
                return out_h, ev

            pot_re_h, evt = _decode_real_part(u_H_re_h, evt)
            re_scale = max(float(np.max(np.abs(u_H_re_h))) if u_H_re_h.size else 0.0, 1.0)
            im_max = float(np.max(np.abs(u_H_im_h))) if u_H_im_h.size else 0.0
            if p_im_present or im_max > 1e-14 * re_scale:
                pot_im_h, evt = _decode_real_part(u_H_im_h, evt)
                pot_total_h = (pot_re_h + 1j * pot_im_h).astype(self._expn_dtype)
            else:
                pot_total_h = pot_re_h.astype(self._expn_dtype)

            if extra_tail_by_lev:
                if self._oct_meta_expn is None:
                    self._oct_meta_expn = _build_octant_butterfly_meta(queue, self.dim, self.q, self._expn_dtype)
                pot_tail_dev = cla.zeros(queue, (ntargets,), dtype=self._expn_dtype, allocator=alloc)
                evt = self._decode_extra_tail(
                    extra_tail_by_lev, pot_tail_dev, self._oct_meta_expn, dtype=self._expn_dtype, wait_for=[evt]
                )
                pot_tail_dev.add_event(evt)
                pot_total_h = pot_total_h + pot_tail_dev.get(queue=queue)
                del pot_tail_dev

            extra_tail_by_lev.clear()
            keep_alive.clear()
            host_pots.append(pot_total_h)
            last_evt = evt

        lev_uploads.clear()
        result = host_pots[0] if len(host_pots) == 1 else obj_array_1d(host_pots)
        return result, SumpyTimingFuture(queue, [], markers=(t0, cl.enqueue_marker(queue, wait_for=[last_evt])))


__all__ = [
    "BasePDEConformingEngine",
    "FMMLibPDEConformingEngine",
    "PDEConformingBoxcodeEngine",
]
