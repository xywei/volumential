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
from volumential._runtime.device import resolve_transform_kind
from volumential._runtime.tensor_ops import attach_transposed_2d_cache
from volumential._runtime.precision import (
    PrecisionReport,
    device_supports_fp16,
    per_box_rescale,
    per_box_rescale_device,
    per_box_unscale_device,
    resolve_precision,
)
from volumential.fmm.pde_conforming.basis import (
    _OctantButterflyMeta,
    _ParitySparseMatrixDev,
    _build_1d_gl_to_cheb,
    _build_equilibrated_projector,
    _build_octant_butterfly_meta,
    _build_particular_solver_derivatives,
    _default_harm_deg,
    _eval_conforming_taylor_basis_numpy,
    _fmmlib_expansion_degrees,
    _fold_general_to_octant_matrix,
    _fold_modal_to_octant_matrix,
    _mask_cross_parity,
    _mode_parity,
    _node_projection_lebesgue,
    _pack_parity_matrix,
    _required_harm_deg,
    _sparsify_projected_matrix,
    _strip_muted_bubbles_basis,
    select_chebyshev_mode_indices,
)
from volumential.fmm.pde_conforming.config import (
    PDEConformingConfig,
    _ParsedPDEKernel,
    _parse_pde_kernel,
)
from volumential.fmm.pde_conforming.kernels import (
    PDEList1CPUPlan,
    PDEList1GPUPlan,
    PDEList1StreamPlan,
    PDEList1SVDFactors,
    _choose_gpu_gemm_list1_params,
    _choose_gpu_stream_tile_b,
    build_pde_list1_cpu_plan,
    build_pde_list1_gpu_plan,
    build_pde_list1_stream_plan,
    pad_2d_host_for_gemm,
    run_box_disp_mass,
    run_compressed_list1_csr,
    run_dense_gemm_gpu,
    run_direct_add_l2p,
    run_extract_modes,
    run_fp16_case_list1,
    run_gather_scale_slice,
    run_octant_butterfly_scatter,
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

#: The installed ``volumential`` package directory; user-facing warnings skip
#: its frames so they point at the caller.
_PACKAGE_DIR = os.path.dirname(os.path.dirname(os.path.dirname(__file__)))

#: Largest max-norm Lebesgue constant of the nodal projection onto H_p that the
#: engine accepts. The compression error at the nodes is at most (1 + Lambda)
#: times the best approximation of the assembled List 1 remainder in H_p; the
#: 3D default degree gives Lambda of 3 to 13 for q = 4 to 10, and no shipped
#: default exceeds 60 up to q = 16. This guards against an unstable projection
#: only: it does not detect a degree too low for the remainder, nor density
#: content discarded by a truncated source space.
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
    # Homogeneous (sigma == 0): single S_up_oct + per-box scale; Inhomogeneous: per active tgt level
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

    Factorizes either:

    - an arbitrary nodal-metric operator ``Mc`` of shape ``(n_q, n_cols)``
      (e.g., ``(Mc_orbit @ P_H^T) @ R_H^T`` where ``V_H = Q_H R_H``) directly
      with a unitary left range projector ``a_left = inv_scale_factor * U_r``,
      ``b_left = U_r^H`` when *sw_tbl* is ``None``, or
    - the :math:`L^2(w)`-weighted square orbit operator
      ``K_L2 = (Mc / sw_tbl[:, None]) * sw_tbl[None, :]`` when *sw_tbl* is
      supplied.

    Uses a stabilized single-shot randomized range finder with a 4-column early
    full-rank bailout when ``r_max + 20 < 0.75 * min(n_rows, n_cols)``, and
    exact ``np.linalg.svd`` otherwise.

    Returns ``(a_left, b_left, r)`` whenever
    ``r * (n_src + n_tgt_H) < svd_rank_ratio * n_src * n_tgt_H``, or ``None``
    when the orbit should remain dense.
    """
    denom = int(n_src) + int(n_tgt_H)
    if denom <= 0 or Mc.size == 0:
        return None
    max_budget = float(svd_rank_ratio) * float(int(n_src) * int(n_tgt_H))
    r_max = int(math.ceil(max_budget / denom)) - 1
    if r_max <= 0:
        return None

    n_rows, n_cols = int(Mc.shape[0]), int(Mc.shape[1])
    n_min = min(n_rows, n_cols)
    work_dt = np.complex128 if np.iscomplexobj(Mc) else np.float64
    use_l2_weight = sw_tbl is not None and n_rows == n_cols == int(sw_tbl.shape[0])
    if use_l2_weight:
        assert sw_tbl is not None
        work_mat = np.ascontiguousarray(
            (Mc.astype(work_dt, copy=False) / sw_tbl[:, None]) * sw_tbl[None, :]
        )
    else:
        work_mat = np.ascontiguousarray(Mc, dtype=work_dt)

    oversamp = 20
    k_rand = r_max + oversamp
    if k_rand < int(0.75 * n_min):
        rng = np.random.default_rng(20260801)
        is_cplx = work_dt == np.complex128
        omega = rng.standard_normal((n_cols, k_rand))
        if is_cplx:
            omega = (omega + 1j * rng.standard_normal((n_cols, k_rand))) * (
                1.0 / math.sqrt(2.0)
            )
        omega = omega.astype(work_dt, copy=False)
        y_mat = work_mat @ omega
        q_mat, _ = np.linalg.qr(y_mat, mode="reduced")

        # Fast early bailout on clearly high-rank orbits (e.g. face-sharing):
        # a 4-column Gaussian probe detects tails >> tol before power iteration.
        g_probe = rng.standard_normal((n_cols, 4))
        if is_cplx:
            g_probe = (g_probe + 1j * rng.standard_normal((n_cols, 4))) * (
                1.0 / math.sqrt(2.0)
            )
        g_probe = g_probe.astype(work_dt, copy=False)
        p_full = work_mat @ g_probe
        p_norm = float(np.linalg.norm(p_full))
        if p_norm == 0.0:
            return (
                np.zeros((n_rows, 0), dtype=work_dt),
                np.zeros((0, n_rows), dtype=work_dt),
                0,
            )
        p_res = p_full - q_mat @ (q_mat.conj().T @ p_full)
        if float(np.linalg.norm(p_res)) > 1000.0 * float(svd_tol) * p_norm:
            return None

        # One stabilized subspace iteration for machine-accurate singular values.
        z_mat = work_mat.conj().T @ q_mat
        qz_mat, _ = np.linalg.qr(z_mat, mode="reduced")
        y_mat = work_mat @ qz_mat
        q_mat, _ = np.linalg.qr(y_mat, mode="reduced")

        b_mat = q_mat.conj().T @ work_mat
        r_b = np.linalg.qr(b_mat.conj().T, mode="r")
        ub_mat, s_vals, _ = np.linalg.svd(r_b.conj().T, full_matrices=False)
        if s_vals.size == 0 or float(s_vals[0]) == 0.0:
            return (
                np.zeros((n_rows, 0), dtype=work_dt),
                np.zeros((0, n_rows), dtype=work_dt),
                0,
            )
        # Apply a 0.5x spectral cutoff margin so multi-neighbor FMM errors stay
        # strictly below svd_tol without inflating rank.
        cutoff = 0.5 * float(svd_tol) * float(s_vals[0])
        r_val = int(np.sum(s_vals > cutoff))
        if r_val > r_max or float(s_vals[-1]) > cutoff:
            return None
        u_r = q_mat @ ub_mat[:, :r_val]
    else:
        u_mat, s_vals, _ = np.linalg.svd(work_mat, full_matrices=False)
        if s_vals.size == 0 or float(s_vals[0]) == 0.0:
            return (
                np.zeros((n_rows, 0), dtype=work_dt),
                np.zeros((0, n_rows), dtype=work_dt),
                0,
            )
        cutoff = 0.5 * float(svd_tol) * float(s_vals[0])
        r_val = int(np.sum(s_vals > cutoff))
        if r_val > r_max:
            return None
        u_r = u_mat[:, :r_val]

    if use_l2_weight:
        assert sw_tbl is not None
        a_left = np.ascontiguousarray((inv_scale_factor * sw_tbl[:, None]) * u_r)
        b_left = np.ascontiguousarray(u_r.conj().T / sw_tbl[None, :])
    else:
        a_left = np.ascontiguousarray(inv_scale_factor * u_r)
        b_left = np.ascontiguousarray(u_r.conj().T)
    return a_left, b_left, r_val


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
    host RSS bounded at high 3D orders.  When *svd_tol* and *svd_factors_out*
    are supplied, attempts an orbit-level truncated :math:`L^2`-weighted SVD
    once per non-self canonical orbit and propagates ``(U_c, V_c)`` cleanly to
    all orbit members whenever ``r_c * (n_src + n_tgt) < svd_rank_ratio * n_src * n_tgt``.
    Remaining dense orbits use CPU BLAS or :func:`run_dense_gemm_gpu` when
    *use_gpu_gemm* is ``True`` and ``n_q >= 216``.

    Returns ``True`` if GPU GEMM offload was used, else ``False``.
    """
    n_q, n_src = int(V_src.shape[0]), int(V_src.shape[1])
    if T_cases_T_host is not None:
        n_tgt_H = int(T_cases_T_host.shape[2])
        out_dtype = T_cases_T_host.dtype
    else:
        assert n_tgt_H_override is not None and out_dtype_override is not None
        n_tgt_H = int(n_tgt_H_override)
        out_dtype = np.dtype(out_dtype_override)
    self_proj_cache: dict[int, np.ndarray] = {}
    ar_nq = np.arange(n_q, dtype=np.int64)

    gpu_enabled = bool(use_gpu_gemm) and n_q >= 216
    used_gpu = False
    gemm_params: tuple[int, int, int, int, int] | None = None
    tile = 0
    orbit_dt: np.dtype[Any] | None = None
    mc_dev: cla.Array | None = None
    v_t_dev: cla.Array | None = None
    p_t_dev: cla.Array | None = None
    tmp_dev: cla.Array | None = None
    out_dev: cla.Array | None = None
    v_t_host: np.ndarray | None = None
    p_t_host: np.ndarray | None = None
    V_src_T_cast: np.ndarray | None = None

    try:
        for (tlev, oid), orbit_items in keys_by_orbit.items():
            Mc: np.ndarray | None = unpack_orbit_matrix(tlev, oid)
            dense_items = orbit_items
            is_self_orbit = any(cid in self_cids for _, _, cid in orbit_items)
            if (
                svd_tol is not None
                and not is_self_orbit
                and svd_factors_out is not None
                and orbit_items
            ):
                assert Mc is not None
                use_rh_metric = (
                    R_H_base_unit is not None
                    if is_homogeneous
                    else bool(R_H_base_by_lev)
                )
                if use_rh_metric:
                    by_lev: dict[int | None, list[tuple[int, int, int]]] = {}
                    for item in orbit_items:
                        lv_key = None if is_homogeneous else item[1]
                        by_lev.setdefault(lv_key, []).append(item)
                    dense_orbit_items: list[tuple[int, int, int]] = []
                    for grp_items in by_lev.values():
                        idx_0, tgt_lv_0, cid_0 = grp_items[0]
                        P_H_use = (
                            P_H_base_unit
                            if is_homogeneous
                            else P_H_base_by_lev[tgt_lv_0]
                        )
                        R_H_use = (
                            R_H_base_unit
                            if is_homogeneous
                            else (
                                R_H_base_by_lev[tgt_lv_0]
                                if R_H_base_by_lev is not None
                                else None
                            )
                        )
                        assert P_H_use is not None and R_H_use is not None
                        fwd_0 = orbit_meta.case_fwd_perm[cid_0]
                        perm_0 = fwd_0[c_to_tbl]
                        inv_perm_0 = np.empty(n_q, dtype=np.int64)
                        inv_perm_0[perm_0] = ar_nq
                        m1_0 = Mc @ P_H_use[:, inv_perm_0].T
                        b1_0 = m1_0 @ R_H_use.T
                        orb_svd = _factorize_orbit_low_rank(
                            b1_0,
                            None,
                            inv_scale_factor=inv_scale_factor,
                            svd_tol=float(svd_tol),
                            svd_rank_ratio=float(svd_rank_ratio),
                            n_src=n_src,
                            n_tgt_H=n_tgt_H,
                        )
                        if orb_svd is None and sw_tbl is not None:
                            # When high-degree P_H cancellation inflates B1_0
                            # rank slightly above r_max, fall back to the
                            # physical L2(w)-weighted orbit matrix Mc.
                            orb_svd = _factorize_orbit_low_rank(
                                Mc,
                                sw_tbl,
                                inv_scale_factor=inv_scale_factor,
                                svd_tol=float(svd_tol),
                                svd_rank_ratio=float(svd_rank_ratio),
                                n_src=n_src,
                                n_tgt_H=n_tgt_H,
                            )
                        if orb_svd is None:
                            dense_orbit_items.extend(grp_items)
                            continue
                        a_left, b_left, _r = orb_svd
                        svd_factors_out[idx_0] = (
                            np.ascontiguousarray(
                                V_src[inv_perm_0, :].T @ a_left, dtype=out_dtype
                            ),
                            np.ascontiguousarray(b_left @ m1_0, dtype=out_dtype),
                        )
                        for idx_k, _tgt_lv, cid in grp_items[1:]:
                            fwd = orbit_meta.case_fwd_perm[cid]
                            perm = fwd[c_to_tbl]
                            inv_perm = np.empty(n_q, dtype=np.int64)
                            inv_perm[perm] = ar_nq
                            u_c = np.ascontiguousarray(
                                V_src[inv_perm, :].T @ a_left, dtype=out_dtype
                            )
                            v_c = np.ascontiguousarray(
                                b_left @ (Mc @ P_H_use[:, inv_perm].T),
                                dtype=out_dtype,
                            )
                            svd_factors_out[idx_k] = (u_c, v_c)
                    if not dense_orbit_items:
                        Mc = None
                        continue
                    dense_items = dense_orbit_items
                elif sw_tbl is not None:
                    orb_svd = _factorize_orbit_low_rank(
                        Mc,
                        sw_tbl,
                        inv_scale_factor=inv_scale_factor,
                        svd_tol=float(svd_tol),
                        svd_rank_ratio=float(svd_rank_ratio),
                        n_src=n_src,
                        n_tgt_H=n_tgt_H,
                    )
                    if orb_svd is not None:
                        a_left, b_left, _r = orb_svd
                        for idx_k, tgt_lv, cid in dense_items:
                            fwd = orbit_meta.case_fwd_perm[cid]
                            perm = fwd[c_to_tbl]
                            inv_perm = np.empty(n_q, dtype=np.int64)
                            inv_perm[perm] = ar_nq
                            P_H_use = (
                                P_H_base_unit
                                if is_homogeneous
                                else P_H_base_by_lev[tgt_lv]
                            )
                            assert P_H_use is not None
                            u_c = np.ascontiguousarray(
                                V_src[inv_perm, :].T @ a_left, dtype=out_dtype
                            )
                            v_c = np.ascontiguousarray(
                                b_left @ (Mc @ P_H_use[:, inv_perm].T),
                                dtype=out_dtype,
                            )
                            svd_factors_out[idx_k] = (u_c, v_c)
                        Mc = None
                        continue

            if gpu_enabled and gemm_params is None and dense_items:
                assert Mc is not None
                p_sample = (
                    P_H_base_unit
                    if is_homogeneous
                    else P_H_base_by_lev[dense_items[0][1]]
                )
                assert p_sample is not None
                cand_dt = np.dtype(
                    np.result_type(Mc.dtype, V_src.dtype, p_sample.dtype)
                )
                cand_params = (
                    _choose_gpu_gemm_list1_params(
                        queue,
                        n_q,
                        max(n_q, n_src, n_tgt_H),
                        cand_dt,
                        allow_small_gpu=True,
                    )
                    if cand_dt in (np.dtype(np.float64), np.dtype(np.complex128))
                    else None
                )
                if cand_params is not None:
                    rm, wm, rn, wn, bk = cand_params
                    bm = rm * wm
                    if bm == rn * wn and bm % bk == 0:
                        gemm_params = cand_params
                        tile = bm
                        orbit_dt = cand_dt
                        n_q_pad = ((n_q + tile - 1) // tile) * tile
                        n_src_pad = ((n_src + tile - 1) // tile) * tile
                        n_tgt_pad = ((n_tgt_H + tile - 1) // tile) * tile
                        mc_dev = cla.empty(
                            queue,
                            (n_q_pad, n_q_pad),
                            dtype=orbit_dt,
                            allocator=allocator,
                        )
                        v_t_dev = cla.empty(
                            queue,
                            (n_src_pad, n_q_pad),
                            dtype=orbit_dt,
                            allocator=allocator,
                        )
                        p_t_dev = cla.empty(
                            queue,
                            (n_q_pad, n_tgt_pad),
                            dtype=orbit_dt,
                            allocator=allocator,
                        )
                        tmp_shape = (
                            (n_q_pad, n_tgt_pad)
                            if n_tgt_H <= n_src
                            else (n_src_pad, n_q_pad)
                        )
                        tmp_dev = cla.empty(
                            queue, tmp_shape, dtype=orbit_dt, allocator=allocator
                        )
                        out_dev = cla.empty(
                            queue,
                            (n_src_pad, n_tgt_pad),
                            dtype=orbit_dt,
                            allocator=allocator,
                        )
                        v_t_host = np.zeros((n_src_pad, n_q_pad), dtype=orbit_dt)
                        p_t_host = np.zeros((n_q_pad, n_tgt_pad), dtype=orbit_dt)
                        V_src_T_cast = np.ascontiguousarray(V_src.T, dtype=orbit_dt)
                    else:
                        gpu_enabled = False
                else:
                    gpu_enabled = False

            if gemm_params is not None:
                assert Mc is not None
                assert orbit_dt is not None and mc_dev is not None
                mc_pad = pad_2d_host_for_gemm(Mc, tile, tile, orbit_dt)
                mc_dev.set(mc_pad, queue=queue)
                del mc_pad
                if used_gpu:
                    Mc = None

            for idx_k, tgt_lv, cid in dense_items:
                fwd = orbit_meta.case_fwd_perm[cid]
                perm = fwd[c_to_tbl]
                inv_perm = np.empty(n_q, dtype=np.int64)
                inv_perm[perm] = ar_nq
                P_H_use = (
                    P_H_base_unit if is_homogeneous else P_H_base_by_lev[tgt_lv]
                )
                assert P_H_use is not None

                R_T: np.ndarray | None = None
                if gemm_params is not None:
                    assert (
                        mc_dev is not None
                        and v_t_dev is not None
                        and p_t_dev is not None
                        and tmp_dev is not None
                        and out_dev is not None
                        and v_t_host is not None
                        and p_t_host is not None
                        and V_src_T_cast is not None
                    )
                    v_t_host[:n_src, :n_q] = V_src_T_cast[:, inv_perm]
                    p_t_host[:n_q, :n_tgt_H] = P_H_use[:, inv_perm].T
                    v_t_dev.set(v_t_host, queue=queue)
                    p_t_dev.set(p_t_host, queue=queue)
                    try:
                        if n_tgt_H <= n_src:
                            evt = run_dense_gemm_gpu(
                                queue, mc_dev, p_t_dev, tmp_dev, gemm_params
                            )
                            evt = run_dense_gemm_gpu(
                                queue,
                                v_t_dev,
                                tmp_dev,
                                out_dev,
                                gemm_params,
                                wait_for=[evt],
                            )
                        else:
                            evt = run_dense_gemm_gpu(
                                queue, v_t_dev, mc_dev, tmp_dev, gemm_params
                            )
                            evt = run_dense_gemm_gpu(
                                queue,
                                tmp_dev,
                                p_t_dev,
                                out_dev,
                                gemm_params,
                                wait_for=[evt],
                            )
                        evt.wait()
                        R_T = out_dev.get(queue=queue)[:n_src, :n_tgt_H]
                        used_gpu = True
                        Mc = None
                    except cl.LogicError as exc:
                        if exc.code in (
                            cl.status_code.INVALID_WORK_GROUP_SIZE,
                            cl.status_code.INVALID_WORK_ITEM_SIZE,
                        ):
                            gemm_params = None
                            gpu_enabled = False
                            if Mc is None:
                                Mc = unpack_orbit_matrix(tlev, oid)
                        else:
                            raise

                if R_T is None:
                    assert Mc is not None
                    V_perm = V_src[inv_perm, :]
                    P_perm_T = P_H_use[:, inv_perm].T
                    if n_tgt_H <= n_src:
                        R_T = V_perm.T @ (Mc @ P_perm_T)
                    else:
                        R_T = (V_perm.T @ Mc) @ P_perm_T

                if cid in self_cids:
                    tbl_lev_ext = float(tables[tlev].source_box_extent)
                    self_proj_T = self_proj_cache.get(tgt_lv)
                    if self_proj_T is None:
                        S_act_use = (
                            S_up_unit_by_alpha[d_alpha][0]
                            if is_homogeneous
                            else S_up_lev_by_alpha[(tgt_lv, d_alpha)][0]
                        )
                        self_proj_T = np.ascontiguousarray((P_H_use @ S_act_use).T)
                        self_proj_cache[tgt_lv] = self_proj_T
                    self_sign = float(orbit_meta.case_sign[cid])
                    R_T = (
                        R_T
                        - (self_sign * d_sgn * (tbl_lev_ext**up_pow)) * self_proj_T
                    )
                dense_mat = np.ascontiguousarray(
                    (inv_scale_factor * R_T).astype(out_dtype, copy=False)
                )
                if T_cases_T_host is not None:
                    T_cases_T_host[idx_k] = dense_mat
                elif dense_cases_out is not None:
                    dense_cases_out[idx_k] = dense_mat
            Mc = None
    finally:
        del mc_dev, v_t_dev, p_t_dev, tmp_dev, out_dev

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
    symmetry_source_direction = _extract_symmetry_source_direction(
        out_knl, wrangler.source_extra_kwargs, queue
    )
    for tbl in tables:
        tbl.symmetry_source_direction = symmetry_source_direction
    cache_key = (
        repr(out_knl),
        tuple(int(np.asarray(tbl.data).ctypes.data) for tbl in tables),
        tuple(int(np.asarray(tbl.data).size) for tbl in tables),
        tuple(_table_data_fingerprint(tbl.data) for tbl in tables),
        np.dtype(eval_dtype).str,
        None
        if symmetry_source_direction is None
        else tuple(np.asarray(symmetry_source_direction, dtype=float).tolist()),
    )
    payload = wrangler._get_cached_nearfield_payload(
        cache_key, queue, tbl0, tables, eval_dtype
    )
    return payload, eval_dtype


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
        self._mem_pool = cl_tools.MemoryPool(
            cl_tools.ImmediateAllocator(wrangler.queue)
        )
        self._setup_done = False
        self.fallback_reason: str | None = None
        self.precision_report: PrecisionReport | None = None
        self.precision_mode: str = "fp64"
        self._pending_h_accum: list[Any] | None = None
        self._cached_src_raw: Any = None
        self._cached_src_act: Any = None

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
        try:
            self._ensure_setup()
        except _PDEConformingFallbackError as exc:
            self.fallback_reason = str(exc)
            logger.warning(
                "PDE-conforming near field falls back to the plain List 1 "
                "tables: %s",
                exc,
            )
            return False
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
        allowed_kkeys = set(ref0.param_names)
        if set(kkw.keys()) - allowed_kkeys:
            return (
                False,
                f"unsupported extra kernel kwargs {sorted(set(kkw.keys()) - allowed_kkeys)}",
                [],
            )
        for pk in parsed_tgts[1:]:
            if pk.base_kernel != ref0.base_kernel or pk.sigma != ref0.sigma:
                return False, "mixed base kernels across target_kernels", []

        # Verify all non-empty leaf boxes have full q^d nodes
        n_q = q**dim
        if np.any((counts != 0) & (counts != n_q)):
            return False, "partially populated boxes detected", []

        # Guard Neumann particular-solver convergence radius for parameterized PDEs
        if ref0.sigma != 0.0:
            active_mask = counts == n_q
            if np.any(active_mask):
                min_lev = int(np.min(box_levels[: len(counts)][active_mask]))
                b_max = float(root_extent) * (0.5**min_lev)
                if abs(ref0.sigma) * (b_max * b_max) > 25.0:
                    return (
                        False,
                        f"|sigma|*b_max^2={abs(ref0.sigma) * b_max**2:.2f} exceeds "
                        "particular-solver convergence radius",
                        [],
                    )

        # Verify near-field tables carry data and supported List 1 scaling policy
        for pk, out_knl in zip(parsed_tgts, target_kernels, strict=True):
            tables = wrangler.near_field_table[repr(out_knl)]
            if not tables:
                return False, f"missing near-field tables for {out_knl!r}", []
            for tbl in tables:
                if not hasattr(tbl, "data") or not hasattr(tbl, "source_box_extent"):
                    return (
                        False,
                        f"near-field table for {out_knl!r} lacks required data attributes",
                        [],
                    )
            payload, _ = _nearfield_payload_for_kernel(
                wrangler, wrangler.queue, out_knl, tables
            )
            n_tbl = int(payload["table_data_shapes"]["n_tables"])
            policy = get_kernel_scaling_policy(
                out_knl, n_tbl, wrangler.list1_extra_kwargs, box_name="sbox"
            )
            scaling_info = scaling_power_and_log_flag(
                out_knl, n_tbl, wrangler.list1_extra_kwargs
            )
            if scaling_info is None:
                return (
                    False,
                    f"unsupported custom List 1 scaling policy for {out_knl!r}",
                    [],
                )
            if (
                policy.mode == "canonical_single_table"
                and scaling_info[0] != pk.base_power - pk.total_deriv_order
            ):
                return (
                    False,
                    f"List 1 scaling power {scaling_info[0]} does not match "
                    f"expected {pk.base_power - pk.total_deriv_order} for {out_knl!r}",
                    [],
                )
            if check_custom_table_extent and policy.mode in (
                "custom_single_table",
                "fixed_single_table",
            ):
                tbl_ext = float(tables[0].source_box_extent)
                active_mask_chk = counts == n_q
                if np.any(active_mask_chk):
                    active_levs_chk = np.unique(
                        box_levels[: len(counts)][active_mask_chk]
                    )
                    for lv in active_levs_chk.tolist():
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
        self, V_H: np.ndarray, P_H: np.ndarray, deg_H: int
    ) -> None:
        """Record rank and Lebesgue constant of ``V_H P_H``; reject an unstable one."""
        lam = _node_projection_lebesgue(V_H, P_H)
        # V_H P_H is a projection, so its trace is its rank.
        rank = int(round(float(np.real(np.trace(V_H @ P_H)))))
        self.node_lebesgue = max(float(getattr(self, "node_lebesgue", 0.0)), lam)
        prev_rank = getattr(self, "harm_rank", None)
        self.harm_rank = rank if prev_rank is None else min(int(prev_rank), rank)
        if not lam <= _MAX_NODE_LEBESGUE:
            raise _PDEConformingFallbackError(
                f"nodal projection onto H_{deg_H} has Lebesgue constant "
                f"{lam:.3g} > {_MAX_NODE_LEBESGUE:g} (rank {rank} of "
                f"{V_H.shape[1]} on {V_H.shape[0]} nodes)"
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
        wrangler_dtype = np.dtype(dtype)
        is_cplx = wrangler_dtype.kind == "c"
        eff_tol = (
            float(cfg.precision_tol)
            if cfg.precision_tol is not None
            else (1e-5 if q <= 4 else 1e-9)
        )
        base_report = resolve_precision(
            cfg.precision,
            eps=eff_tol,
            has_fp16=device_supports_fp16(getattr(queue, "device", None)),
            dtype=wrangler_dtype if cfg.precision == "fp64" else None,
            is_complex=is_cplx,
        )
        resolved_mode = base_report.resolved
        if wrangler_dtype in (np.dtype(np.float32), np.dtype(np.complex64)) and (
            resolved_mode == "fp64"
        ):
            resolved_mode = "fp32"
        narrow_dt = np.dtype(np.complex64 if is_cplx else np.float32)
        if resolved_mode == "fp64":
            work_dt = wrangler_dtype
            far_dt = wrangler_dtype
            pde_stages = {
                "geometry": "float64",
                "tables": "float64",
                "basis": "complex128" if is_cplx else "float64",
                "storage": wrangler_dtype.name,
                "list1": wrangler_dtype.name,
                "u_p": wrangler_dtype.name,
                "p2m": wrangler_dtype.name,
                "l2p": wrangler_dtype.name,
                "output_accum": wrangler_dtype.name,
            }
            vram_ratio = 1.0
        elif resolved_mode == "fp32":
            work_dt = narrow_dt
            far_dt = narrow_dt
            pde_stages = {
                "geometry": "float64",
                "tables": "float64",
                "basis": "complex128" if is_cplx else "float64",
                "storage": narrow_dt.name,
                "list1": narrow_dt.name,
                "u_p": narrow_dt.name,
                "p2m": narrow_dt.name,
                "l2p": narrow_dt.name,
                "output_accum": (
                    narrow_dt.name if cfg.return_work_dtype else wrangler_dtype.name
                ),
            }
            vram_ratio = 0.5
        elif resolved_mode == "fp16":
            work_dt = narrow_dt
            far_dt = narrow_dt
            pde_stages = {
                "geometry": "float64",
                "tables": "float64",
                "basis": "complex128" if is_cplx else "float64",
                "storage": "float16",
                "list1": narrow_dt.name,
                "u_p": narrow_dt.name,
                "p2m": narrow_dt.name,
                "l2p": narrow_dt.name,
                "output_accum": (
                    narrow_dt.name if cfg.return_work_dtype else wrangler_dtype.name
                ),
            }
            vram_ratio = 0.25 if not is_cplx else 0.5
        else:
            # mixed: exact FP64/Complex128 near-field List 1 + u_p + output
            # accumulation, FP32/Complex64 far-field modal P2M/L2P projections.
            work_dt = wrangler_dtype
            far_dt = narrow_dt
            pde_stages = {
                "geometry": "float64",
                "tables": "float64",
                "basis": "complex128" if is_cplx else "float64",
                "storage": wrangler_dtype.name,
                "list1": wrangler_dtype.name,
                "u_p": wrangler_dtype.name,
                "p2m": narrow_dt.name,
                "l2p": narrow_dt.name,
                "output_accum": wrangler_dtype.name,
            }
            vram_ratio = 0.85

        self.precision_report = PrecisionReport(
            requested=base_report.requested,
            resolved=resolved_mode,
            work_real_dtype=base_report.work_real_dtype,
            work_complex_dtype=base_report.work_complex_dtype,
            storage_dtype=base_report.storage_dtype,
            vram_ratio_vs_fp64=vram_ratio,
            stage_dtypes=pde_stages,
            eps=base_report.eps,
            source=base_report.source,
        )
        self.precision_mode = resolved_mode
        self.wrangler_dtype = wrangler_dtype
        self.dtype = work_dt
        self.far_dtype = far_dt
        self.output_dtype = work_dt if cfg.return_work_dtype else wrangler_dtype
        self._use_fp16_storage = (resolved_mode == "fp16") and (not is_cplx)
        self._use_fp16_complex_leaf = (resolved_mode == "fp16") and is_cplx

        kkw = w.kernel_extra_kwargs or {}
        target_kernels = list(w.tree_indep.target_kernels)
        parsed_tgts_raw = [_parse_pde_kernel(k, kkw) for k in target_kernels]
        assert all(p is not None for p in parsed_tgts_raw)
        parsed_tgts: list[_ParsedPDEKernel] = [
            p for p in parsed_tgts_raw if p is not None
        ]
        ref0 = parsed_tgts[0]
        base_knl = ref0.base_kernel
        sigma = ref0.sigma
        is_homogeneous = sigma == 0.0

        aligned_nboxes = int(box_centers_host.shape[1])
        counts_host = np.zeros(aligned_nboxes, dtype=np.int32)
        counts_host[: len(raw_counts)] = raw_counts
        particle_local_ids_host = _compute_box_local_ids(
            queue, device_tree, n_q
        ).get(queue)

        per_knl_raw: list[
            tuple[list[Any], Any, Callable[[int, int], np.ndarray], Any, List1CanonicalCSRPlan, bool]
        ] = []
        for out_knl in target_kernels:
            tables = w.near_field_table[repr(out_knl)]
            tbl0 = tables[0]
            table_ext = float(tbl0.source_box_extent)
            table_start_lev = int(round(math.log2(float(root_extent) / table_ext)))
            payload, _ = _nearfield_payload_for_kernel(w, queue, out_knl, tables)
            n_tbl = int(payload["table_data_shapes"]["n_tables"])
            policy = get_kernel_scaling_policy(
                out_knl, n_tbl, w.list1_extra_kwargs, box_name="sbox"
            )
            scaling_info = scaling_power_and_log_flag(
                out_knl, n_tbl, w.list1_extra_kwargs
            )
            if scaling_info is None:
                raise RuntimeError(
                    f"{engine_name} requires supported scaling policy for {out_knl!r}"
                )
            scaling_power, has_log_disp = scaling_info
            check_single_table_source_levels(
                queue,
                policy,
                nlists_dev,
                device_tree.box_levels,
                table_start_lev,
                validation_cache=w._table_layout_validation_cache,
            )
            case_encoding_bias = float(
                (w.list1_extra_kwargs or {}).get(
                    "case_encoding_bias", CASE_ENCODING_BIAS_DEFAULT
                )
            )
            orbit_meta = payload["get_orbit_metadata"]()
            unpack_orbit_matrix = payload["unpack_orbit_matrix"]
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
                table_root_extent=float(table_ext),
                table_starting_level=int(table_start_lev),
                case_encoding_bias=case_encoding_bias,
                scaling_power=scaling_power,
                has_log_disp=has_log_disp,
                per_level_tables=(policy.mode == "per_level_tables"),
                potential_kind=int(w.potential_kind),
            )
            if plan is None:
                raise RuntimeError(f"{engine_name} requires fully populated q^d boxes")
            per_knl_raw.append(
                (
                    tables,
                    orbit_meta,
                    unpack_orbit_matrix,
                    policy,
                    plan,
                    policy.mode == "per_level_tables",
                )
            )

        # Reference canonical GL geometry
        tables0, _, _, _, plan0, _ = per_knl_raw[0]
        tbl0_ref = tables0[0]
        table_ext0 = float(tbl0_ref.source_box_extent)
        xi_1d, w_1d, _, C_gl_to_cheb_1d = _build_1d_gl_to_cheb(q)
        pts_tbl_unit = np.asarray(tbl0_ref.q_points, dtype=np.float64).T / table_ext0 - 0.5
        strides = np.array([q ** (dim - 1 - a) for a in range(dim)], dtype=np.int64)
        tbl_to_c = np.zeros(n_q, dtype=np.int64)
        for ax in range(dim):
            idx_ax = np.argmin(np.abs(pts_tbl_unit[ax, :, None] - xi_1d[None, :]), axis=1)
            tbl_to_c += idx_ax * strides[ax]
        if len(np.unique(tbl_to_c)) != n_q:
            raise RuntimeError(
                "tbl0.q_points did not form a bijection with tensor-product GL grid"
            )
        c_to_tbl = np.empty(n_q, dtype=np.int64)
        c_to_tbl[tbl_to_c] = np.arange(n_q, dtype=np.int64)

        box_gidx_src = (
            plan0.box_gather_idx_i32_dev
            if plan0.box_gather_idx_i32_dev is not None
            else plan0.box_gather_idx_dev
        )
        tgt_gidx_src = (
            plan0.target_gather_idx_i32_dev
            if plan0.target_gather_idx_i32_dev is not None
            else plan0.target_gather_idx_dev
        )
        box_gidx_c = np.ascontiguousarray(
            box_gidx_src.get(queue=queue)[:, c_to_tbl], dtype=np.int32
        )
        tgt_gidx_c = np.ascontiguousarray(
            tgt_gidx_src.get(queue=queue)[:, c_to_tbl], dtype=np.int32
        )

        grids = np.meshgrid(*([xi_1d] * dim), indexing="ij")
        pts_c_unit = np.stack([g.ravel() for g in grids], axis=0)
        w_c_unit = w_1d
        for _ in range(dim - 1):
            w_c_unit = np.multiply.outer(w_c_unit, w_1d)
        w_c_unit = w_c_unit.ravel()

        # Map box IDs -> compact active_idx / tgt_pos and discover active levels
        n_boxes_total = int(box_levels_host.size)
        box_to_active = np.full(n_boxes_total, -1, dtype=np.int32)
        box_to_tgt_pos = np.full(n_boxes_total, -1, dtype=np.int32)
        full_bids = np.flatnonzero(np.asarray(raw_counts) == n_q)
        if full_bids.size > 0 and plan0.n_active_boxes > 0:
            act_mins = np.min(box_gidx_c, axis=1)
            act_order = np.argsort(act_mins)
            act_sorted = act_mins[act_order]
            src_starts_full = np.asarray(box_starts_src_host, dtype=np.int64)[full_bids]
            pos = np.searchsorted(act_sorted, src_starts_full)
            in_b = pos < act_sorted.size
            matched = np.zeros(full_bids.size, dtype=bool)
            matched[in_b] = act_sorted[pos[in_b]] == src_starts_full[in_b]
            box_to_active[full_bids[matched]] = act_order[pos[matched]].astype(np.int32)
        if full_bids.size > 0 and plan0.n_tboxes > 0:
            tgt_mins = np.min(tgt_gidx_c, axis=1)
            tgt_order = np.argsort(tgt_mins)
            tgt_sorted = tgt_mins[tgt_order]
            tgt_starts_full = np.asarray(box_starts_tgt_host, dtype=np.int64)[full_bids]
            pos = np.searchsorted(tgt_sorted, tgt_starts_full)
            in_b = pos < tgt_sorted.size
            matched = np.zeros(full_bids.size, dtype=bool)
            matched[in_b] = tgt_sorted[pos[in_b]] == tgt_starts_full[in_b]
            box_to_tgt_pos[full_bids[matched]] = tgt_order[pos[matched]].astype(
                np.int32
            )

        tbox_levels = np.empty(plan0.n_tboxes, dtype=np.int32)
        tbox_active_idx = np.empty(plan0.n_tboxes, dtype=np.int32)
        tgt_bids = np.flatnonzero(box_to_tgt_pos >= 0)
        if tgt_bids.size > 0:
            tp_arr = box_to_tgt_pos[tgt_bids]
            tbox_levels[tp_arr] = box_levels_host[tgt_bids].astype(np.int32, copy=False)
            tbox_active_idx[tp_arr] = box_to_active[tgt_bids]
        tbox_ext = float(root_extent) * (0.5 ** tbox_levels.astype(np.float64))

        active_bids = np.flatnonzero(box_to_active >= 0)
        active_src_levels = (
            np.unique(box_levels_host[active_bids]).astype(int).tolist()
            if active_bids.size > 0
            else []
        )
        active_tgt_levels = (
            np.unique(tbox_levels).astype(int).tolist()
            if tbox_levels.size > 0
            else []
        )

        tgt_pos_by_lev_dev: dict[int, cla.Array] = {}
        tgt_act_by_lev_dev: dict[int, cla.Array] = {}
        tgt_gidx_by_lev_dev: dict[int, cla.Array] = {}
        if not is_homogeneous:
            for lv in active_tgt_levels:
                pos_lv = np.flatnonzero(tbox_levels == lv).astype(np.int32)
                tgt_pos_by_lev_dev[lv] = cla.to_device(
                    queue, np.ascontiguousarray(pos_lv)
                )
                tgt_act_by_lev_dev[lv] = cla.to_device(
                    queue, np.ascontiguousarray(tbox_active_idx[pos_lv], dtype=np.int32)
                )
                tgt_gidx_by_lev_dev[lv] = cla.to_device(
                    queue, np.ascontiguousarray(tgt_gidx_c[pos_lv], dtype=np.int32)
                )

        oct_meta = _build_octant_butterfly_meta(queue, dim, q, self.dtype)

        # Source Chebyshev modal basis + optional oblique muted-bubble stripping
        modes_src = select_chebyshev_mode_indices(dim, q, cfg.source_truncation)
        mode_flat_idx = np.array(
            [sum(m[a] * int(strides[a]) for a in range(dim)) for m in modes_src],
            dtype=np.int32,
        )
        n_src_raw = len(modes_src)
        src_raw_par = [_mode_parity(m) for m in modes_src]
        all_deriv_alphas = list(dict.fromkeys([pk.total_deriv_alpha for pk in parsed_tgts]))

        use_strip = bool(cfg.strip_muted) and (
            is_homogeneous or len(active_src_levels) <= 1
        )
        if use_strip:
            if is_homogeneous:
                strip_sigma_hat: float | complex = 0.0
            else:
                b_single = float(root_extent) * (0.5 ** active_src_levels[0])
                strip_sigma_hat = (b_single * b_single) * sigma
            P_act, R_act, P_mut, U_mut_by_alpha = _strip_muted_bubbles_basis(
                dim,
                modes_src,
                pts_c_unit,
                sigma_hat=strip_sigma_hat,
                deriv_alphas=all_deriv_alphas,
                pde_kind=ref0.pde_kind,
                tensor_comps=ref0.tensor_comps,
                mu=ref0.mu,
                nu=ref0.nu,
            )
        else:
            eye_s = np.eye(n_src_raw, dtype=np.float64)
            P_act, R_act = eye_s, eye_s
            P_mut = np.zeros((0, n_src_raw), dtype=np.float64)
            U_mut_by_alpha = {
                a: np.zeros((n_q, 0), dtype=np.float64) for a in all_deriv_alphas
            }
        n_src = R_act.shape[1]

        V_axes = [chebvander(2.0 * pts_c_unit[a], q - 1) for a in range(dim)]
        V_src_raw = np.column_stack(
            [np.prod([V_axes[a][:, m[a]] for a in range(dim)], axis=0) for m in modes_src]
        )
        V_src = np.ascontiguousarray(V_src_raw @ R_act)

        # Build Sumpy's undifferentiated LinearPDEConformingVolumeTaylor target basis H_{deg_H}
        default_hd = _default_harm_deg(dim, q, ref0.pde_order)
        deg_H = default_hd if cfg.harm_deg is None else int(cfg.harm_deg)
        required_hd = _required_harm_deg(dim, q, ref0.pde_order)
        if required_hd is not None and deg_H < required_hd:
            msg = (
                f"PDE-conforming harm_deg={deg_H} is below the {dim}D accuracy "
                f"rule {required_hd} for quad_order={q}: the compressed "
                "List 1 then truncates smooth remainder content and its node "
                "error can exceed the plain tables' by orders of magnitude"
            )
            # Attribute the warning to the first frame outside the package.
            warnings.warn(
                msg,
                UserWarning,
                skip_file_prefixes=(_PACKAGE_DIR,),
            )
        loc_H = sel.LinearPDEConformingVolumeTaylorLocalExpansion(
            base_knl, deg_H, use_rscale=True
        )
        n_tgt_H = len(loc_H)
        if n_tgt_H > n_q:
            raise ValueError(
                f"PDE-conforming basis H_{deg_H} has {n_tgt_H} modes, exceeding "
                f"{q}^{dim}={n_q} Gauss-Legendre nodes; reduce harm_deg."
            )
        h_ids = list(loc_H.get_coefficient_identifiers())
        h_par = [_mode_parity(mi) for mi in h_ids]

        V_H_base_unit: np.ndarray | None = None
        P_H_base_unit: np.ndarray | None = None
        V_H_oct_unit_dev: _ParitySparseMatrixDev | None = None
        V_H_base_by_lev: dict[int, np.ndarray] = {}
        P_H_base_by_lev: dict[int, np.ndarray] = {}
        V_H_oct_by_lev_dev: dict[int, _ParitySparseMatrixDev] = {}

        if is_homogeneous:
            V_H_base_unit = probe_conforming_basis(
                loc_H, base_knl, pts_c_unit, deg_H, n_tgt_H, None, None
            )
            P_H_base_unit = _build_equilibrated_projector(
                V_H_base_unit, w_c_unit, deg_H, q, dim, col_parities=h_par
            )
            self._check_node_projection(V_H_base_unit, P_H_base_unit, deg_H)
            V_H_oct = _fold_modal_to_octant_matrix(V_H_base_unit, h_par, oct_meta)
            V_H_oct_unit_dev = _pack_parity_matrix(
                queue,
                V_H_oct.astype(self.dtype),
                tol=0.0,
                n_par_blocks=oct_meta.n_par,
            )
        else:
            for lv in active_tgt_levels:
                b_l = float(root_extent) * (0.5**lv)
                V_lv = probe_conforming_basis(
                    loc_H, base_knl, pts_c_unit, deg_H, n_tgt_H, b_l, lv
                )
                P_lv = _build_equilibrated_projector(
                    V_lv, w_c_unit, deg_H, q, dim, col_parities=h_par
                )
                self._check_node_projection(V_lv, P_lv, deg_H)
                V_H_base_by_lev[lv] = V_lv
                P_H_base_by_lev[lv] = P_lv
                V_lv_oct = _fold_modal_to_octant_matrix(V_lv, h_par, oct_meta)
                V_H_oct_by_lev_dev[lv] = _pack_parity_matrix(
                    queue,
                    V_lv_oct.astype(self.dtype),
                    tol=0.0,
                    n_par_blocks=oct_meta.n_par,
                )

        # Build local particular solutions u_p (and derivatives) for unit box or per active level
        S_up_unit_by_alpha: dict[tuple[int, ...], tuple[np.ndarray, np.ndarray]] = {}
        S_up_lev_by_alpha: dict[tuple[int, tuple[int, ...]], tuple[np.ndarray, np.ndarray]] = {}
        if is_homogeneous:
            up_map = _build_particular_solver_derivatives(
                dim,
                modes_src,
                pts_c_unit,
                sigma_hat=0.0,
                deriv_alphas=all_deriv_alphas,
                pde_kind=ref0.pde_kind,
                tensor_comps=ref0.tensor_comps,
                mu=ref0.mu,
                nu=ref0.nu,
            )
            for d_alpha, S_oh in up_map.items():
                S_act = np.ascontiguousarray(S_oh @ R_act)
                S_raw = (
                    np.ascontiguousarray(S_act @ P_act + U_mut_by_alpha[d_alpha] @ P_mut)
                    if P_mut.shape[0] > 0
                    else S_act
                )
                S_up_unit_by_alpha[d_alpha] = (S_act, S_raw)
        else:
            for lv in active_tgt_levels:
                b_l = float(root_extent) * (0.5**lv)
                s_hat = (b_l * b_l) * sigma
                up_map = _build_particular_solver_derivatives(
                    dim,
                    modes_src,
                    pts_c_unit,
                    sigma_hat=s_hat,
                    deriv_alphas=all_deriv_alphas,
                    pde_kind=ref0.pde_kind,
                    tensor_comps=ref0.tensor_comps,
                    mu=ref0.mu,
                    nu=ref0.nu,
                )
                for d_alpha, S_oh in up_map.items():
                    S_act = np.ascontiguousarray(S_oh @ R_act)
                    S_raw = (
                        np.ascontiguousarray(
                            S_act @ P_act + U_mut_by_alpha[d_alpha] @ P_mut
                        )
                        if P_mut.shape[0] > 0
                        else S_act
                    )
                    S_up_lev_by_alpha[(lv, d_alpha)] = (S_act, S_raw)

        # Precompute compressed List 1 and S_up operators for EVERY target kernel
        target_states: list[_TargetKernelState] = []
        total_table_bytes = 0
        total_table_dense_bytes = 0
        total_table_device_bytes = 0
        sw_tbl = np.ascontiguousarray(np.sqrt(w_c_unit[tbl_to_c]), dtype=np.float64)
        use_svd_attempt = (
            dim == 3 and q >= 8 and cfg.list1_svd_tol is not None
        )
        R_H_base_unit: np.ndarray | None = None
        R_H_base_by_lev: dict[int, np.ndarray] = {}
        if use_svd_attempt:
            if is_homogeneous:
                assert V_H_base_unit is not None
                R_H_base_unit = np.ascontiguousarray(
                    np.linalg.qr(V_H_base_unit, mode="r")
                )
            else:
                R_H_base_by_lev = {
                    lv: np.ascontiguousarray(np.linalg.qr(V_lv, mode="r"))
                    for lv, V_lv in V_H_base_by_lev.items()
                }
        for pk, (
            tables,
            orbit_meta,
            unpack_orbit_matrix,
            _policy,
            plan,
            _is_per_lev,
        ) in zip(parsed_tgts, per_knl_raw, strict=True):
            tbl0 = tables[0]
            tbl_ext0 = float(tbl0.source_box_extent)
            d_alpha = pk.total_deriv_alpha
            d_ord = pk.total_deriv_order
            d_sgn = pk.deriv_sign
            up_pow = pk.base_power - d_ord
            up_col_par = [p ^ pk.up_parity_flip for p in src_raw_par]

            # Build octant-folded S_up operators
            S_up_oct_unit: _ParitySparseMatrixDev | None = None
            tbox_up_scale_dev: cla.Array | None = None
            S_up_oct_by_lev: dict[int, _ParitySparseMatrixDev] = {}
            if is_homogeneous:
                _, S_raw_u = S_up_unit_by_alpha[d_alpha]
                S_oct = _fold_modal_to_octant_matrix(S_raw_u, up_col_par, oct_meta)
                S_up_oct_unit = _pack_parity_matrix(
                    queue,
                    S_oct.astype(self.dtype),
                    tol=0.0,
                    n_par_blocks=oct_meta.n_par,
                )
                tbox_up_scale_dev = cla.to_device(
                    queue,
                    (inv_scale_factor * d_sgn * (tbox_ext**up_pow)).astype(self.dtype),
                )
            else:
                for lv in active_tgt_levels:
                    b_l = float(root_extent) * (0.5**lv)
                    _, S_raw_lv = S_up_lev_by_alpha[(lv, d_alpha)]
                    S_scaled = (inv_scale_factor * d_sgn * (b_l**up_pow)) * S_raw_lv
                    S_oct_lv = _fold_modal_to_octant_matrix(
                        S_scaled, up_col_par, oct_meta
                    )
                    S_up_oct_by_lev[lv] = _pack_parity_matrix(
                        queue,
                        S_oct_lv.astype(self.dtype),
                        tol=0.0,
                        n_par_blocks=oct_meta.n_par,
                    )

            # Compress active List 1 cases onto undifferentiated H_{deg_H}
            pair_case_host = plan.pair_case_dev.get(queue=queue)
            pair_mat_host = plan.pair_mat_id_dev.get(queue=queue)
            pair_scale_host = plan.pair_scale_dev.get(queue=queue)
            csr_starts_host = plan.csr_starts_dev.get(queue=queue)
            n_orbits = int(orbit_meta.n_orbits)

            if plan.n_pairs > 0:
                pair_tlev = (pair_mat_host[: plan.n_pairs] // n_orbits).astype(
                    np.int64, copy=False
                )
                pair_case_sub = pair_case_host[: plan.n_pairs].astype(
                    np.int64, copy=False
                )
                if is_homogeneous:
                    pair_tgt_lv = np.zeros(plan.n_pairs, dtype=np.int64)
                else:
                    row_lens = np.diff(csr_starts_host)
                    pair_tgt_lv = np.repeat(tbox_levels, row_lens).astype(
                        np.int64, copy=False
                    )
                c_span = max(int(pair_case_sub.max()) + 1, 1)
                lv_span = max(int(pair_tgt_lv.max()) + 1, 1)
                packed = (pair_tlev * lv_span + pair_tgt_lv) * c_span + pair_case_sub
                max_key = int(packed.max())
                if max_key < 1_000_000:
                    present = np.bincount(packed, minlength=max_key + 1) > 0
                    uniq_packed = np.flatnonzero(present)
                    lut = np.empty(max_key + 1, dtype=np.int32)
                    lut[uniq_packed] = np.arange(uniq_packed.size, dtype=np.int32)
                    pair_comp_cid = np.ascontiguousarray(lut[packed], dtype=np.int32)
                else:
                    uniq_packed, inv = np.unique(packed, return_inverse=True)
                    pair_comp_cid = np.ascontiguousarray(inv, dtype=np.int32)
                u_c = uniq_packed % c_span
                u_rem = uniq_packed // c_span
                u_tlv = u_rem % lv_span
                u_tl = u_rem // lv_span
                unique_keys: list[tuple[int, int, int]] = [
                    (int(tl), int(tlv), int(c))
                    for tl, tlv, c in zip(
                        u_tl.tolist(), u_tlv.tolist(), u_c.tolist(), strict=True
                    )
                ]
            else:
                unique_keys = [(0, active_tgt_levels[0] if active_tgt_levels else 0, 0)]
                pair_comp_cid = np.zeros(0, dtype=np.int32)

            # Orbit-by-orbit projection directly into dense cases and/or
            # orbit-level low-rank SVD factors: only ONE (n_q, n_q) canonical
            # orbit matrix is ever materialized at a time.
            n_comp_cases = len(unique_keys)
            self_cids = {
                cid
                for cid, cv in enumerate(tbl0.interaction_case_vecs)
                if all(int(v) == 0 for v in cv)
            }
            keys_by_orbit: dict[tuple[int, int], list[tuple[int, int, int]]] = {}
            for idx_k, (tlev, tgt_lv, cid) in enumerate(unique_keys):
                oid = int(orbit_meta.case_to_orbit[cid])
                keys_by_orbit.setdefault((tlev, oid), []).append((idx_k, tgt_lv, cid))

            tf_kind = resolve_transform_kind(queue, cfg.transform)[0]
            use_gpu_orbit_gemm = (
                tf_kind == "gpu"
                and bool(int(queue.device.type) & int(cl.device_type.GPU))
                and int(getattr(queue.device, "max_work_group_size", 0)) >= 512
                and n_q >= 216
            )

            dense_cases_host: dict[int, np.ndarray] = {}
            svd_factors_host: dict[int, tuple[np.ndarray, np.ndarray]] = {}
            T_cases_T_host: np.ndarray | None
            if use_svd_attempt:
                T_cases_T_host = None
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
                    T_cases_T_host=None,
                    use_gpu_gemm=use_gpu_orbit_gemm,
                    sw_tbl=sw_tbl,
                    R_H_base_unit=R_H_base_unit,
                    R_H_base_by_lev=R_H_base_by_lev,
                    svd_tol=cfg.list1_svd_tol,
                    svd_rank_ratio=cfg.list1_svd_rank_ratio,
                    svd_factors_out=svd_factors_host,
                    dense_cases_out=dense_cases_host,
                    n_tgt_H_override=n_tgt_H,
                    out_dtype_override=self.dtype,
                )
                if not svd_factors_host:
                    T_cases_T_host = np.empty(
                        (n_comp_cases, n_src, n_tgt_H), dtype=self.dtype
                    )
                    for idx_k, arr in dense_cases_host.items():
                        T_cases_T_host[idx_k] = arr
                    dense_cases_host.clear()
            else:
                T_cases_T_host = np.empty(
                    (n_comp_cases, n_src, n_tgt_H), dtype=self.dtype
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
                )

            case_dense_bytes = n_src * n_tgt_H * int(self.dtype.itemsize)
            table_dense_bytes_k = n_comp_cases * case_dense_bytes
            if svd_factors_host:
                table_bytes_k = len(dense_cases_host) * case_dense_bytes + sum(
                    int(u.nbytes + v.nbytes)
                    for u, v in svd_factors_host.values()
                )
            else:
                assert T_cases_T_host is not None
                table_bytes_k = int(T_cases_T_host.nbytes)

            # 2D Laplace rank-1 log displacement (only for undifferentiated 2D Laplace)
            disp_w_src_dev: cla.Array | None = None
            disp_source_factor_dev: cla.Array | None = None
            if plan.disp_source_factor_dev is not None:
                assert V_H_base_unit is not None
                v0 = (
                    complex(V_H_base_unit[0, 0])
                    if self.dtype.kind == "c"
                    else float(V_H_base_unit[0, 0])
                )
                if not np.allclose(V_H_base_unit[:, 0], v0, rtol=1e-12, atol=1e-13):
                    raise RuntimeError(
                        "Expected mode 0 of Sumpy LinearPDEConforming basis to be constant"
                    )
                int_V_src = (inv_scale_factor * (tbl_ext0**dim) / v0) * (
                    w_c_unit @ V_src
                )
                disp_w_src_dev = cla.to_device(
                    queue, np.ascontiguousarray(int_V_src, dtype=self.dtype)
                )
                disp_source_factor_dev = cla.to_device(
                    queue,
                    plan.disp_source_factor_dev.get(queue=queue).astype(self.dtype),
                )

            pair_scale_cast = np.ascontiguousarray(
                pair_scale_host[: plan.n_pairs].astype(self.dtype)
            )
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

            if self._use_fp16_storage:
                # Pack dense List 1 case matrices per harmonic column into
                # 2-byte IEEE-754 binary16 (uint16) + per-column float32 scales
                # (~4x smaller than FP64 while preserving accuracy across
                # equilibrated harmonic columns spanning 10^8 dynamic range).
                dense_map: dict[int, np.ndarray]
                if svd_factors_host:
                    dense_map = dense_cases_host
                else:
                    assert T_cases_T_host is not None
                    dense_map = {
                        cid: T_cases_T_host[cid] for cid in range(n_comp_cases)
                    }
                bits_host_k: dict[int, np.ndarray] = {}
                scales_host_k: dict[int, np.ndarray] = {}
                fp16_dense_bytes = 0
                for cid, arr in dense_map.items():
                    f16_t, sc_col = per_box_rescale(
                        np.ascontiguousarray(arr.T, dtype=np.float32)
                    )
                    b_u16 = np.ascontiguousarray(f16_t.T.view(np.uint16))
                    bits_host_k[cid] = b_u16
                    scales_host_k[cid] = sc_col
                    fp16_dense_bytes += int(b_u16.nbytes + sc_col.nbytes)
                svd_bytes_k = sum(
                    int(u.nbytes + v.nbytes)
                    for u, v in svd_factors_host.values()
                )
                table_bytes_k = fp16_dense_bytes + svd_bytes_k
                total_table_bytes += table_bytes_k
                total_table_dense_bytes += table_dense_bytes_k
                use_stream = table_bytes_k > int(cfg.list1_stream_threshold_bytes)

                stream_tile_b = (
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
                pair_sbox_host = plan.pair_sbox_dev.get(queue=queue)[: plan.n_pairs]
                stream_plan = build_pde_list1_stream_plan(
                    queue,
                    csr_starts_host,
                    pair_sbox_host,
                    pair_comp_cid,
                    pair_scale_cast,
                    tile_b=stream_tile_b,
                )
                if use_stream:
                    T_cases_fp16_bits = dict(bits_host_k)
                    T_cases_fp16_scales = dict(scales_host_k)
                else:
                    T_cases_fp16_bits = {
                        cid: cla.to_device(queue, b_u16)
                        for cid, b_u16 in bits_host_k.items()
                    }
                    T_cases_fp16_scales = {
                        cid: cla.to_device(queue, sc_a)
                        for cid, sc_a in scales_host_k.items()
                    }
                    total_table_device_bytes += fp16_dense_bytes
                if svd_factors_host:
                    ranks_k = {
                        cid: int(uv[0].shape[1])
                        for cid, uv in svd_factors_host.items()
                    }
                    dense_cids_k = frozenset(dense_map.keys())
                    if use_stream:
                        svd_factors = PDEList1SVDFactors(
                            ranks=ranks_k,
                            factors_host=svd_factors_host,
                            factors_dev=None,
                            dense_case_ids=dense_cids_k,
                            n_src=n_src,
                            n_tgt=n_tgt_H,
                            total_dense_bytes=table_dense_bytes_k,
                            total_effective_bytes=table_bytes_k,
                        )
                    else:
                        factors_dev_k = {
                            cid: (
                                cla.to_device(queue, u_c),
                                cla.to_device(queue, v_c),
                            )
                            for cid, (u_c, v_c) in svd_factors_host.items()
                        }
                        svd_factors = PDEList1SVDFactors(
                            ranks=ranks_k,
                            factors_host=None,
                            factors_dev=factors_dev_k,
                            dense_case_ids=dense_cids_k,
                            n_src=n_src,
                            n_tgt=n_tgt_H,
                            total_dense_bytes=table_dense_bytes_k,
                            total_effective_bytes=table_bytes_k,
                        )
                        total_table_device_bytes += svd_bytes_k
                        svd_factors_host.clear()
                dense_cases_host.clear()
                T_cases_T_host = None
                compact_plan = _PDEList1Plan(
                    n_active_boxes=plan.n_active_boxes,
                    n_tboxes=plan.n_tboxes,
                    n_pairs=plan.n_pairs,
                    csr_starts_dev=(
                        plan.csr_starts_dev if disp_w_src_dev is not None else None
                    ),
                    pair_sbox_dev=(
                        plan.pair_sbox_dev if disp_w_src_dev is not None else None
                    ),
                )
            else:
                total_table_bytes += table_bytes_k
                total_table_dense_bytes += table_dense_bytes_k
                use_stream = table_bytes_k > int(cfg.list1_stream_threshold_bytes)

                if svd_factors_host:
                    ranks_k = {
                        cid: int(uv[0].shape[1])
                        for cid, uv in svd_factors_host.items()
                    }
                    dense_cids_k = frozenset(dense_cases_host.keys())
                    stream_tile_b = (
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
                    pair_sbox_host = plan.pair_sbox_dev.get(queue=queue)[: plan.n_pairs]
                    stream_plan = build_pde_list1_stream_plan(
                        queue,
                        csr_starts_host,
                        pair_sbox_host,
                        pair_comp_cid,
                        pair_scale_cast,
                        tile_b=stream_tile_b,
                    )
                    if use_stream:
                        T_cases_T_keep = dense_cases_host
                        svd_factors = PDEList1SVDFactors(
                            ranks=ranks_k,
                            factors_host=svd_factors_host,
                            factors_dev=None,
                            dense_case_ids=dense_cids_k,
                            n_src=n_src,
                            n_tgt=n_tgt_H,
                            total_dense_bytes=table_dense_bytes_k,
                            total_effective_bytes=table_bytes_k,
                        )
                    else:
                        T_cases_T_dev = {
                            cid: cla.to_device(queue, arr)
                            for cid, arr in dense_cases_host.items()
                        }
                        factors_dev_k = {
                            cid: (
                                cla.to_device(queue, u_c),
                                cla.to_device(queue, v_c),
                            )
                            for cid, (u_c, v_c) in svd_factors_host.items()
                        }
                        svd_factors = PDEList1SVDFactors(
                            ranks=ranks_k,
                            factors_host=None,
                            factors_dev=factors_dev_k,
                            dense_case_ids=dense_cids_k,
                            n_src=n_src,
                            n_tgt=n_tgt_H,
                            total_dense_bytes=table_dense_bytes_k,
                            total_effective_bytes=table_bytes_k,
                        )
                        total_table_device_bytes += table_bytes_k
                        dense_cases_host.clear()
                        svd_factors_host.clear()
                    compact_plan = _PDEList1Plan(
                        n_active_boxes=plan.n_active_boxes,
                        n_tboxes=plan.n_tboxes,
                        n_pairs=plan.n_pairs,
                        csr_starts_dev=(
                            plan.csr_starts_dev if disp_w_src_dev is not None else None
                        ),
                        pair_sbox_dev=(
                            plan.pair_sbox_dev if disp_w_src_dev is not None else None
                        ),
                    )
                elif use_stream:
                    assert T_cases_T_host is not None
                    T_cases_T_keep = T_cases_T_host
                    stream_tile_b = (
                        _choose_gpu_stream_tile_b(
                            queue,
                            n_tgt_H,
                            self.dtype,
                            n_src=n_src,
                            gemm_threshold_bytes=cfg.list1_stream_gemm_threshold_bytes,
                        )
                        if tf_kind == "gpu"
                        else 1
                    )
                    pair_sbox_host = plan.pair_sbox_dev.get(queue=queue)[: plan.n_pairs]
                    stream_plan = build_pde_list1_stream_plan(
                        queue,
                        csr_starts_host,
                        pair_sbox_host,
                        pair_comp_cid,
                        pair_scale_cast,
                        tile_b=stream_tile_b,
                    )
                    compact_plan = _PDEList1Plan(
                        n_active_boxes=plan.n_active_boxes,
                        n_tboxes=plan.n_tboxes,
                        n_pairs=plan.n_pairs,
                        csr_starts_dev=(
                            plan.csr_starts_dev if disp_w_src_dev is not None else None
                        ),
                        pair_sbox_dev=(
                            plan.pair_sbox_dev if disp_w_src_dev is not None else None
                        ),
                    )
                else:
                    assert T_cases_T_host is not None
                    T_cases_T_dev = cla.to_device(queue, T_cases_T_host)
                    total_table_device_bytes += int(T_cases_T_dev.nbytes)
                    del T_cases_T_host
                    if tf_kind == "gpu":
                        pair_sbox_host = plan.pair_sbox_dev.get(queue=queue)[
                            : plan.n_pairs
                        ]
                        if n_src <= 144 and n_tgt_H <= 64:
                            gpu_plan = build_pde_list1_gpu_plan(
                                queue,
                                csr_starts_host,
                                pair_sbox_host,
                                pair_comp_cid,
                                pair_scale_cast,
                            )
                        else:
                            gpu_tile_b = _choose_gpu_stream_tile_b(
                                queue, n_tgt_H, self.dtype
                            )
                            cpu_plan = build_pde_list1_cpu_plan(
                                queue,
                                csr_starts_host,
                                pair_sbox_host,
                                pair_comp_cid,
                                pair_scale_cast,
                                tile_b=gpu_tile_b,
                            )
                    elif n_tgt_H >= 64:
                        pair_sbox_host = plan.pair_sbox_dev.get(queue=queue)[
                            : plan.n_pairs
                        ]
                        cpu_plan = build_pde_list1_cpu_plan(
                            queue,
                            csr_starts_host,
                            pair_sbox_host,
                            pair_comp_cid,
                            pair_scale_cast,
                        )
                    pair_cid_dev = cla.to_device(queue, pair_comp_cid)
                    pair_scale_dev = cla.to_device(queue, pair_scale_cast)
                    compact_plan = _PDEList1Plan(
                        n_active_boxes=plan.n_active_boxes,
                        n_tboxes=plan.n_tboxes,
                        n_pairs=plan.n_pairs,
                        csr_starts_dev=plan.csr_starts_dev,
                        pair_sbox_dev=plan.pair_sbox_dev,
                    )

            target_states.append(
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
                )
            )

        compact_plan0 = target_states[0].plan
        self.dim = dim
        self.q = q
        self.n_q = n_q
        self.n_src = n_src
        self.n_src_raw = n_src_raw
        self.n_tgt_H = n_tgt_H
        self.harm_deg = deg_H
        self.is_homogeneous = is_homogeneous
        self.pde_kind = ref0.pde_kind
        self.n_target_kernels = len(target_states)
        self.n_comp_cases = target_states[0].n_comp_cases
        self.plan = compact_plan0
        self.table_bytes = total_table_bytes
        self.table_dense_bytes = total_table_dense_bytes
        self.table_device_bytes = total_table_device_bytes
        self.uses_streamed_list1 = any(
            st.T_cases_T_host is not None
            or (st.svd_factors is not None and st.svd_factors.factors_host is not None)
            or (
                st.T_cases_fp16_bits is not None
                and any(
                    isinstance(v, np.ndarray) for v in st.T_cases_fp16_bits.values()
                )
            )
            for st in target_states
        )
        self.uses_svd_list1 = any(
            st.svd_factors is not None and bool(st.svd_factors.ranks)
            for st in target_states
        )
        self.svd_case_ranks: dict[int, int] = (
            dict(target_states[0].svd_factors.ranks)
            if target_states[0].svd_factors is not None
            else {}
        )
        self._target_states = target_states
        self._parsed_tgts = parsed_tgts
        self._active_src_levels = active_src_levels
        self._active_tgt_levels = active_tgt_levels
        self._oct_meta = oct_meta
        self._box_to_active = box_to_active
        self._box_to_tgt_pos = box_to_tgt_pos
        self._tbox_active_dev = cla.to_device(queue, tbox_active_idx)
        max_range = max(compact_plan0.n_tboxes, compact_plan0.n_active_boxes, 1)
        self._box_range_dev = cla.to_device(
            queue, np.arange(max_range, dtype=np.int32)
        )
        self._box_range_slices: dict[int, cla.Array] = {
            compact_plan0.n_tboxes: self._box_range_dev[: compact_plan0.n_tboxes],
            compact_plan0.n_active_boxes: self._box_range_dev[
                : compact_plan0.n_active_boxes
            ],
        }
        self._tgt_pos_by_lev_dev = tgt_pos_by_lev_dev
        self._tgt_act_by_lev_dev = tgt_act_by_lev_dev
        self._tgt_gidx_by_lev_dev = tgt_gidx_by_lev_dev
        self._tgt_gidx_c_host = tgt_gidx_c
        self._box_gidx_c_dev = cla.to_device(queue, box_gidx_c)
        self._tgt_gidx_c_dev = (
            self._box_gidx_c_dev
            if np.array_equal(tgt_gidx_c, box_gidx_c)
            else cla.to_device(queue, tgt_gidx_c)
        )
        c1d_h = np.ascontiguousarray(C_gl_to_cheb_1d, dtype=self.dtype)
        c1d_dev = attach_transposed_2d_cache(
            queue, cla.to_device(queue, c1d_h), host_mat=c1d_h
        )
        self._c1d_dev = tuple([c1d_dev] * dim)
        C_gl_to_cheb_weighted_1d = np.ascontiguousarray(
            C_gl_to_cheb_1d / w_1d[None, :], dtype=self.dtype
        )
        c1d_w_dev = attach_transposed_2d_cache(
            queue,
            cla.to_device(queue, C_gl_to_cheb_weighted_1d),
            host_mat=C_gl_to_cheb_weighted_1d,
        )
        self._c1d_weighted_dev = tuple([c1d_w_dev] * dim)
        self._mode_flat_idx_dev = cla.to_device(queue, mode_flat_idx)
        self._p_act_parity = (
            _pack_parity_matrix(queue, np.ascontiguousarray(P_act, dtype=self.dtype))
            if use_strip and n_src < n_src_raw
            else None
        )
        self._V_H_oct_unit_dev = V_H_oct_unit_dev
        self._V_H_oct_by_lev_dev = V_H_oct_by_lev_dev

        # Compact per-box inverse volumes & 1D inverse GL weights (O(n_boxes + n_q),
        # eliminating 16-32 B/DOF persistent O(N) _inv_w_tree_dev/_active_src_mask_dev).
        act_inv_vol = np.zeros(compact_plan0.n_active_boxes, dtype=np.float64)
        if active_bids.size > 0:
            ai_arr = box_to_active[active_bids]
            b_l_arr = float(root_extent) * (
                0.5 ** box_levels_host[active_bids].astype(np.float64)
            )
            act_inv_vol[ai_arr] = 1.0 / (b_l_arr**dim)
        self._act_inv_vol_f64_dev = cla.to_device(
            queue, np.ascontiguousarray(act_inv_vol, dtype=np.float64)
        )
        self._act_inv_vol_dev = (
            self._act_inv_vol_f64_dev
            if self.dtype == np.float64
            else cla.to_device(
                queue, np.ascontiguousarray(act_inv_vol, dtype=self.dtype)
            )
        )
        self._inv_w_unit_f64_dev = cla.to_device(
            queue, np.ascontiguousarray(1.0 / w_c_unit, dtype=np.float64)
        )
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
                inv_w_box = (
                    self._act_inv_vol_host[:, None]
                    * (1.0 / self._w_c_unit_host)[None, :]
                ).astype(self.dtype, copy=False)
                inv_w_tree[self._box_gidx_c_host] = inv_w_box
            self._inv_w_tree_host_cache = inv_w_tree
        return self._inv_w_tree_host_cache

    def _encode_src_modes(
        self, values_tree_dev: cla.Array, *, is_weighted: bool
    ) -> tuple[cla.Array, cla.Array, cl.Event]:
        """Separable :math:`O(q^{d+1})` 1D Chebyshev transform returning ``(src_raw, src_act, evt)``."""
        queue = self.wrangler.queue
        tf = self.config.transform
        alloc = self._mem_pool
        n_act = self.plan.n_active_boxes
        q_shape = (self.q,) * self.dim

        f_flat, evt = gather_leaf_particles(
            queue,
            values_tree_dev.reshape(1, int(values_tree_dev.size)),
            self._box_gidx_c_dev,
            weights_dev=None,
            transform=tf,
            allocator=alloc,
        )
        if self._use_fp16_storage and n_act > 0:
            if np.dtype(f_flat.dtype) == np.dtype(np.float32):
                f_f32 = f_flat
                wait_f = [evt]
            else:
                evt.wait()
                f_f32 = f_flat.with_queue(queue).astype(np.float32, queue=queue)
                wait_f = list(getattr(f_f32, "events", ())) or None
            bits_f, sc_f, evt = per_box_rescale_device(
                queue,
                f_f32.reshape(n_act, self.n_q),
                transform=tf,
                wait_for=wait_f,
                allocator=alloc,
            )
            del f_flat, f_f32
            f_flat, evt = per_box_unscale_device(
                queue,
                bits_f,
                sc_f,
                transform=tf,
                wait_for=[evt],
                allocator=alloc,
            )
            del bits_f, sc_f
        elif self._use_fp16_complex_leaf and n_act > 0:
            evt.wait()
            f_h = f_flat.get(queue=queue).reshape(n_act, self.n_q)
            del f_flat
            r_bits, r_sc, ev_r = per_box_rescale_device(
                queue,
                np.ascontiguousarray(f_h.real, dtype=np.float32),
                transform=tf,
                allocator=alloc,
            )
            i_bits, i_sc, ev_i = per_box_rescale_device(
                queue,
                np.ascontiguousarray(f_h.imag, dtype=np.float32),
                transform=tf,
                allocator=alloc,
            )
            r_rec, ev_r = per_box_unscale_device(
                queue, r_bits, r_sc, transform=tf, wait_for=[ev_r], allocator=alloc
            )
            i_rec, ev_i = per_box_unscale_device(
                queue, i_bits, i_sc, transform=tf, wait_for=[ev_i], allocator=alloc
            )
            ev_r.wait()
            ev_i.wait()
            f_c64 = (
                r_rec.get(queue=queue) + 1j * i_rec.get(queue=queue)
            ).astype(np.complex64, copy=False)
            del r_bits, r_sc, i_bits, i_sc, r_rec, i_rec
            f_flat = cla.to_device(queue, np.ascontiguousarray(f_c64))
            evt = cl.enqueue_marker(queue)
        elif np.dtype(f_flat.dtype) != self.dtype:
            evt.wait()
            f_flat = f_flat.with_queue(queue).astype(self.dtype, queue=queue)
            evt = cl.enqueue_marker(
                queue, wait_for=getattr(f_flat, "events", None) or None
            )

        f_nd = f_flat.reshape(n_act, *q_shape)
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
            queue, (n_act, self.n_src_raw), dtype=self.dtype, allocator=alloc
        )
        evt = run_extract_modes(
            queue,
            cheb_nd.reshape(n_act, self.n_q),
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
            queue, (n_act, self.n_src), dtype=self.dtype, allocator=alloc
        )
        evt = self._run_parity_matvec(
            src_raw,
            self._p_act_parity,
            src_act,
            n_boxes=n_act,
            accumulate=False,
            wait_for=[evt],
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
        if src_idx_dev is not None:
            src_idx = src_idx_dev
        else:
            src_idx = self._box_range_slices.get(n_boxes)
            if src_idx is None:
                src_idx = self._box_range_dev[:n_boxes]
                self._box_range_slices[n_boxes] = src_idx
        if dst_idx_dev is not None:
            dst_idx = dst_idx_dev
        else:
            dst_idx = self._box_range_slices.get(n_boxes)
            if dst_idx is None:
                dst_idx = self._box_range_dev[:n_boxes]
                self._box_range_slices[n_boxes] = dst_idx
        return run_parity_matvec(
            self.wrangler.queue,
            x_dev,
            pmat,
            out_dev,
            src_idx_dev=src_idx,
            dst_idx_dev=dst_idx,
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
        wait_for: list[cl.Event] | None = None,
    ) -> cl.Event:
        """Reconstruct ``q^d`` GL nodes from positive-octant parity sectors and scatter."""
        return run_octant_butterfly_scatter(
            self.wrangler.queue,
            y_oct_dev,
            self._oct_meta,
            tgt_gidx_dev if tgt_gidx_dev is not None else self._tgt_gidx_c_dev,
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
            int,
            tuple[cla.Array, _ParitySparseMatrixDev, cla.Array, cla.Array | None],
        ]
        | None,
        wait_for: list[cl.Event],
    ) -> cl.Event:
        """Decode ``u_H (n_tboxes, n_tgt_H)`` (plus optional per-level tail) into ``pot_dev``."""
        queue = self.wrangler.queue
        alloc = self._mem_pool
        om = self._oct_meta
        plan = self.plan
        evt = cl.enqueue_marker(queue, wait_for=wait_for)

        if self.is_homogeneous:
            assert self._V_H_oct_unit_dev is not None
            y_oct_h = cla.empty(
                queue,
                (plan.n_tboxes, om.n_par * om.n_oct),
                dtype=self.dtype,
                allocator=alloc,
            )
            evt = self._run_parity_matvec(
                u_H,
                self._V_H_oct_unit_dev,
                y_oct_h,
                n_boxes=plan.n_tboxes,
                accumulate=False,
                wait_for=[evt],
            )
            if extra_tail_by_lev:
                for tail_in, tail_pmat, tgt_pos_dev, _ in extra_tail_by_lev.values():
                    n_lv = int(tgt_pos_dev.size)
                    evt = self._run_parity_matvec(
                        tail_in,
                        tail_pmat,
                        y_oct_h,
                        n_boxes=n_lv,
                        src_idx_dev=self._box_range_dev[:n_lv],
                        dst_idx_dev=tgt_pos_dev,
                        accumulate=True,
                        wait_for=[evt],
                    )
            evt = self._run_octant_butterfly_scatter(
                y_oct_h, pot_dev, accumulate=accumulate, wait_for=[evt]
            )
            del y_oct_h
            return evt

        # Parameterized PDE: decode each active target level with its own V_H_oct_by_lev[lv]
        for lv in self._active_tgt_levels:
            if extra_tail_by_lev and lv in extra_tail_by_lev:
                tail_in, tail_pmat, tgt_pos_lv, tgt_gidx_lv = extra_tail_by_lev[lv]
            else:
                tail_in, tail_pmat = None, None
                tgt_pos_lv = self._tgt_pos_by_lev_dev[lv]
                tgt_gidx_lv = self._tgt_gidx_by_lev_dev[lv]
            n_lv = int(tgt_pos_lv.size)
            y_oct_lv = cla.empty(
                queue,
                (n_lv, om.n_par * om.n_oct),
                dtype=self.dtype,
                allocator=alloc,
            )
            evt = self._run_parity_matvec(
                u_H,
                self._V_H_oct_by_lev_dev[lv],
                y_oct_lv,
                n_boxes=n_lv,
                src_idx_dev=tgt_pos_lv,
                dst_idx_dev=self._box_range_dev[:n_lv],
                accumulate=False,
                wait_for=[evt],
            )
            if tail_in is not None and tail_pmat is not None:
                evt = self._run_parity_matvec(
                    tail_in,
                    tail_pmat,
                    y_oct_lv,
                    n_boxes=n_lv,
                    accumulate=True,
                    wait_for=[evt],
                )
            evt = self._run_octant_butterfly_scatter(
                y_oct_lv,
                pot_dev,
                accumulate=accumulate,
                tgt_gidx_dev=tgt_gidx_lv,
                wait_for=[evt],
            )
            del y_oct_lv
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
        queue = self.wrangler.queue
        alloc = self._mem_pool
        om = self._oct_meta
        plan = st.plan
        tf = self.config.transform

        # 1. Online local particular solution u_p via octant-folded parity matvec + butterfly
        if self.is_homogeneous:
            assert st.S_up_oct_unit is not None
            y_oct_up = cla.empty(
                queue,
                (plan.n_tboxes, om.n_par * om.n_oct),
                dtype=self.dtype,
                allocator=alloc,
            )
            evt = self._run_parity_matvec(
                src_raw_dev,
                st.S_up_oct_unit,
                y_oct_up,
                n_boxes=plan.n_tboxes,
                src_idx_dev=self._tbox_active_dev,
                dst_idx_dev=self._box_range_dev[: plan.n_tboxes],
                box_scale_dev=st.tbox_up_scale_dev,
                accumulate=False,
                wait_for=[evt],
            )
            evt = self._run_octant_butterfly_scatter(
                y_oct_up, pot_dev, accumulate=False, wait_for=[evt]
            )
            del y_oct_up
        else:
            for lv in self._active_tgt_levels:
                tgt_act_lv = self._tgt_act_by_lev_dev[lv]
                tgt_gidx_lv = self._tgt_gidx_by_lev_dev[lv]
                n_lv = int(tgt_act_lv.size)
                y_oct_up = cla.empty(
                    queue,
                    (n_lv, om.n_par * om.n_oct),
                    dtype=self.dtype,
                    allocator=alloc,
                )
                evt = self._run_parity_matvec(
                    src_raw_dev,
                    st.S_up_oct_by_lev[lv],
                    y_oct_up,
                    n_boxes=n_lv,
                    src_idx_dev=tgt_act_lv,
                    dst_idx_dev=self._box_range_dev[:n_lv],
                    accumulate=False,
                    wait_for=[evt],
                )
                evt = self._run_octant_butterfly_scatter(
                    y_oct_up,
                    pot_dev,
                    accumulate=False,
                    tgt_gidx_dev=tgt_gidx_lv,
                    wait_for=[evt],
                )
                del y_oct_up

        # 2. Compressed List 1 CSR into undifferentiated H_{deg_H}
        box_disp_mass: cla.Array | None = None
        if st.disp_w_src_dev is not None:
            assert st.disp_source_factor_dev is not None
            box_disp_mass = cla.empty(
                queue, (plan.n_active_boxes,), dtype=self.dtype, allocator=alloc
            )
            evt = run_box_disp_mass(
                queue,
                src_act_dev,
                st.disp_w_src_dev,
                st.disp_source_factor_dev,
                box_disp_mass,
                transform=tf,
                wait_for=[evt],
            )

        if st.stream_plan is not None:
            u_H_full = cla.empty(
                queue,
                (plan.n_tboxes + st.stream_plan.pad_rows, self.n_tgt_H),
                dtype=self.dtype,
                allocator=alloc,
            )
            if (
                st.T_cases_fp16_bits is not None
                and st.T_cases_fp16_scales is not None
            ):
                evt = run_fp16_case_list1(
                    queue,
                    src_act_dev,
                    st.T_cases_fp16_bits,
                    st.T_cases_fp16_scales,
                    st.stream_plan,
                    u_H_full,
                    svd_factors=st.svd_factors,
                    box_disp_mass_dev=box_disp_mass,
                    csr_starts_dev=plan.csr_starts_dev,
                    pair_sbox_dev=plan.pair_sbox_dev,
                    n_pairs=plan.n_pairs,
                    transform=tf,
                    allocator=alloc,
                    wait_for=[evt],
                )
            elif st.T_cases_T_host is not None or (
                st.svd_factors is not None and st.svd_factors.factors_host is not None
            ):
                evt = run_streamed_list1(
                    queue,
                    src_act_dev,
                    st.T_cases_T_host,
                    st.stream_plan,
                    u_H_full,
                    svd_factors=st.svd_factors,
                    box_disp_mass_dev=box_disp_mass,
                    csr_starts_dev=plan.csr_starts_dev,
                    pair_sbox_dev=plan.pair_sbox_dev,
                    n_pairs=plan.n_pairs,
                    transform=tf,
                    gemm_threshold_bytes=self.config.list1_stream_gemm_threshold_bytes,
                    allocator=alloc,
                    wait_for=[evt],
                )
            elif st.svd_factors is not None:
                evt = run_resident_hybrid_list1(
                    queue,
                    src_act_dev,
                    st.T_cases_T_dev,
                    st.stream_plan,
                    u_H_full,
                    svd_factors=st.svd_factors,
                    box_disp_mass_dev=box_disp_mass,
                    csr_starts_dev=plan.csr_starts_dev,
                    pair_sbox_dev=plan.pair_sbox_dev,
                    n_pairs=plan.n_pairs,
                    transform=tf,
                    gemm_threshold_bytes=self.config.list1_stream_gemm_threshold_bytes,
                    allocator=alloc,
                    wait_for=[evt],
                )
            else:
                assert isinstance(st.T_cases_T_dev, cla.Array)
                evt = run_resident_case_list1_gpu(
                    queue,
                    src_act_dev,
                    st.T_cases_T_dev,
                    st.stream_plan,
                    u_H_full,
                    box_disp_mass_dev=box_disp_mass,
                    csr_starts_dev=plan.csr_starts_dev,
                    pair_sbox_dev=plan.pair_sbox_dev,
                    n_pairs=plan.n_pairs,
                    wait_for=[evt],
                )
            u_H = u_H_full[: plan.n_tboxes]
        else:
            assert isinstance(st.T_cases_T_dev, cla.Array)
            assert plan.csr_starts_dev is not None
            assert plan.pair_sbox_dev is not None
            assert st.pair_cid_dev is not None
            assert st.pair_scale_dev is not None
            u_H = cla.empty(
                queue, (plan.n_tboxes, self.n_tgt_H), dtype=self.dtype, allocator=alloc
            )
            evt = run_compressed_list1_csr(
                queue,
                src_act_dev,
                st.T_cases_T_dev,
                plan.csr_starts_dev,
                plan.pair_sbox_dev,
                st.pair_cid_dev,
                st.pair_scale_dev,
                u_H,
                n_pairs=plan.n_pairs,
                box_disp_mass_dev=box_disp_mass,
                gpu_plan=st.gpu_plan,
                cpu_plan=st.cpu_plan,
                transform=tf,
                wait_for=[evt],
            )
        if box_disp_mass is not None:
            del box_disp_mass

        if defer_decode:
            u_H.add_event(evt)
            return u_H, evt

        evt = self._decode_u_H_to_pot(
            u_H,
            pot_dev,
            accumulate=True,
            extra_tail_by_lev=None,
            wait_for=[evt],
        )
        del u_H
        return None, evt

    def clear_transient_state(self) -> None:
        """Drop any cached per-pass buffers and release held pool VRAM."""
        self._pending_h_accum = None
        self._cached_src_raw = None
        self._cached_src_act = None
        self._mem_pool.free_held()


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

        counts = tree.box_target_counts_nonchild.get(wrangler.queue)
        box_levels = tree.box_levels.get(wrangler.queue)
        ok, reason, parsed_tgts = BasePDEConformingEngine._check_common_compatibility(
            wrangler,
            device_tree=tree,
            root_extent=float(tree.root_extent),
            dim=dim,
            counts=counts,
            box_levels=box_levels,
        )
        if not ok:
            return False, reason

        ref0 = parsed_tgts[0]
        target_kernels = wrangler.tree_indep.target_kernels
        kkw = wrangler.kernel_extra_kwargs or {}

        # Require complex wrangler dtype whenever any target kernel or parameter is complex
        needs_complex = (
            any(
                isinstance(v, complex) and v.imag != 0.0
                for v in (ref0.sigma, ref0.mu, ref0.nu)
            )
            or any(k.is_complex_valued for k in target_kernels)
        )
        if needs_complex and dtype.kind != "c":
            return False, f"complex kernel requires complex wrangler dtype, got {dtype}"

        # Verify expansion_source_kernels share the same base kernel with axis derivatives only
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
        if strength_usage is not None:
            if len(strength_usage) != len(parsed_srcs) or any(
                isinstance(u, bool) or not isinstance(u, (int, np.integer)) or int(u) < 0
                for u in strength_usage
            ):
                return False, f"unsupported strength_usage={strength_usage!r}"
        if len(parsed_srcs) == 1:
            src_axes_sorted = sorted(parsed_srcs[0].src_axes)
            for pk in parsed_tgts:
                if sorted(pk.src_axes) != src_axes_sorted:
                    return (
                        False,
                        f"source-derivative mismatch between target {pk.kernel!r} "
                        f"and source {source_kernels[0]!r}",
                    )
        else:
            allowed_src_axes = {tuple(sorted(ps.src_axes)) for ps in parsed_srcs}
            for pk in parsed_tgts:
                if (
                    pk.src_deriv_order != 0
                    and tuple(sorted(pk.src_axes)) not in allowed_src_axes
                ):
                    return (
                        False,
                        f"source-derivative mismatch between target {pk.kernel!r} "
                        f"and sources {source_kernels!r}",
                    )

        # Verify LinearPDEConformingVolumeTaylor expansions across all level orders
        for ord_val in sorted({int(o) for o in wrangler.level_orders}):
            mp_exp = wrangler.tree_indep.multipole_expansion(ord_val)
            loc_exp = wrangler.tree_indep.local_expansion(ord_val)
            if not isinstance(
                mp_exp, sem.LinearPDEConformingVolumeTaylorMultipoleExpansion
            ):
                return (
                    False,
                    f"multipole expansion {type(mp_exp).__name__} is not LinearPDEConforming",
                )
            if not isinstance(
                loc_exp, sel.LinearPDEConformingVolumeTaylorLocalExpansion
            ):
                return (
                    False,
                    f"local expansion {type(loc_exp).__name__} is not LinearPDEConforming",
                )

        return True, "ok"

    def _probe_e2p(
        self,
        loc_exp,
        out_knl,
        pts_c_unit: np.ndarray,
        b_ext: float,
        rscale: float,
        col_indices: list[int] | None = None,
    ) -> np.ndarray:
        """Probe Sumpy ``E2PFromSingleBox(loc_exp, [out_knl])`` on a box of extent *b_ext*."""
        from sumpy.e2p import E2PFromSingleBox

        actx = self.wrangler._actx
        dim = int(self.wrangler.tree.dimensions)
        n_q = pts_c_unit.shape[1]
        n_loc = len(loc_exp)
        if col_indices is None:
            col_indices = list(range(n_loc))
        n_cols = len(col_indices)
        probe_dtype = np.complex128 if self.dtype.kind == "c" else np.float64
        eye_mat = np.zeros((n_cols, n_loc), dtype=probe_dtype)
        for row, col in enumerate(col_indices):
            eye_mat[row, col] = 1.0

        pts_scaled = b_ext * pts_c_unit
        kkw = self.wrangler.kernel_extra_kwargs or {}
        fast = _eval_conforming_taylor_basis_numpy(
            loc_exp.with_kernel(out_knl.get_base_kernel()),
            out_knl,
            pts_scaled,
            rscale,
            kernel_extra_kwargs=kkw,
            col_indices=col_indices,
            out_dtype=self.dtype,
        )
        if fast is not None:
            return fast

        l2p_knl = E2PFromSingleBox(
            loc_exp.with_kernel(out_knl.get_base_kernel()), [out_knl]
        )
        tgt_tile = np.tile(pts_scaled, (1, n_cols))
        starts = np.arange(n_cols + 1, dtype=np.int32) * n_q
        pot_dev = l2p_knl(
            actx,
            centers=actx.from_numpy(np.zeros((dim, n_cols), dtype=np.float64)),
            targets=obj_array_1d(
                [actx.from_numpy(np.ascontiguousarray(tgt_tile[a])) for a in range(dim)]
            ),
            target_boxes=actx.from_numpy(np.arange(n_cols, dtype=np.int32)),
            box_target_starts=actx.from_numpy(starts),
            box_target_counts_nonchild=actx.from_numpy(
                np.full(n_cols, n_q, dtype=np.int32)
            ),
            src_expansions=actx.from_numpy(eye_mat),
            rscale=float(rscale),
            src_base_ibox=0,
            **kkw,
        )
        if isinstance(pot_dev, (list, tuple)) or (
            isinstance(pot_dev, np.ndarray) and pot_dev.dtype == object
        ):
            pot_dev = pot_dev[0]
        return np.ascontiguousarray(actx.to_numpy(pot_dev).reshape(n_cols, n_q).T)

    def _probe_p2m(
        self,
        mp_exp,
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
        p2m_knl = P2EFromSingleBox(mp_exp, source_kernels)
        pts_scaled = b_ext * pts_c_unit
        pts_tile = np.tile(pts_scaled, (1, n_src))
        starts_p = np.arange(n_src + 1, dtype=np.int32) * n_q
        str_dtype = np.complex128 if self.dtype.kind == "c" else np.float64
        str_p = np.ascontiguousarray(
            ((b_ext**dim) * w_c_unit[:, None] * V_src).T.ravel(), dtype=str_dtype
        )
        kkw = self.wrangler.kernel_extra_kwargs or {}
        mp_dev = p2m_knl(
            actx,
            centers=actx.from_numpy(np.zeros((dim, n_src), dtype=np.float64)),
            sources=actx.from_numpy(pts_tile),
            source_boxes=actx.from_numpy(np.arange(n_src, dtype=np.int32)),
            box_source_starts=actx.from_numpy(starts_p),
            box_source_counts_nonchild=actx.from_numpy(
                np.full(n_src, n_q, dtype=np.int32)
            ),
            strengths=[actx.from_numpy(str_p)],
            rscale=float(rscale),
            nboxes=n_src,
            tgt_base_ibox=0,
            **kkw,
        )
        if isinstance(mp_dev, (list, tuple)) or (
            isinstance(mp_dev, np.ndarray) and mp_dev.dtype == object
        ):
            mp_dev = mp_dev[0]
        return np.ascontiguousarray(actx.to_numpy(mp_dev).T, dtype=self.dtype)

    def _ensure_setup(self) -> None:
        if self._setup_done:
            return

        import sumpy.expansion.local as sel

        w = self.wrangler
        cfg = self.config
        queue = w.queue
        tree = w.tree
        trav = w.traversal
        dim = int(tree.dimensions)
        dtype = np.dtype(w.dtype)
        kkw = w.kernel_extra_kwargs or {}

        source_kernels = list(w.tree_indep.expansion_source_kernels)
        parsed_srcs_raw = [_parse_pde_kernel(k, kkw) for k in source_kernels]
        assert all(p is not None for p in parsed_srcs_raw)
        parsed_srcs: list[_ParsedPDEKernel] = [
            p for p in parsed_srcs_raw if p is not None
        ]
        raw_su = getattr(w.tree_indep, "strength_usage", None)
        strength_usage = (
            tuple(int(u) for u in raw_su)
            if raw_su is not None
            else tuple(range(len(parsed_srcs)))
        )

        def _probe_basis(
            loc_H: Any,
            base_knl: Any,
            pts_c_unit: np.ndarray,
            deg_H: int,
            n_tgt_H: int,
            b_l: float | None,
            lv: int | None,
        ) -> np.ndarray:
            if lv is None or b_l is None:
                return self._probe_e2p(loc_H, base_knl, pts_c_unit, 1.0, 1.0)
            ord_lv = int(w.level_orders[lv])
            loc_lv_exp = w.tree_indep.local_expansion(ord_lv)
            use_rs = bool(
                getattr(loc_lv_exp, "use_rscale", getattr(loc_H, "use_rscale", True))
            )
            rs_l = float(w.level_to_rscale(lv)) if use_rs else 1.0
            if ord_lv >= deg_H:
                return self._probe_e2p(
                    loc_lv_exp,
                    base_knl,
                    pts_c_unit,
                    b_l,
                    rs_l,
                    col_indices=list(range(n_tgt_H)),
                )
            loc_H_lv = sel.LinearPDEConformingVolumeTaylorLocalExpansion(
                base_knl, deg_H, use_rscale=use_rs
            )
            return self._probe_e2p(loc_H_lv, base_knl, pts_c_unit, b_l, rs_l)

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
            trav_tboxes_host=trav.target_boxes.get(queue),
            trav_nstarts_host=trav.neighbor_source_boxes_starts.get(queue),
            trav_nlists_host=trav.neighbor_source_boxes_lists.get(queue),
            nlists_dev=trav.neighbor_source_boxes_lists,
            probe_conforming_basis=_probe_basis,
            engine_name="PDEConformingBoxcodeEngine",
        )

        pts_c_unit = common["pts_c_unit"]
        w_c_unit = common["w_c_unit"]
        V_src = common["V_src"]
        h_ids = common["h_ids"]
        h_par = [_mode_parity(mi) for mi in h_ids]
        V_H_base_unit = common["V_H_base_unit"]
        P_H_base_unit = common["P_H_base_unit"]
        V_H_base_by_lev = common["V_H_base_by_lev"]
        P_H_base_by_lev = common["P_H_base_by_lev"]
        oct_meta = self._oct_meta
        deg_H = self.harm_deg
        n_tgt_H = self.n_tgt_H

        # Probe P2M: once per distinct order (homogeneous) or per active source level (inhomogeneous)
        far_dt = self.far_dtype
        self._p2m_by_order: dict[
            int, tuple[list[tuple[_ParitySparseMatrixDev, int]], np.ndarray, bool]
        ] = {}
        self._p2m_by_lev: dict[int, list[_ParitySparseMatrixDev]] = {}
        if self.is_homogeneous:
            for ord_val in sorted({int(o) for o in w.level_orders}):
                mp_exp = w.tree_indep.multipole_expansion(ord_val)
                mp_use_rscale = bool(getattr(mp_exp, "use_rscale", True))
                mp_degs = np.array(
                    [sum(mi) for mi in mp_exp.get_coefficient_identifiers()],
                    dtype=np.int32,
                )
                pmats_ord: list[tuple[_ParitySparseMatrixDev, int]] = []
                for sknl, psrc in zip(source_kernels, parsed_srcs, strict=True):
                    M_p2m_ref = self._probe_p2m(
                        mp_exp, [sknl], pts_c_unit, w_c_unit, V_src, 1.0, 1.0
                    )
                    pmats_ord.append(
                        (
                            _pack_parity_matrix(
                                queue, M_p2m_ref.astype(far_dt, copy=False)
                            ),
                            psrc.src_deriv_order,
                        )
                    )
                self._p2m_by_order[ord_val] = (pmats_ord, mp_degs, mp_use_rscale)
        else:
            for lv in self._active_src_levels:
                ord_lv = int(w.level_orders[lv])
                mp_exp = w.tree_indep.multipole_expansion(ord_lv)
                mp_use_rscale = bool(getattr(mp_exp, "use_rscale", True))
                b_l = float(tree.root_extent) * (0.5**lv)
                rs_l = float(w.level_to_rscale(lv)) if mp_use_rscale else 1.0
                pmats_lv: list[_ParitySparseMatrixDev] = []
                for sknl in source_kernels:
                    M_p2m_lv = self._probe_p2m(
                        mp_exp, [sknl], pts_c_unit, w_c_unit, V_src, b_l, rs_l
                    )
                    pmats_lv.append(
                        _pack_parity_matrix(
                            queue, M_p2m_lv.astype(far_dt, copy=False)
                        )
                    )
                self._p2m_by_lev[lv] = pmats_lv

        # Build L2P metadata per active target level for every target kernel
        for st in self._target_states:
            pk = st.parsed
            out_knl = pk.kernel
            l2p_by_lev: dict[int, dict[str, Any]] = {}
            unit_l2p_order_cache: dict[int, dict[str, Any]] = {}
            for lv in self._active_tgt_levels:
                ord_lv = int(w.level_orders[lv])
                loc_exp = w.tree_indep.local_expansion(ord_lv)
                loc_use_rscale = bool(getattr(loc_exp, "use_rscale", True))
                loc_ids = list(loc_exp.get_coefficient_identifiers())
                n_loc = len(loc_ids)
                loc_degs = np.array([sum(mi) for mi in loc_ids], dtype=np.int32)
                b_l = float(tree.root_extent) * (0.5**lv)
                rs_l = float(w.level_to_rscale(lv)) if loc_use_rscale else 1.0
                t_ord = pk.tgt_deriv_order

                if t_ord == 0 and (self.is_homogeneous or ord_lv >= deg_H):
                    n_copy = min(n_loc, n_tgt_H)
                    if loc_ids[:n_copy] != h_ids[:n_copy]:
                        raise RuntimeError(
                            "Sumpy local expansion prefix does not match LinearPDEConforming basis"
                        )
                    if self.is_homogeneous:
                        if ord_lv not in unit_l2p_order_cache:
                            tail_oct_dev = None
                            if (not cfg.truncate_l2p) and n_loc > n_tgt_H:
                                M_tail = self._probe_e2p(
                                    loc_exp,
                                    out_knl,
                                    pts_c_unit,
                                    1.0,
                                    1.0,
                                    col_indices=list(range(n_tgt_H, n_loc)),
                                )
                                tail_par = [_mode_parity(mi) for mi in loc_ids[n_tgt_H:]]
                                M_tail_oct = _fold_modal_to_octant_matrix(
                                    M_tail, tail_par, oct_meta
                                )
                                tail_oct_dev = _pack_parity_matrix(
                                    queue,
                                    M_tail_oct.astype(far_dt),
                                    tol=0.0,
                                    n_par_blocks=oct_meta.n_par,
                                )
                            unit_l2p_order_cache[ord_lv] = {"tail_oct": tail_oct_dev}
                        tail_oct_dev = unit_l2p_order_cache[ord_lv]["tail_oct"]
                        h_sc = ((b_l / rs_l) ** loc_degs[:n_copy]).astype(far_dt)
                        tail_sc_dev = (
                            cla.to_device(
                                queue,
                                ((b_l / rs_l) ** loc_degs[n_tgt_H:]).astype(far_dt),
                            )
                            if tail_oct_dev is not None
                            else None
                        )
                    else:
                        tail_oct_dev = None
                        if (not cfg.truncate_l2p) and n_loc > n_tgt_H:
                            M_tail = self._probe_e2p(
                                loc_exp,
                                out_knl,
                                pts_c_unit,
                                b_l,
                                rs_l,
                                col_indices=list(range(n_tgt_H, n_loc)),
                            )
                            tail_par = [_mode_parity(mi) for mi in loc_ids[n_tgt_H:]]
                            M_tail_oct = _fold_modal_to_octant_matrix(
                                M_tail, tail_par, oct_meta
                            )
                            tail_oct_dev = _pack_parity_matrix(
                                queue,
                                M_tail_oct.astype(far_dt),
                                tol=0.0,
                                n_par_blocks=oct_meta.n_par,
                            )
                        h_sc = np.ones(n_copy, dtype=far_dt)
                        tail_sc_dev = (
                            cla.to_device(queue, np.ones(n_loc - n_tgt_H, dtype=far_dt))
                            if tail_oct_dev is not None
                            else None
                        )
                    l2p_by_lev[lv] = {
                        "is_direct_add": True,
                        "n_copy": n_copy,
                        "h_scale_dev": cla.to_device(queue, h_sc),
                        "D_pmat": None,
                        "tail_offset": n_tgt_H,
                        "tail_oct_pmat": tail_oct_dev,
                        "tail_scale_dev": tail_sc_dev,
                    }
                else:
                    max_copy_deg = deg_H + t_ord if self.is_homogeneous else deg_H
                    copy_cols = [
                        i for i, d in enumerate(loc_degs.tolist()) if d <= max_copy_deg
                    ]
                    n_copy = len(copy_cols)
                    assert copy_cols == list(range(n_copy)), (
                        "Expected ascending total-degree ordering in Sumpy local expansion"
                    )
                    if self.is_homogeneous:
                        if ord_lv not in unit_l2p_order_cache:
                            assert P_H_base_unit is not None
                            assert V_H_base_unit is not None
                            V_k_copy = self._probe_e2p(
                                loc_exp,
                                out_knl,
                                pts_c_unit,
                                1.0,
                                1.0,
                                col_indices=copy_cols,
                            )
                            D_k = _sparsify_projected_matrix(
                                _mask_cross_parity(
                                    P_H_base_unit @ V_k_copy,
                                    h_par,
                                    [
                                        _mode_parity(loc_ids[i]) ^ pk.tgt_parity_flip
                                        for i in copy_cols
                                    ],
                                ).astype(dtype, copy=False),
                                V_H_base_unit,
                                w_c_unit,
                            )
                            D_pmat = _pack_parity_matrix(
                                queue, D_k.astype(far_dt, copy=False), tol=0.0
                            )
                            tail_oct_dev = None
                            if (not cfg.truncate_l2p) and n_loc > n_copy:
                                M_tail = self._probe_e2p(
                                    loc_exp,
                                    out_knl,
                                    pts_c_unit,
                                    1.0,
                                    1.0,
                                    col_indices=list(range(n_copy, n_loc)),
                                )
                                tail_par = [
                                    _mode_parity(mi) ^ pk.tgt_parity_flip
                                    for mi in loc_ids[n_copy:]
                                ]
                                M_tail_oct = _fold_modal_to_octant_matrix(
                                    M_tail, tail_par, oct_meta
                                )
                                tail_oct_dev = _pack_parity_matrix(
                                    queue,
                                    M_tail_oct.astype(far_dt),
                                    tol=0.0,
                                    n_par_blocks=oct_meta.n_par,
                                )
                            unit_l2p_order_cache[ord_lv] = {
                                "D_pmat": D_pmat,
                                "tail_oct": tail_oct_dev,
                            }
                        D_pmat = unit_l2p_order_cache[ord_lv]["D_pmat"]
                        tail_oct_dev = unit_l2p_order_cache[ord_lv]["tail_oct"]
                        slice_sc = (
                            (b_l ** (-t_ord)) * ((b_l / rs_l) ** loc_degs[:n_copy])
                        ).astype(far_dt)
                        tail_sc_dev = (
                            cla.to_device(
                                queue,
                                (
                                    (b_l ** (-t_ord))
                                    * ((b_l / rs_l) ** loc_degs[n_copy:])
                                ).astype(far_dt),
                            )
                            if tail_oct_dev is not None
                            else None
                        )
                        tail_offset = n_copy
                    else:
                        P_lv = P_H_base_by_lev[lv]
                        V_lv = V_H_base_by_lev[lv]
                        V_k_all = self._probe_e2p(
                            loc_exp,
                            out_knl,
                            pts_c_unit,
                            b_l,
                            rs_l,
                            col_indices=list(
                                range(n_loc if not cfg.truncate_l2p else n_copy)
                            ),
                        )
                        D_k = _sparsify_projected_matrix(
                            _mask_cross_parity(
                                P_lv @ V_k_all[:, :n_copy],
                                h_par,
                                [
                                    _mode_parity(mi) ^ pk.tgt_parity_flip
                                    for mi in loc_ids[:n_copy]
                                ],
                            ).astype(dtype, copy=False),
                            V_lv,
                            w_c_unit,
                        )
                        D_pmat = _pack_parity_matrix(
                            queue, D_k.astype(far_dt, copy=False), tol=0.0
                        )
                        slice_sc = np.ones(n_copy, dtype=far_dt)
                        tail_oct_dev = None
                        tail_sc_dev = None
                        tail_offset = 0
                        if not cfg.truncate_l2p:
                            M_rem = V_k_all.copy()
                            M_rem[:, :n_copy] -= V_lv @ D_k
                            if float(np.max(np.abs(M_rem))) > 1e-14 * max(
                                float(np.max(np.abs(V_k_all))), 1.0
                            ):
                                rem_par = [
                                    _mode_parity(mi) ^ pk.tgt_parity_flip
                                    for mi in loc_ids
                                ]
                                M_rem_oct = _fold_modal_to_octant_matrix(
                                    M_rem, rem_par, oct_meta
                                )
                                tail_oct_dev = _pack_parity_matrix(
                                    queue,
                                    M_rem_oct.astype(far_dt),
                                    tol=0.0,
                                    n_par_blocks=oct_meta.n_par,
                                )
                                tail_sc_dev = cla.to_device(
                                    queue, np.ones(n_loc, dtype=far_dt)
                                )
                                tail_offset = 0

                    l2p_by_lev[lv] = {
                        "is_direct_add": False,
                        "n_copy": n_copy,
                        "h_scale_dev": cla.to_device(queue, slice_sc),
                        "D_pmat": D_pmat,
                        "tail_offset": tail_offset,
                        "tail_oct_pmat": tail_oct_dev,
                        "tail_scale_dev": tail_sc_dev,
                    }
            st.l2p_by_lev = l2p_by_lev

        self._parsed_srcs = parsed_srcs
        self._strength_usage = strength_usage
        self._p2m_level_cache: dict[
            tuple[int, int], tuple[cla.Array, cla.Array, cla.Array | None]
        ] = {}
        self._l2p_box_cache: dict[
            int, tuple[cla.Array, cla.Array, cla.Array | None]
        ] = {}
        self._setup_done = True

    def _alloc_output_zeros(self) -> Any:
        """Allocate zeroed target-potential buffers in ``self.output_dtype``."""
        w = self.wrangler
        if self.output_dtype == self.wrangler_dtype:
            return w.output_zeros()
        queue = w.queue
        return obj_array_1d(
            [
                cla.zeros(queue, (self._nsources,), dtype=self.output_dtype)
                for _ in range(self.n_target_kernels)
            ]
        )

    def form_multipoles(
        self,
        level_start_source_box_nrs,
        source_boxes,
        src_weights,
    ):
        """Form Sumpy multipole expansions via parity-blocked Chebyshev modal P2M."""
        self._ensure_setup()
        w = self.wrangler
        timing_start = w._start_stage_timing()
        queue = w.queue
        actx = w._actx
        mpoles = w.multipole_expansion_zeros(actx)

        if self._p2m_level_starts_host is None:
            self._p2m_level_starts_host = actx.to_numpy(level_start_source_box_nrs)
            self._p2m_src_boxes_host = actx.to_numpy(source_boxes)
        level_starts = self._p2m_level_starts_host
        src_boxes_host = self._p2m_src_boxes_host
        assert src_boxes_host is not None

        self._cached_src_raw = None
        self._cached_src_act = None
        self._cached_src_w0_dev = None
        encoded_by_u: dict[int, tuple[cla.Array, cla.Array, cl.Event]] = {}
        n_srcs = len(self._parsed_srcs)
        for u_idx in dict.fromkeys(self._strength_usage):
            src_wu = src_weights[u_idx].with_queue(queue)
            s_raw, s_act, s_evt = self._encode_src_modes(src_wu, is_weighted=True)
            encoded_by_u[u_idx] = (s_raw, s_act, s_evt)
            if (
                n_srcs == 1
                and self.config.reuse_encoded_src
                and getattr(w, "_pde_driver_pass_active", False)
            ):
                s_raw.add_event(s_evt)
                s_act.add_event(s_evt)
                self._cached_src_raw = s_raw
                self._cached_src_act = s_act
                self._cached_src_w0_dev = src_wu

        evt_last: cl.Event | None = None
        far_src_by_u: dict[int, tuple[cla.Array, cl.Event]] = {}
        for s_idx, u_idx in enumerate(self._strength_usage):
            if u_idx not in far_src_by_u:
                _, src_act_dev, s_evt = encoded_by_u[u_idx]
                if np.dtype(src_act_dev.dtype) != self.far_dtype:
                    s_evt.wait()
                    far_act = src_act_dev.with_queue(queue).astype(
                        self.far_dtype, queue=queue
                    )
                    far_evt = cl.enqueue_marker(
                        queue, wait_for=list(getattr(far_act, "events", ())) or None
                    )
                    far_src_by_u[u_idx] = (far_act, far_evt)
                else:
                    far_src_by_u[u_idx] = (src_act_dev, s_evt)
            src_act_far, s_evt = far_src_by_u[u_idx]
            wait_s = [s_evt] if evt_last is None else [evt_last, s_evt]
            evt = cl.enqueue_marker(queue, wait_for=wait_s)
            for lev in range(w.tree.nlevels):
                start, stop = int(level_starts[lev]), int(level_starts[lev + 1])
                if start == stop:
                    continue
                src_lev_start_ibox, mp_view = w.multipole_expansions_view(mpoles, lev)
                cache_key = (lev, s_idx)
                if self.is_homogeneous:
                    ord_val = int(w.level_orders[lev])
                    pmats_ord, mp_degs, mp_use_rscale = self._p2m_by_order[ord_val]
                    pmat, src_d_ord = pmats_ord[s_idx]
                    if cache_key not in self._p2m_level_cache:
                        lev_boxes = src_boxes_host[start:stop].astype(np.int32)
                        act_ids = self._box_to_active[lev_boxes].astype(np.int32)
                        dst_ids = (lev_boxes - int(src_lev_start_ibox)).astype(np.int32)
                        b_l = float(w.tree.root_extent) * (0.5**lev)
                        rs_l = float(w.level_to_rscale(lev)) if mp_use_rscale else 1.0
                        out_sc = (
                            (b_l ** (self.dim - src_d_ord))
                            * ((b_l / rs_l) ** mp_degs)
                        ).astype(self.far_dtype)
                        self._p2m_level_cache[cache_key] = (
                            cla.to_device(queue, act_ids),
                            cla.to_device(queue, dst_ids),
                            cla.to_device(queue, out_sc),
                        )
                else:
                    pmat = self._p2m_by_lev[lev][s_idx]
                    if cache_key not in self._p2m_level_cache:
                        lev_boxes = src_boxes_host[start:stop].astype(np.int32)
                        act_ids = self._box_to_active[lev_boxes].astype(np.int32)
                        dst_ids = (lev_boxes - int(src_lev_start_ibox)).astype(np.int32)
                        self._p2m_level_cache[cache_key] = (
                            cla.to_device(queue, act_ids),
                            cla.to_device(queue, dst_ids),
                            None,
                        )

                act_ids_dev, dst_ids_dev, out_sc_dev = self._p2m_level_cache[cache_key]
                evt = self._run_parity_matvec(
                    src_act_far,
                    pmat,
                    mp_view,
                    n_boxes=stop - start,
                    src_idx_dev=act_ids_dev,
                    dst_idx_dev=dst_ids_dev,
                    out_scale_dev=out_sc_dev,
                    accumulate=(s_idx > 0),
                    wait_for=[evt],
                )
                mp_view.add_event(evt)
            evt_last = evt

        return mpoles, w._stage_timing(timing_start)

    def eval_direct(
        self,
        mode_coefs,
        *,
        defer_decode: bool = False,
    ):
        """Evaluate near-field List 1 via compressed :math:`\\mathcal{H}_p` CSR and online :math:`u_p`."""
        self._ensure_setup()
        w = self.wrangler
        timing_start = w._start_stage_timing()
        queue = w.queue
        alloc = self._mem_pool
        tf = self.config.transform

        can_reuse_cached = (
            self.config.reuse_encoded_src
            and getattr(w, "_pde_driver_pass_active", False)
            and self._cached_src_act is not None
            and self._cached_src_raw is not None
            and self._cached_src_w0_dev is not None
        )
        f_dev = mode_coefs.with_queue(queue)
        if (
            can_reuse_cached
            and self.config.verify_reuse_encoded_src
            and not getattr(w, "_pde_canonical_src_weights", False)
        ):
            assert self._cached_src_w0_dev is not None
            diff_max, ref_max = run_verify_canonical_weights(
                queue,
                self._cached_src_w0_dev,
                f_dev,
                self._box_gidx_c_dev,
                self._inv_w_unit_f64_dev,
                self._act_inv_vol_f64_dev,
                transform=tf,
                allocator=alloc,
            )
            is_narrow_in = np.dtype(f_dev.dtype) in (
                np.dtype(np.float32),
                np.dtype(np.complex64),
            )
            tol_rel = 1e-5 if is_narrow_in else 1e-12
            tol_abs = 1e-6 if is_narrow_in else 1e-13
            can_reuse_cached = diff_max <= (tol_rel * max(ref_max, 1.0) + tol_abs)

        if can_reuse_cached:
            assert self._cached_src_raw is not None
            assert self._cached_src_act is not None
            src_raw_dev = self._cached_src_raw
            src_act_dev = self._cached_src_act
            self._cached_src_raw = None
            self._cached_src_act = None
            self._cached_src_w0_dev = None
            evt = cl.enqueue_marker(
                queue,
                wait_for=list(getattr(src_raw_dev, "events", ()))
                + list(getattr(src_act_dev, "events", ())),
            )
        else:
            self._cached_src_raw = None
            self._cached_src_act = None
            self._cached_src_w0_dev = None
            src_raw_dev, src_act_dev, evt = self._encode_src_modes(
                f_dev, is_weighted=False
            )

        pot = self._alloc_output_zeros()
        pending_list: list[Any] = []
        for k_idx, st in enumerate(self._target_states):
            u_H, evt = self._eval_direct_target(
                st,
                src_raw_dev,
                src_act_dev,
                pot[k_idx],
                defer_decode=defer_decode,
                evt=evt,
            )
            if u_H is not None:
                pending_list.append(u_H)
            pot[k_idx].add_event(evt)

        if src_raw_dev is not src_act_dev:
            del src_raw_dev
        del src_act_dev
        self._mem_pool.free_held()

        self._pending_h_accum = pending_list if defer_decode else None
        return pot, w._stage_timing(timing_start)

    def eval_locals(
        self,
        level_start_target_box_nrs,
        target_boxes,
        local_exps,
        *,
        out_pot: Any = None,
    ):
        """Fuse Sumpy local expansions into :math:`\\mathcal{H}_p` and decode once.

        When *out_pot* is provided, accumulates decoded potentials directly into
        *out_pot* in place, avoiding a duplicate ``O(N)`` output buffer.
        """
        self._ensure_setup()
        w = self.wrangler
        timing_start = w._start_stage_timing()
        queue = w.queue
        actx = w._actx
        alloc = self._mem_pool
        plan = self.plan
        tf = self.config.transform

        if self._l2p_level_starts_host is None:
            self._l2p_level_starts_host = actx.to_numpy(level_start_target_box_nrs)
            self._l2p_tgt_boxes_host = actx.to_numpy(target_boxes)
        level_starts = self._l2p_level_starts_host
        tboxes_host = self._l2p_tgt_boxes_host
        assert tboxes_host is not None

        lev_views: list[
            tuple[int, cla.Array, cla.Array, cla.Array, cla.Array | None]
        ] = []
        for lev in range(w.tree.nlevels):
            start, stop = int(level_starts[lev]), int(level_starts[lev + 1])
            if start == stop:
                continue
            tgt_lev_start_ibox, loc_view = w.local_expansions_view(local_exps, lev)
            if lev not in self._l2p_box_cache:
                lev_tboxes = tboxes_host[start:stop].astype(np.int32)
                tgt_pos = self._box_to_tgt_pos[lev_tboxes].astype(np.int32)
                valid = tgt_pos >= 0
                lev_tboxes = lev_tboxes[valid]
                tgt_pos = tgt_pos[valid]
                loc_ids = (lev_tboxes - int(tgt_lev_start_ibox)).astype(np.int32)
                tgt_gidx_lv_dev: cla.Array | None = None
                if not self.is_homogeneous:
                    tgt_gidx_lv = np.ascontiguousarray(
                        self._tgt_gidx_c_host[tgt_pos], dtype=np.int32
                    )
                    tgt_gidx_lv_dev = cla.to_device(queue, tgt_gidx_lv)
                self._l2p_box_cache[lev] = (
                    cla.to_device(queue, np.ascontiguousarray(tgt_pos)),
                    cla.to_device(queue, np.ascontiguousarray(loc_ids)),
                    tgt_gidx_lv_dev,
                )
            tgt_pos_dev, loc_ids_dev, tgt_gidx_lv_dev = self._l2p_box_cache[lev]
            if int(tgt_pos_dev.size) > 0:
                lev_views.append(
                    (lev, loc_view, tgt_pos_dev, loc_ids_dev, tgt_gidx_lv_dev)
                )

        pending_in = self._pending_h_accum
        self._pending_h_accum = None
        accumulate_pot = out_pot is not None
        pot = out_pot if accumulate_pot else self._alloc_output_zeros()

        for k_idx, st in enumerate(self._target_states):
            if pending_in is not None:
                u_H = pending_in[k_idx]
                evt = cl.enqueue_marker(
                    queue, wait_for=list(getattr(u_H, "events", ()))
                )
            else:
                u_H = cla.zeros(
                    queue,
                    (plan.n_tboxes, self.n_tgt_H),
                    dtype=self.dtype,
                    allocator=alloc,
                )
                evt = cl.enqueue_marker(queue, wait_for=list(getattr(u_H, "events", ())))

            extra_tail_by_lev: dict[
                int,
                tuple[cla.Array, _ParitySparseMatrixDev, cla.Array, cla.Array | None],
            ] = {}
            for lev, loc_view, tgt_pos_dev, loc_ids_dev, tgt_gidx_lv_dev in lev_views:
                info = st.l2p_by_lev[lev]
                n_lv = int(tgt_pos_dev.size)
                n_copy = int(info["n_copy"])
                wait_loc = [evt, *getattr(loc_view, "events", ())]

                if info["is_direct_add"]:
                    evt = run_direct_add_l2p(
                        queue,
                        loc_view,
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
                        queue, (n_lv, n_copy), dtype=self.far_dtype, allocator=alloc
                    )
                    evt = run_gather_scale_slice(
                        queue,
                        loc_view,
                        loc_ids_dev,
                        info["h_scale_dev"],
                        loc_in,
                        slice_offset=0,
                        n_slice=n_copy,
                        transform=tf,
                        wait_for=wait_loc,
                    )
                    evt = self._run_parity_matvec(
                        loc_in,
                        info["D_pmat"],
                        u_H,
                        n_boxes=n_lv,
                        src_idx_dev=self._box_range_dev[:n_lv],
                        dst_idx_dev=tgt_pos_dev,
                        accumulate=True,
                        wait_for=[evt],
                    )
                    del loc_in

                tail_pmat = info["tail_oct_pmat"]
                tail_sc_dev = info["tail_scale_dev"]
                if tail_pmat is not None and tail_sc_dev is not None:
                    n_tail = tail_pmat.n_in
                    tail_in = cla.empty(
                        queue, (n_lv, n_tail), dtype=self.far_dtype, allocator=alloc
                    )
                    evt = run_gather_scale_slice(
                        queue,
                        loc_view,
                        loc_ids_dev,
                        tail_sc_dev,
                        tail_in,
                        slice_offset=int(info["tail_offset"]),
                        n_slice=n_tail,
                        transform=tf,
                        wait_for=[evt, *getattr(loc_view, "events", ())],
                    )
                    extra_tail_by_lev[lev] = (
                        tail_in,
                        tail_pmat,
                        tgt_pos_dev,
                        tgt_gidx_lv_dev,
                    )

            decode_wait = [evt]
            if accumulate_pot:
                decode_wait.extend(getattr(pot[k_idx], "events", ()))
            evt = self._decode_u_H_to_pot(
                u_H,
                pot[k_idx],
                accumulate=accumulate_pot,
                extra_tail_by_lev=extra_tail_by_lev or None,
                wait_for=decode_wait,
            )
            del u_H
            extra_tail_by_lev.clear()
            pot[k_idx].add_event(evt)

        del pending_in
        self._mem_pool.free_held()
        return pot, w._stage_timing(timing_start)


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

        host_tree = wrangler.tree

        def _fmmlib_target_filter(pk: _ParsedPDEKernel) -> str | None:
            if pk.src_deriv_order != 0:
                return f"source derivatives not supported in FMMLib PDE-conforming ({pk.kernel!r})"
            if pk.tgt_deriv_order > 1:
                return f"higher-order target derivatives not supported ({pk.kernel!r})"
            return None

        ok, reason, _ = BasePDEConformingEngine._check_common_compatibility(
            wrangler,
            device_tree=wrangler.device_tree,
            root_extent=float(host_tree.root_extent),
            dim=int(wrangler.dim),
            counts=np.asarray(host_tree.box_target_counts_nonchild),
            box_levels=np.asarray(host_tree.box_levels),
            target_filter=_fmmlib_target_filter,
            check_custom_table_extent=True,
        )
        return ok, reason

    def _probe_sumpy_e2p(
        self,
        loc_exp: Any,
        base_knl: Any,
        pts_c_unit: np.ndarray,
        b_ext: float,
        rscale: float,
    ) -> np.ndarray:
        """Probe Sumpy's ``LinearPDEConformingVolumeTaylorLocalExpansion`` basis."""
        from sumpy.e2p import E2PFromSingleBox

        actx = SumpyPyOpenCLArrayContext(self.wrangler.queue)
        dim = int(self.wrangler.dim)
        n_q = pts_c_unit.shape[1]
        n_loc = len(loc_exp)
        probe_dtype = np.complex128 if base_knl.is_complex_valued else np.float64
        eye_mat = np.eye(n_loc, dtype=probe_dtype)

        pts_scaled = b_ext * pts_c_unit
        kkw = self.wrangler.kernel_extra_kwargs or {}
        fast = _eval_conforming_taylor_basis_numpy(
            loc_exp,
            base_knl,
            pts_scaled,
            rscale,
            kernel_extra_kwargs=kkw,
            out_dtype=np.dtype(probe_dtype),
        )
        if fast is not None:
            return fast

        l2p_knl = E2PFromSingleBox(loc_exp, [base_knl])
        tgt_tile = np.tile(pts_scaled, (1, n_loc))
        starts = np.arange(n_loc + 1, dtype=np.int32) * n_q
        pot_dev = l2p_knl(
            actx,
            centers=actx.from_numpy(np.zeros((dim, n_loc), dtype=np.float64)),
            targets=obj_array_1d(
                [actx.from_numpy(np.ascontiguousarray(tgt_tile[a])) for a in range(dim)]
            ),
            target_boxes=actx.from_numpy(np.arange(n_loc, dtype=np.int32)),
            box_target_starts=actx.from_numpy(starts),
            box_target_counts_nonchild=actx.from_numpy(
                np.full(n_loc, n_q, dtype=np.int32)
            ),
            src_expansions=actx.from_numpy(eye_mat),
            rscale=float(rscale),
            src_base_ibox=0,
            **kkw,
        )
        if isinstance(pot_dev, (list, tuple)) or (
            isinstance(pot_dev, np.ndarray) and pot_dev.dtype == object
        ):
            pot_dev = pot_dev[0]
        return np.ascontiguousarray(actx.to_numpy(pot_dev).reshape(n_loc, n_q).T)

    def _probe_fmmlib_formmp(
        self,
        pts_c_unit: np.ndarray,
        w_c_unit: np.ndarray,
        V_src: np.ndarray,
        b_ext: float,
        rscale: float,
        nterms: int,
    ) -> np.ndarray:
        """Probe FMMLib ``formmp`` on the *V_src* modal columns at extent *b_ext*."""
        w = self.wrangler
        dim = int(w.dim)
        formmp = w.tree_indep.get_routine("%ddformmp")
        expn_shape = w.expansion_shape(int(nterms))
        n_mp = int(np.prod(expn_shape))
        n_src = V_src.shape[1]

        pts_scaled = np.asfortranarray(b_ext * pts_c_unit, dtype=np.float64)
        center = np.zeros(dim, dtype=np.float64)
        charges = np.ascontiguousarray(
            (b_ext**dim) * w_c_unit[:, None] * V_src, dtype=np.complex128
        )

        mat = np.empty((n_mp, n_src), dtype=np.complex128)
        for col in range(n_src):
            ier, mpole = formmp(
                rscale=float(rscale),
                source=pts_scaled,
                center=center,
                charge=np.ascontiguousarray(charges[:, col], dtype=np.complex128),
                nterms=int(nterms),
                **w.kernel_kwargs,
            )
            if np.any(np.asarray(ier) != 0):
                raise RuntimeError(f"FMMLib formmp probe failed with ier={ier!r}")
            mat[:, col] = np.asarray(mpole, dtype=np.complex128).T.ravel()
        return mat

    def _probe_fmmlib_taeval(
        self,
        pts_c_unit: np.ndarray,
        b_ext: float,
        rscale: float,
        nterms: int,
    ) -> list[np.ndarray]:
        """Probe FMMLib ``taeval`` across all local-expansion basis entries for all outputs."""
        w = self.wrangler
        dim = int(w.dim)
        taeval = w.tree_indep.get_expn_eval_routine("ta")
        expn_shape = w.expansion_shape(int(nterms))
        n_loc = int(np.prod(expn_shape))
        n_q = pts_c_unit.shape[1]

        pts_scaled = np.asfortranarray(b_ext * pts_c_unit, dtype=np.float64)
        center = np.zeros(dim, dtype=np.float64)
        mats = [np.zeros((n_q, n_loc), dtype=np.complex128) for _ in w.outputs]
        unit = np.zeros(expn_shape, dtype=np.complex128)

        for j in range(n_loc):
            unit.flat[j] = 1.0
            pot, grad = taeval(
                rscale=float(rscale),
                center=center,
                expn=np.asfortranarray(unit.T),
                ztarg=pts_scaled,
                **w.kernel_kwargs,
            )
            for k_idx, axes in enumerate(w.outputs):
                if axes:
                    mats[k_idx][:, j] = grad[axes[0]]
                else:
                    mats[k_idx][:, j] = pot
            unit.flat[j] = 0.0
        return mats

    def _verify_laplace_p2m_scaling(
        self,
        M_unit: np.ndarray,
        mp_degs: np.ndarray,
        pts_c_unit: np.ndarray,
        w_c_unit: np.ndarray,
        V_src: np.ndarray,
        b_ext: float,
        rscale: float,
        nterms: int,
    ) -> np.ndarray | None:
        """Detect exact Laplace ``rscale`` exponent (+1 or -1) and verify on one test vector."""
        w = self.wrangler
        dim = int(w.dim)
        formmp = w.tree_indep.get_routine("%ddformmp")
        rng = np.random.default_rng(20260401)
        c_test = rng.standard_normal(V_src.shape[1])
        q_test = np.ascontiguousarray(
            (b_ext**dim) * w_c_unit * (V_src @ c_test), dtype=np.complex128
        )
        ier, mp_ref = formmp(
            rscale=float(rscale),
            source=np.asfortranarray(b_ext * pts_c_unit, dtype=np.float64),
            center=np.zeros(dim, dtype=np.float64),
            charge=q_test,
            nterms=int(nterms),
            **w.kernel_kwargs,
        )
        if np.any(np.asarray(ier) != 0):
            return None
        ref_vec = np.asarray(mp_ref, dtype=np.complex128).T.ravel()
        ref_norm = max(float(np.linalg.norm(ref_vec)), 1e-30)
        base_vec = M_unit @ c_test

        for rs_sign in (-1.0, 1.0):
            out_sc = (
                (b_ext**dim) * ((b_ext * (rscale**rs_sign)) ** mp_degs)
            ).astype(np.complex128)
            err = float(np.linalg.norm(out_sc * base_vec - ref_vec)) / ref_norm
            if err < 1e-11:
                return out_sc
        return None

    def _verify_laplace_l2p_scaling(
        self,
        V_unit_by_k: list[np.ndarray],
        loc_degs: np.ndarray,
        pts_c_unit: np.ndarray,
        b_ext: float,
        rscale: float,
        nterms: int,
        tgt_deriv_orders: list[int],
    ) -> list[np.ndarray] | None:
        """Detect exact Laplace ``taeval`` scaling across all outputs via one test expansion."""
        w = self.wrangler
        dim = int(w.dim)
        taeval = w.tree_indep.get_expn_eval_routine("ta")
        expn_shape = w.expansion_shape(int(nterms))
        n_loc = int(np.prod(expn_shape))
        rng = np.random.default_rng(20260402)
        expn_vec = (
            rng.standard_normal(n_loc) + 1j * rng.standard_normal(n_loc)
        ).astype(np.complex128)
        expn_arr = expn_vec.reshape(expn_shape)
        pot, grad = taeval(
            rscale=float(rscale),
            center=np.zeros(dim, dtype=np.float64),
            expn=np.asfortranarray(expn_arr.T),
            ztarg=np.asfortranarray(b_ext * pts_c_unit, dtype=np.float64),
            **w.kernel_kwargs,
        )
        ref_list = [
            np.asarray(grad[axes[0]] if axes else pot, dtype=np.complex128)
            for axes in w.outputs
        ]

        for rs_sign in (-1.0, 1.0):
            scales: list[np.ndarray] = []
            all_ok = True
            for V_u, ref_v, t_ord in zip(
                V_unit_by_k, ref_list, tgt_deriv_orders, strict=True
            ):
                sc = (
                    (b_ext ** (-t_ord)) * ((b_ext * (rscale**rs_sign)) ** loc_degs)
                ).astype(np.complex128)
                pred = V_u @ (sc * expn_vec)
                ref_norm = max(float(np.linalg.norm(ref_v)), 1e-30)
                if float(np.linalg.norm(pred - ref_v)) / ref_norm >= 1e-11:
                    all_ok = False
                    break
                scales.append(sc)
            if all_ok:
                return scales
        return None

    def _ensure_setup(self) -> None:
        if self._setup_done:
            return

        w = self.wrangler
        queue = w.queue
        host_tree = w.tree
        host_trav = w.traversal
        trav_nlists_host = np.asarray(
            host_trav.neighbor_source_boxes_lists, dtype=np.int32
        )

        def _probe_basis(
            loc_H: Any,
            base_knl: Any,
            pts_c_unit: np.ndarray,
            _deg_H: int,
            _n_tgt_H: int,
            b_l: float | None,
            lv: int | None,
        ) -> np.ndarray:
            if lv is None or b_l is None:
                return self._probe_sumpy_e2p(loc_H, base_knl, pts_c_unit, 1.0, 1.0)
            return self._probe_sumpy_e2p(loc_H, base_knl, pts_c_unit, b_l, b_l)

        self._expn_dtype = np.dtype(w.tree_indep.dtype)
        self._is_real_pde = w.tree_indep.eqn_letter == "l"
        leaf_dtype = (
            np.dtype(np.float64) if self._is_real_pde else self._expn_dtype
        )

        common = self._setup_common(
            device_tree=w.device_tree,
            root_extent=float(host_tree.root_extent),
            nsources=int(host_tree.nsources),
            dim=int(w.dim),
            dtype=leaf_dtype,
            inv_scale_factor=1.0 / float(w.get_scale_factor()),
            raw_counts=np.asarray(host_tree.box_target_counts_nonchild, dtype=np.int32),
            box_centers_host=np.asarray(host_tree.box_centers, dtype=np.float64),
            box_levels_host=np.asarray(host_tree.box_levels, dtype=np.int32),
            box_starts_tgt_host=np.asarray(host_tree.box_target_starts, dtype=np.int64),
            box_starts_src_host=np.asarray(host_tree.box_source_starts, dtype=np.int64),
            trav_tboxes_host=np.asarray(host_trav.target_boxes, dtype=np.int32),
            trav_nstarts_host=np.asarray(
                host_trav.neighbor_source_boxes_starts, dtype=np.int64
            ),
            trav_nlists_host=trav_nlists_host,
            nlists_dev=cla.to_device(queue, np.ascontiguousarray(trav_nlists_host)),
            probe_conforming_basis=_probe_basis,
            engine_name="FMMLibPDEConformingEngine",
        )

        # Defer FMMLib P2M/L2P probing to _ensure_p2m_setup() / _ensure_l2p_setup()
        # so eval_direct / list1_only never invokes pyfmmlib routines.
        self._pts_c_unit = common["pts_c_unit"]
        self._w_c_unit = common["w_c_unit"]
        self._V_src = common["V_src"]
        self._V_H_base_unit = common["V_H_base_unit"]
        self._P_H_base_unit = common["P_H_base_unit"]
        self._V_H_base_by_lev = common["V_H_base_by_lev"]
        self._P_H_base_by_lev = common["P_H_base_by_lev"]
        self._p2m_by_lev: dict[int, tuple[_ParitySparseMatrixDev, cla.Array | None]] = {}
        self._p2m_level_cache: dict[int, tuple[cla.Array, np.ndarray]] = {}
        self._l2p_box_cache: dict[
            int, tuple[cla.Array, np.ndarray, cla.Array | None]
        ] = {}
        self._setup_done = True

    def _ensure_p2m_setup(self) -> None:
        """Lazily probe FMMLib ``formmp`` matrices on first P2M call."""
        self._ensure_setup()
        if self._p2m_setup_done:
            return
        w = self.wrangler
        queue = w.queue
        host_tree = w.tree
        dtype = self._expn_dtype
        unit_p2m_cache: dict[
            int, tuple[np.ndarray, _ParitySparseMatrixDev, np.ndarray]
        ] = {}
        for lv in self._active_src_levels:
            ord_lv = int(w.level_orders[lv])
            b_l = float(host_tree.root_extent) * (0.5**lv)
            rs_l = float(w.level_to_rscale(lv))
            if self.is_homogeneous:
                if ord_lv not in unit_p2m_cache:
                    M_unit = self._probe_fmmlib_formmp(
                        self._pts_c_unit, self._w_c_unit, self._V_src, 1.0, 1.0, ord_lv
                    )
                    mp_degs = _fmmlib_expansion_degrees(
                        self.dim, w.tree_indep.eqn_letter, ord_lv
                    )
                    unit_p2m_cache[ord_lv] = (
                        M_unit,
                        _pack_parity_matrix(queue, M_unit.astype(dtype)),
                        mp_degs,
                    )
                M_unit, pmat_unit, mp_degs = unit_p2m_cache[ord_lv]
                out_sc = self._verify_laplace_p2m_scaling(
                    M_unit,
                    mp_degs,
                    self._pts_c_unit,
                    self._w_c_unit,
                    self._V_src,
                    b_l,
                    rs_l,
                    ord_lv,
                )
                if out_sc is not None:
                    self._p2m_by_lev[lv] = (
                        pmat_unit,
                        cla.to_device(queue, out_sc.astype(dtype)),
                    )
                    continue
            M_lv = self._probe_fmmlib_formmp(
                self._pts_c_unit, self._w_c_unit, self._V_src, b_l, rs_l, ord_lv
            )
            self._p2m_by_lev[lv] = (_pack_parity_matrix(queue, M_lv.astype(dtype)), None)
        self._p2m_setup_done = True

    def _ensure_l2p_setup(self) -> None:
        """Lazily probe FMMLib ``taeval`` matrices on first L2P call."""
        self._ensure_setup()
        if self._l2p_setup_done:
            return
        w = self.wrangler
        cfg = self.config
        queue = w.queue
        host_tree = w.tree
        dtype = self._expn_dtype
        tgt_deriv_orders = [pk.tgt_deriv_order for pk in self._parsed_tgts]
        unit_l2p_probe_cache: dict[int, tuple[list[np.ndarray], np.ndarray]] = {}
        l2p_mats_by_lev: dict[
            int, tuple[list[np.ndarray], list[np.ndarray] | None]
        ] = {}
        for lv in self._active_tgt_levels:
            ord_lv = int(w.level_orders[lv])
            b_l = float(host_tree.root_extent) * (0.5**lv)
            rs_l = float(w.level_to_rscale(lv))
            if self.is_homogeneous:
                if ord_lv not in unit_l2p_probe_cache:
                    V_unit_list = self._probe_fmmlib_taeval(
                        self._pts_c_unit, 1.0, 1.0, ord_lv
                    )
                    loc_degs = _fmmlib_expansion_degrees(
                        self.dim, w.tree_indep.eqn_letter, ord_lv
                    )
                    unit_l2p_probe_cache[ord_lv] = (V_unit_list, loc_degs)
                V_unit_list, loc_degs = unit_l2p_probe_cache[ord_lv]
                scales_list = self._verify_laplace_l2p_scaling(
                    V_unit_list,
                    loc_degs,
                    self._pts_c_unit,
                    b_l,
                    rs_l,
                    ord_lv,
                    tgt_deriv_orders,
                )
                if scales_list is not None:
                    l2p_mats_by_lev[lv] = (V_unit_list, scales_list)
                    continue
            V_lv_list = self._probe_fmmlib_taeval(self._pts_c_unit, b_l, rs_l, ord_lv)
            l2p_mats_by_lev[lv] = (V_lv_list, None)

        unit_l2p_pmat_cache: dict[
            tuple[int, int],
            tuple[_ParitySparseMatrixDev, _ParitySparseMatrixDev | None],
        ] = {}
        for k_idx, st in enumerate(self._target_states):
            l2p_by_lev: dict[int, dict[str, Any]] = {}
            for lv in self._active_tgt_levels:
                ord_lv = int(w.level_orders[lv])
                V_list, scales_list = l2p_mats_by_lev[lv]
                V_loc_k = V_list[k_idx]
                use_unit_cache = scales_list is not None and self.is_homogeneous
                P_H_use = (
                    self._P_H_base_unit
                    if self.is_homogeneous
                    else self._P_H_base_by_lev[lv]
                )
                V_H_use = (
                    self._V_H_base_unit
                    if self.is_homogeneous
                    else self._V_H_base_by_lev[lv]
                )
                assert P_H_use is not None and V_H_use is not None

                if use_unit_cache and (k_idx, ord_lv) in unit_l2p_pmat_cache:
                    D_pmat, tail_oct_pmat = unit_l2p_pmat_cache[(k_idx, ord_lv)]
                else:
                    D_k = _sparsify_projected_matrix(
                        (P_H_use @ V_loc_k).astype(dtype, copy=False),
                        V_H_use,
                        self._w_c_unit,
                    )
                    D_pmat = _pack_parity_matrix(queue, D_k, tol=0.0)
                    tail_oct_pmat = None
                    if not cfg.truncate_l2p:
                        M_rem = V_loc_k - V_H_use @ D_k
                        max_v = max(
                            float(np.max(np.abs(V_loc_k))) if V_loc_k.size else 1.0,
                            1.0,
                        )
                        if M_rem.size and float(np.max(np.abs(M_rem))) > 1e-14 * max_v:
                            M_rem_oct = _fold_general_to_octant_matrix(
                                M_rem, self._oct_meta
                            )
                            tail_oct_pmat = _pack_parity_matrix(
                                queue,
                                M_rem_oct.astype(dtype),
                                tol=0.0,
                                n_par_blocks=self._oct_meta.n_par,
                            )
                    if use_unit_cache:
                        unit_l2p_pmat_cache[(k_idx, ord_lv)] = (D_pmat, tail_oct_pmat)

                in_scale_dev = (
                    cla.to_device(queue, scales_list[k_idx].astype(dtype))
                    if scales_list is not None
                    else None
                )
                l2p_by_lev[lv] = {
                    "n_loc": int(V_loc_k.shape[1]),
                    "in_scale_dev": in_scale_dev,
                    "D_pmat": D_pmat,
                    "tail_oct_pmat": tail_oct_pmat,
                }
            st.l2p_by_lev = l2p_by_lev
        self._l2p_setup_done = True

    def _to_device_1d(self, ary: Any) -> cla.Array:
        queue = self.wrangler.queue
        if isinstance(ary, cla.Array):
            dev = ary.with_queue(queue)
            if dev.dtype != self.dtype:
                dev = dev.astype(self.dtype, queue=queue)
            return dev
        return cla.to_device(queue, np.ascontiguousarray(ary, dtype=self.dtype))

    def _split_input_to_device_1d(
        self, ary: Any
    ) -> tuple[cla.Array, cla.Array | None]:
        """Convert *ary* into ``(re_dev, im_dev)`` matching ``self.dtype``.

        For real PDEs (Laplace, ``self.dtype == float64``), purely real inputs
        return ``(re_dev, None)`` so source encoding, local ``u_p``, and
        compressed List 1 run in full-speed SIMD ``float64`` (matching
        ``sumpy_pde``); complex inputs split into ``(re_dev, im_dev)``.
        """
        queue = self.wrangler.queue
        if not self._is_real_pde:
            return self._to_device_1d(ary), None
        if isinstance(ary, cla.Array):
            if np.issubdtype(ary.dtype, np.complexfloating):
                ary_h = ary.get(queue=queue)
                re_dev = cla.to_device(
                    queue, np.ascontiguousarray(ary_h.real, dtype=self.dtype)
                )
                if bool(np.any(ary_h.imag != 0)):
                    im_dev = cla.to_device(
                        queue, np.ascontiguousarray(ary_h.imag, dtype=self.dtype)
                    )
                    return re_dev, im_dev
                return re_dev, None
            return self._to_device_1d(ary), None
        ary_np = np.asarray(ary)
        if np.iscomplexobj(ary_np):
            re_dev = cla.to_device(
                queue, np.ascontiguousarray(ary_np.real, dtype=self.dtype)
            )
            if bool(np.any(ary_np.imag != 0)):
                im_dev = cla.to_device(
                    queue, np.ascontiguousarray(ary_np.imag, dtype=self.dtype)
                )
                return re_dev, im_dev
            return re_dev, None
        return cla.to_device(queue, np.ascontiguousarray(ary_np, dtype=self.dtype)), None

    def form_multipoles(
        self,
        level_start_source_box_nrs: Any,
        source_boxes: Any,
        src_weights: Any,
    ) -> tuple[np.ndarray, SumpyTimingFuture]:
        """Form FMMLib multipole expansions via Chebyshev modal P2M."""
        self._ensure_p2m_setup()
        w = self.wrangler
        queue = w.queue
        alloc = self._mem_pool
        t0 = cl.enqueue_marker(queue)

        mpoles = w.multipole_expansion_zeros()
        if self.plan.n_active_boxes == 0:
            t1 = cl.enqueue_marker(queue)
            return mpoles, SumpyTimingFuture(queue, [], markers=(t0, t1))

        (src_w0_raw,) = src_weights
        src_w0_re_dev, src_w0_im_dev = self._split_input_to_device_1d(src_w0_raw)
        src_raw_dev, src_act_dev, evt = self._encode_src_modes(
            src_w0_re_dev, is_weighted=True
        )
        src_raw_im_dev: cla.Array | None = None
        src_act_im_dev: cla.Array | None = None
        if src_w0_im_dev is not None:
            src_raw_im_dev, src_act_im_dev, evt_im = self._encode_src_modes(
                src_w0_im_dev, is_weighted=True
            )
            evt = cl.enqueue_marker(queue, wait_for=[evt, evt_im])

        if self.config.reuse_encoded_src and getattr(
            w, "_pde_driver_pass_active", False
        ):
            src_raw_dev.add_event(evt)
            src_act_dev.add_event(evt)
            self._cached_src_raw = src_raw_dev
            self._cached_src_act = src_act_dev
            if src_raw_im_dev is not None and src_act_im_dev is not None:
                src_raw_im_dev.add_event(evt)
                src_act_im_dev.add_event(evt)
            self._cached_src_raw_im = src_raw_im_dev
            self._cached_src_act_im = src_act_im_dev
            if self.config.verify_reuse_encoded_src:
                if isinstance(src_w0_raw, cla.Array):
                    src_w0_host = src_w0_raw.get(queue=queue)
                else:
                    src_w0_host = np.asarray(src_w0_raw)
                self._cached_p2m_f_host = (
                    src_w0_host * self._inv_w_tree_host
                ).astype(self._expn_dtype, copy=False)
            else:
                self._cached_p2m_f_host = None
        else:
            self._cached_src_raw = None
            self._cached_src_act = None
            self._cached_src_raw_im = None
            self._cached_src_act_im = None
            self._cached_p2m_f_host = None

        if self.dtype != self._expn_dtype:
            evt.wait()
            src_act_h = src_act_dev.get(queue=queue)
            if src_act_im_dev is not None:
                src_act_c = (
                    src_act_h + 1j * src_act_im_dev.get(queue=queue)
                ).astype(self._expn_dtype, copy=False)
            else:
                src_act_c = np.ascontiguousarray(src_act_h, dtype=self._expn_dtype)
            src_act_p2m_dev = cla.to_device(queue, src_act_c)
        else:
            src_act_p2m_dev = src_act_dev

        level_starts = np.asarray(level_start_source_box_nrs)
        src_boxes_host = np.asarray(source_boxes)

        for lev in range(w.tree.nlevels):
            start, stop = int(level_starts[lev]), int(level_starts[lev + 1])
            if start == stop:
                continue
            src_lev_start_ibox, mp_view = w.multipole_expansions_view(mpoles, lev)
            if lev not in self._p2m_level_cache:
                lev_boxes = src_boxes_host[start:stop].astype(np.int32)
                act_ids = self._box_to_active[lev_boxes].astype(np.int32)
                valid = act_ids >= 0
                lev_boxes = lev_boxes[valid]
                act_ids = act_ids[valid]
                dst_ids = (lev_boxes - int(src_lev_start_ibox)).astype(np.int32)
                self._p2m_level_cache[lev] = (
                    cla.to_device(queue, np.ascontiguousarray(act_ids)),
                    dst_ids,
                )

            act_ids_dev, dst_ids_host = self._p2m_level_cache[lev]
            n_lv = int(dst_ids_host.size)
            if n_lv == 0:
                continue

            pmat, out_sc_dev = self._p2m_by_lev[lev]
            expn_shape = w.expansion_shape(int(w.level_orders[lev]))
            mp_lev_dev = cla.empty(
                queue, (n_lv, pmat.n_out), dtype=self._expn_dtype, allocator=alloc
            )
            evt = self._run_parity_matvec(
                src_act_p2m_dev,
                pmat,
                mp_lev_dev,
                n_boxes=n_lv,
                src_idx_dev=act_ids_dev,
                dst_idx_dev=self._box_range_dev[:n_lv],
                out_scale_dev=out_sc_dev,
                accumulate=False,
                wait_for=[evt],
            )
            mp_lev_dev.add_event(evt)
            mp_lev_host = mp_lev_dev.get(queue=queue)
            mp_view[dst_ids_host] = mp_lev_host.reshape(n_lv, *expn_shape)
            del mp_lev_dev

        if src_act_p2m_dev is not src_act_dev:
            del src_act_p2m_dev
        t1 = cl.enqueue_marker(queue, wait_for=[evt])
        return mpoles, SumpyTimingFuture(queue, [], markers=(t0, t1))

    def eval_direct(
        self,
        mode_coefs: Any,
        *,
        defer_decode: bool = False,
    ) -> tuple[Any, SumpyTimingFuture]:
        """Evaluate near-field List 1 via compressed :math:`\\mathcal{H}_p` CSR and online :math:`u_p`."""
        self._ensure_setup()
        w = self.wrangler
        queue = w.queue
        alloc = self._mem_pool
        t0 = cl.enqueue_marker(queue)

        if self.plan.n_tboxes == 0:
            self._pending_h_accum = None
            self._pending_h_accum_im = None
            t1 = cl.enqueue_marker(queue)
            return w.output_zeros(), SumpyTimingFuture(queue, [], markers=(t0, t1))

        can_reuse_cached = (
            self.config.reuse_encoded_src
            and getattr(w, "_pde_driver_pass_active", False)
            and self._cached_src_act is not None
            and self._cached_src_raw is not None
        )
        if (
            can_reuse_cached
            and self.config.verify_reuse_encoded_src
            and not getattr(w, "_pde_canonical_src_weights", False)
        ):
            if self._cached_p2m_f_host is None:
                can_reuse_cached = False
            else:
                if isinstance(mode_coefs, cla.Array):
                    mode_coefs_host = mode_coefs.get(queue=queue).astype(
                        self._expn_dtype, copy=False
                    )
                else:
                    mode_coefs_host = np.asarray(mode_coefs, dtype=self._expn_dtype)
                active_mask = self._inv_w_tree_host != 0
                can_reuse_cached = (
                    mode_coefs_host.shape == self._cached_p2m_f_host.shape
                    and bool(
                        np.allclose(
                            mode_coefs_host[active_mask],
                            self._cached_p2m_f_host[active_mask],
                            rtol=1e-12,
                            atol=1e-13,
                        )
                    )
                )

        if can_reuse_cached:
            assert self._cached_src_raw is not None
            assert self._cached_src_act is not None
            src_raw_dev = self._cached_src_raw
            src_act_dev = self._cached_src_act
            src_raw_im_dev = self._cached_src_raw_im
            src_act_im_dev = self._cached_src_act_im
            self._cached_src_raw = None
            self._cached_src_act = None
            self._cached_src_raw_im = None
            self._cached_src_act_im = None
            self._cached_p2m_f_host = None
            wait_evts = list(getattr(src_raw_dev, "events", ())) + list(
                getattr(src_act_dev, "events", ())
            )
            if src_raw_im_dev is not None:
                wait_evts.extend(getattr(src_raw_im_dev, "events", ()))
            if src_act_im_dev is not None:
                wait_evts.extend(getattr(src_act_im_dev, "events", ()))
            evt = cl.enqueue_marker(queue, wait_for=wait_evts)
        else:
            self._cached_src_raw = None
            self._cached_src_act = None
            self._cached_src_raw_im = None
            self._cached_src_act_im = None
            self._cached_p2m_f_host = None
            f_re_dev, f_im_dev = self._split_input_to_device_1d(mode_coefs)
            src_raw_dev, src_act_dev, evt = self._encode_src_modes(
                f_re_dev, is_weighted=False
            )
            src_raw_im_dev = None
            src_act_im_dev = None
            if f_im_dev is not None:
                src_raw_im_dev, src_act_im_dev, evt_im = self._encode_src_modes(
                    f_im_dev, is_weighted=False
                )
                evt = cl.enqueue_marker(queue, wait_for=[evt, evt_im])

        ntargets = int(w.tree.ntargets)
        host_pots: list[np.ndarray] = []
        pending_list: list[cla.Array] = []
        pending_im_list: list[cla.Array | None] = []

        for st in self._target_states:
            pot_dev = cla.zeros(queue, (ntargets,), dtype=self.dtype, allocator=alloc)
            u_H, evt = self._eval_direct_target(
                st,
                src_raw_dev,
                src_act_dev,
                pot_dev,
                defer_decode=defer_decode,
                evt=evt,
            )
            if u_H is not None:
                pending_list.append(u_H)
            pot_dev.add_event(evt)
            pot_re_h = pot_dev.get(queue=queue)
            del pot_dev

            if src_raw_im_dev is not None and src_act_im_dev is not None:
                pot_im_dev = cla.zeros(
                    queue, (ntargets,), dtype=self.dtype, allocator=alloc
                )
                u_H_im, evt = self._eval_direct_target(
                    st,
                    src_raw_im_dev,
                    src_act_im_dev,
                    pot_im_dev,
                    defer_decode=defer_decode,
                    evt=evt,
                )
                if defer_decode:
                    pending_im_list.append(u_H_im)
                pot_im_dev.add_event(evt)
                pot_im_h = pot_im_dev.get(queue=queue)
                del pot_im_dev
                host_pots.append((pot_re_h + 1j * pot_im_h).astype(self._expn_dtype))
            else:
                if defer_decode:
                    pending_im_list.append(None)
                host_pots.append(pot_re_h.astype(self._expn_dtype, copy=False))

        if src_raw_dev is not src_act_dev:
            del src_raw_dev
        del src_act_dev
        if src_raw_im_dev is not None and src_raw_im_dev is not src_act_im_dev:
            del src_raw_im_dev
        if src_act_im_dev is not None:
            del src_act_im_dev

        self._pending_h_accum = pending_list if defer_decode else None
        self._pending_h_accum_im = pending_im_list if defer_decode else None
        t1 = cl.enqueue_marker(queue, wait_for=[evt])
        result = host_pots[0] if len(host_pots) == 1 else obj_array_1d(host_pots)
        return result, SumpyTimingFuture(queue, [], markers=(t0, t1))

    def eval_locals(
        self,
        level_start_target_box_nrs: Any,
        target_boxes: Any,
        local_exps: Any,
    ) -> tuple[Any, SumpyTimingFuture]:
        """Project FMMLib local expansions into :math:`\\mathcal{H}_p` and decode once."""
        self._ensure_l2p_setup()
        w = self.wrangler
        queue = w.queue
        alloc = self._mem_pool
        plan = self.plan
        tf = self.config.transform
        t0 = cl.enqueue_marker(queue)

        pending_in = self._pending_h_accum
        pending_im_in = self._pending_h_accum_im
        self._pending_h_accum = None
        self._pending_h_accum_im = None
        if plan.n_tboxes == 0:
            t1 = cl.enqueue_marker(queue)
            return w.output_zeros(), SumpyTimingFuture(queue, [], markers=(t0, t1))

        level_starts = np.asarray(level_start_target_box_nrs)
        tboxes_host = np.asarray(target_boxes)

        lev_uploads: list[
            tuple[int, cla.Array, cla.Array, cla.Array | None]
        ] = []
        for lev in range(w.tree.nlevels):
            start, stop = int(level_starts[lev]), int(level_starts[lev + 1])
            if start == stop:
                continue
            tgt_lev_start_ibox, loc_view = w.local_expansions_view(local_exps, lev)
            if lev not in self._l2p_box_cache:
                lev_tboxes = tboxes_host[start:stop].astype(np.int32)
                tgt_pos = self._box_to_tgt_pos[lev_tboxes].astype(np.int32)
                valid = tgt_pos >= 0
                lev_tboxes = lev_tboxes[valid]
                tgt_pos = tgt_pos[valid]
                loc_ids = (lev_tboxes - int(tgt_lev_start_ibox)).astype(np.int32)
                tgt_gidx_lv_dev: cla.Array | None = None
                if not self.is_homogeneous:
                    tgt_gidx_lv = np.ascontiguousarray(
                        self._tgt_gidx_c_host[tgt_pos], dtype=np.int32
                    )
                    tgt_gidx_lv_dev = cla.to_device(queue, tgt_gidx_lv)
                self._l2p_box_cache[lev] = (
                    cla.to_device(queue, np.ascontiguousarray(tgt_pos)),
                    loc_ids,
                    tgt_gidx_lv_dev,
                )
            tgt_pos_dev, loc_ids_host, tgt_gidx_lv_dev = self._l2p_box_cache[lev]
            n_lv = int(loc_ids_host.size)
            if n_lv == 0:
                continue
            loc_flat = np.ascontiguousarray(
                loc_view[loc_ids_host].reshape(n_lv, -1), dtype=self._expn_dtype
            )
            lev_uploads.append(
                (lev, cla.to_device(queue, loc_flat), tgt_pos_dev, tgt_gidx_lv_dev)
            )

        ntargets = int(w.tree.ntargets)
        host_pots: list[np.ndarray] = []
        last_evt = t0

        for k_idx, st in enumerate(self._target_states):
            if not self._is_real_pde and pending_in is not None:
                u_H = pending_in[k_idx]
                evt = cl.enqueue_marker(queue, wait_for=list(getattr(u_H, "events", ())))
            else:
                u_H = cla.zeros(
                    queue,
                    (plan.n_tboxes, self.n_tgt_H),
                    dtype=self._expn_dtype,
                    allocator=alloc,
                )
                evt = cl.enqueue_marker(queue, wait_for=list(getattr(u_H, "events", ())))

            extra_tail_by_lev: dict[
                int,
                tuple[cla.Array, _ParitySparseMatrixDev, cla.Array, cla.Array | None],
            ] = {}
            keep_alive: list[cla.Array] = []

            for lev, loc_lv_dev, tgt_pos_dev, tgt_gidx_lv_dev in lev_uploads:
                info = st.l2p_by_lev[lev]
                n_lv = int(tgt_pos_dev.size)
                n_loc = int(info["n_loc"])
                in_sc_dev = info["in_scale_dev"]

                if in_sc_dev is not None:
                    loc_in = cla.empty(
                        queue, (n_lv, n_loc), dtype=self._expn_dtype, allocator=alloc
                    )
                    evt = run_gather_scale_slice(
                        queue,
                        loc_lv_dev,
                        self._box_range_dev[:n_lv],
                        in_sc_dev,
                        loc_in,
                        slice_offset=0,
                        n_slice=n_loc,
                        transform=tf,
                        wait_for=[evt, *getattr(loc_lv_dev, "events", ())],
                    )
                else:
                    loc_in = loc_lv_dev

                evt = self._run_parity_matvec(
                    loc_in,
                    info["D_pmat"],
                    u_H,
                    n_boxes=n_lv,
                    src_idx_dev=self._box_range_dev[:n_lv],
                    dst_idx_dev=tgt_pos_dev,
                    accumulate=True,
                    wait_for=[evt],
                )

                tail_pmat = info["tail_oct_pmat"]
                if tail_pmat is not None:
                    extra_tail_by_lev[lev] = (
                        loc_in,
                        tail_pmat,
                        tgt_pos_dev,
                        tgt_gidx_lv_dev,
                    )
                    keep_alive.append(loc_in)
                elif loc_in is not loc_lv_dev:
                    del loc_in

            if not self._is_real_pde:
                pot_dev = cla.zeros(
                    queue, (ntargets,), dtype=self._expn_dtype, allocator=alloc
                )
                evt = self._decode_u_H_to_pot(
                    u_H,
                    pot_dev,
                    accumulate=False,
                    extra_tail_by_lev=extra_tail_by_lev or None,
                    wait_for=[evt],
                )
                del u_H
                extra_tail_by_lev.clear()
                keep_alive.clear()
                pot_dev.add_event(evt)
                host_pots.append(pot_dev.get(queue=queue))
                del pot_dev
                last_evt = evt
                continue

            # Real PDE (Laplace): u_H from FMMLib L2P is complex128 while
            # V_H_oct and deferred List 1 u_H are float64. Combine real/imag
            # parts and decode through the real V_H_oct basis (skipping the
            # imaginary decode when the imaginary part is identically zero).
            u_H.add_event(evt)
            u_H_loc_h = u_H.get(queue=queue)
            del u_H

            u_H_re_h = np.ascontiguousarray(u_H_loc_h.real, dtype=self.dtype)
            u_H_im_h = np.ascontiguousarray(u_H_loc_h.imag, dtype=self.dtype)
            if pending_in is not None:
                p_re = pending_in[k_idx]
                u_H_re_h = u_H_re_h + p_re.get(queue=queue)
                del p_re
            p_im_present = (
                pending_im_in is not None and pending_im_in[k_idx] is not None
            )
            if p_im_present:
                assert pending_im_in is not None
                p_im = pending_im_in[k_idx]
                assert p_im is not None
                u_H_im_h = u_H_im_h + p_im.get(queue=queue)
                del p_im

            u_H_re_dev = cla.to_device(queue, u_H_re_h)
            pot_re_dev = cla.zeros(
                queue, (ntargets,), dtype=self.dtype, allocator=alloc
            )
            evt = self._decode_u_H_to_pot(
                u_H_re_dev,
                pot_re_dev,
                accumulate=False,
                extra_tail_by_lev=None,
                wait_for=[evt],
            )
            del u_H_re_dev
            pot_re_dev.add_event(evt)
            pot_re_h = pot_re_dev.get(queue=queue)
            del pot_re_dev

            re_scale = max(float(np.max(np.abs(u_H_re_h))) if u_H_re_h.size else 0.0, 1.0)
            im_max = float(np.max(np.abs(u_H_im_h))) if u_H_im_h.size else 0.0
            if p_im_present or im_max > 1e-14 * re_scale:
                u_H_im_dev = cla.to_device(queue, u_H_im_h)
                pot_im_dev = cla.zeros(
                    queue, (ntargets,), dtype=self.dtype, allocator=alloc
                )
                evt = self._decode_u_H_to_pot(
                    u_H_im_dev,
                    pot_im_dev,
                    accumulate=False,
                    extra_tail_by_lev=None,
                    wait_for=[evt],
                )
                del u_H_im_dev
                pot_im_dev.add_event(evt)
                pot_total_h = (pot_re_h + 1j * pot_im_dev.get(queue=queue)).astype(
                    self._expn_dtype
                )
                del pot_im_dev
            else:
                pot_total_h = pot_re_h.astype(self._expn_dtype)

            if extra_tail_by_lev:
                if self._oct_meta_expn is None:
                    self._oct_meta_expn = _build_octant_butterfly_meta(
                        queue, self.dim, self.q, self._expn_dtype
                    )
                om_e = self._oct_meta_expn
                pot_tail_dev = cla.zeros(
                    queue, (ntargets,), dtype=self._expn_dtype, allocator=alloc
                )
                if self.is_homogeneous:
                    y_oct_t = cla.zeros(
                        queue,
                        (plan.n_tboxes, om_e.n_par * om_e.n_oct),
                        dtype=self._expn_dtype,
                        allocator=alloc,
                    )
                    for tail_in, tail_pmat, tgt_pos_lv, _ in (
                        extra_tail_by_lev.values()
                    ):
                        n_lv = int(tgt_pos_lv.size)
                        evt = self._run_parity_matvec(
                            tail_in,
                            tail_pmat,
                            y_oct_t,
                            n_boxes=n_lv,
                            src_idx_dev=self._box_range_dev[:n_lv],
                            dst_idx_dev=tgt_pos_lv,
                            accumulate=True,
                            wait_for=[evt],
                        )
                    evt = run_octant_butterfly_scatter(
                        queue,
                        y_oct_t,
                        om_e,
                        self._tgt_gidx_c_dev,
                        pot_tail_dev,
                        accumulate=True,
                        transform=tf,
                        wait_for=[evt],
                    )
                    del y_oct_t
                else:
                    for tail_in, tail_pmat, tgt_pos_lv, tgt_gidx_lv in (
                        extra_tail_by_lev.values()
                    ):
                        assert tgt_gidx_lv is not None
                        n_lv = int(tgt_pos_lv.size)
                        y_oct_t = cla.empty(
                            queue,
                            (n_lv, om_e.n_par * om_e.n_oct),
                            dtype=self._expn_dtype,
                            allocator=alloc,
                        )
                        evt = self._run_parity_matvec(
                            tail_in,
                            tail_pmat,
                            y_oct_t,
                            n_boxes=n_lv,
                            accumulate=False,
                            wait_for=[evt],
                        )
                        evt = run_octant_butterfly_scatter(
                            queue,
                            y_oct_t,
                            om_e,
                            tgt_gidx_lv,
                            pot_tail_dev,
                            accumulate=True,
                            transform=tf,
                            wait_for=[evt],
                        )
                        del y_oct_t
                pot_tail_dev.add_event(evt)
                pot_total_h = pot_total_h + pot_tail_dev.get(queue=queue)
                del pot_tail_dev

            extra_tail_by_lev.clear()
            keep_alive.clear()
            host_pots.append(pot_total_h)
            last_evt = evt

        lev_uploads.clear()
        t1 = cl.enqueue_marker(queue, wait_for=[last_evt])
        result = host_pots[0] if len(host_pots) == 1 else obj_array_1d(host_pots)
        return result, SumpyTimingFuture(queue, [], markers=(t0, t1))


__all__ = [
    "BasePDEConformingEngine",
    "FMMLibPDEConformingEngine",
    "PDEConformingBoxcodeEngine",
]
