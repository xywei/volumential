# SPDX-License-Identifier: MIT
"""Shared setup, compatibility, precision, and target-state builders for PDE-conforming engines."""

from __future__ import annotations

import math
import warnings
from collections.abc import Callable, Sequence
from typing import TYPE_CHECKING, Any

import numpy as np
from numpy.polynomial.chebyshev import chebvander

from pytools.obj_array import new_1d as obj_array_1d

from volumential._runtime.device import resolve_transform_kind
from volumential._runtime.precision import (
    PrecisionReport,
    auto_precision_tol_for_quad_order,
    check_geometry_fp32_safe,
    device_has_native_fp16,
    device_supports_fp16,
    fp16_compressed_table_safe,
    per_box_rescale,
    resolve_precision,
)
from volumential._runtime.tensor_ops import attach_transposed_2d_cache
from volumential.fmm.list1_fold import List1FoldUnsupportedError
from volumential.fmm.pde_conforming._projected_cache import (
    build_orbit_resident_projected_tables,
)
from volumential.fmm.pde_conforming.basis import (
    _MAX_3D_SECOND_ORDER_HARM_DEG,
    _build_1d_gl_to_cheb,
    _build_equilibrated_projector_with_orthonormal,
    _build_octant_butterfly_meta,
    _build_particular_solver_derivatives,
    _default_harm_deg,
    _eval_3d_recurrence_target_basis,
    _eval_conforming_taylor_basis_numpy,
    _fold_modal_to_octant_matrix,
    _mode_parity,
    _node_projection_lebesgue,
    _OctantButterflyMeta,
    _pack_parity_matrix,
    _ParitySparseMatrixDev,
    _required_harm_deg,
    _solid_harmonic_axis_parities_3d,
    _strip_muted_bubbles_basis,
    _whole_density_particular_operator,
    build_bd_equivariant_target_basis,
    select_chebyshev_mode_indices,
)
from volumential.fmm.pde_conforming.config import (
    _parse_pde_kernel,
    _ParsedPDEKernel,
    resolve_orbit_svd_tol,
)
from volumential.fmm.pde_conforming.engine._helpers import (
    _PACKAGE_DIR,
    _get_max_node_lebesgue,
    _get_wants_orbit_fold,
    _match_starts_to_compact,
    _nearfield_payload_for_kernel,
    _PDEConformingFallbackError,
    _PDEList1Plan,
    _project_orbit_cases,
    _require_pyopencl,
    _TargetKernelState,
    _unwrap_single,
)
from volumential.fmm.pde_conforming.kernels import (
    PDEList1CPUPlan,
    PDEList1GPUPlan,
    PDEList1StreamPlan,
    PDEList1SVDFactors,
    _choose_gpu_stream_tile_b,
    _compact_index_array,
    build_pde_list1_cpu_plan,
    build_pde_list1_gpu_plan,
    build_pde_list1_orbit_plan,
    build_pde_list1_stream_plan,
)
from volumential.mesh.meshgen import _compute_box_local_ids
from volumential.tables.list1 import List1CanonicalCSRPlan, build_list1_loopy_plan


if TYPE_CHECKING:
    import pyopencl as cl
    import pyopencl.array


def _require_sumpy_local() -> Any:
    """Lazily import ``sumpy.expansion.local`` for PDE-conforming Taylor bases."""
    try:
        import sumpy.expansion.local as sel
    except ImportError as exc:
        raise ImportError(
            "PDE-conforming Sumpy Taylor basis construction requires optional "
            "BIE dependencies ('sumpy'). Install volumential[bie] "
            "(or volumential[inducer])."
        ) from exc
    return sel


def _require_sumpy_e2p() -> Any:
    """Lazily import ``sumpy.e2p.E2PFromSingleBox`` for Sumpy E2P probing."""
    try:
        from sumpy.e2p import E2PFromSingleBox
    except ImportError as exc:
        raise ImportError(
            "PDE-conforming Sumpy E2P probing requires optional BIE "
            "dependencies ('sumpy'). Install volumential[bie] "
            "(or volumential[inducer])."
        ) from exc
    return E2PFromSingleBox


def _check_common_compatibility_impl(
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

    from volumential.kernels.symmetry import (
        get_kernel_scaling_policy,
        scaling_power_and_log_flag,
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


def _check_node_projection_impl(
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
    max_node_lebesgue = _get_max_node_lebesgue()
    if not lam <= max_node_lebesgue:
        raise _PDEConformingFallbackError(
            f"nodal projection onto H_{deg_H} has Lebesgue constant "
            f"{lam:.3g} > {max_node_lebesgue:g} (rank {rank} of "
            f"{n_cols} on {V_H.shape[0]} nodes)"
        )


def _resolve_precision_state_impl(
    self,
    dtype: np.dtype,
    q: int,
    queue: cl.CommandQueue,
    *,
    root_extent: float | None = None,
    min_level: int = 0,
    max_level: int = 0,
) -> None:
    """Resolve per-stage dtypes and populate ``precision_report`` and dtype attributes."""
    cfg = self.config
    wrangler_dtype = np.dtype(dtype)
    is_cplx = wrangler_dtype.kind == "c"
    req_tol = (
        float(cfg.precision_tol)
        if cfg.precision_tol is not None
        else (1e-5 if q <= 4 else 1e-9)
    )
    dim_w = int(
        getattr(
            getattr(self.wrangler, "geometry", None),
            "dim",
            getattr(getattr(self.wrangler, "tree", None), "dimensions", 3),
        )
    )
    eff_tol = (
        auto_precision_tol_for_quad_order(
            req_tol,
            quad_order=q,
            dim=dim_w,
            pde_conforming=True,
            fp64_max_tol=self._precision_policy.fp64_max_tol,
            fp32_max_tol=self._precision_policy.fp32_max_tol,
        )
        if cfg.precision == "auto"
        else req_tol
    )
    cl_dev = getattr(queue, "device", None)
    has_fp16 = (
        device_has_native_fp16(cl_dev, backend=cfg.effective_backend)
        if cfg.precision == "auto"
        else device_supports_fp16(cl_dev)
    )
    base_report = resolve_precision(
        cfg.precision,
        eps=eff_tol,
        has_fp16=has_fp16,
        dtype=wrangler_dtype if cfg.precision == "fp64" else None,
        is_complex=is_cplx,
        policy=self._precision_policy,
    )
    fb_reason = base_report.fallback_reason
    rep_source = base_report.source
    rep_margin = base_report.dynamic_range_safety_margin
    rep_eps = base_report.eps
    if eff_tol < req_tol:
        rep_eps = req_tol
        if base_report.resolved == "fp64":
            fb_reason = "high_order_fp32_conditioning"
        elif base_report.resolved == "fp32":
            fb_reason = "high_order_fp16_conditioning"
    resolved_mode = base_report.resolved
    if root_extent is not None and resolved_mode in ("fp32", "fp16", "mixed"):
        geom_check = check_geometry_fp32_safe(
            root_extent,
            dim=dim_w,
            min_level=min_level,
            max_level=max_level,
            policy=self._precision_policy,
        )
        if not geom_check.fp32_safe:
            if self._precision_policy.allow_fallback:
                resolved_mode = "fp64"
                rep_source = "fallback_dynamic_range"
                rep_margin = geom_check.safety_margin
                fb_reason = geom_check.reason or "geometry_scale_overflow"
            else:
                raise OverflowError(
                    f"Domain geometry scale ({geom_check.reason}; "
                    f"root_extent={root_extent:.3e}, levels=[{min_level}, {max_level}]) "
                    f"cannot be represented safely in {resolved_mode}; "
                    "use precision='fp64' or enable allow_fallback"
                )
    if wrangler_dtype in (np.dtype(np.float32), np.dtype(np.complex64)) and resolved_mode == "fp64":
        resolved_mode = "fp32"

    narrow_dt = np.dtype(np.complex64 if is_cplx else np.float32)
    work_dt = narrow_dt if resolved_mode in ("fp32", "fp16") else wrangler_dtype
    far_dt = wrangler_dtype if resolved_mode == "fp64" else narrow_dt
    fp16_table_ok = fp16_compressed_table_safe(
        req_tol, quad_order=q, dim=dim_w, pde_conforming=True
    )
    use_fp16_leaf = (resolved_mode == "fp16") and (not is_cplx)
    use_fp16_tables = use_fp16_leaf and fp16_table_ok
    if use_fp16_leaf and not fp16_table_ok and fb_reason is None:
        fb_reason = "high_order_fp16_table_promoted_fp32"
    storage_name = "float16" if use_fp16_tables else work_dt.name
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
    work_real_dt = np.dtype(np.float64) if resolved_mode == "fp64" else base_report.work_real_dtype
    work_cplx_dt = np.dtype(np.complex128) if resolved_mode == "fp64" else base_report.work_complex_dtype
    stor_dt = np.dtype(np.float64) if resolved_mode == "fp64" else (
        np.dtype(np.float32) if (resolved_mode == "fp16" and not use_fp16_tables) else base_report.storage_dtype
    )
    self.precision_report = PrecisionReport(
        requested=base_report.requested,
        resolved=resolved_mode,
        work_real_dtype=work_real_dt,
        work_complex_dtype=work_cplx_dt,
        storage_dtype=stor_dt,
        vram_ratio_vs_fp64=vram_ratios[resolved_mode],
        stage_dtypes=pde_stages,
        eps=rep_eps,
        source=rep_source,
        dynamic_range_safety_margin=rep_margin,
        fallback_reason=fb_reason,
    )
    self.precision_mode = resolved_mode
    self.wrangler_dtype = wrangler_dtype
    self.dtype = work_dt
    self.far_dtype = far_dt
    self.output_dtype = work_dt if cfg.return_work_dtype else wrangler_dtype
    self._use_fp16_storage = use_fp16_leaf
    self._use_fp16_table_storage = use_fp16_tables
    self._use_fp16_complex_leaf = (resolved_mode == "fp16") and is_cplx


def _build_per_kernel_raw_plans_impl(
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
    nlists_dev: pyopencl.array.Array,
    engine_name: str,
) -> list[tuple[list[Any], Any, Callable[[int, int], np.ndarray], Any, List1CanonicalCSRPlan, bool]]:
    """Validate tables and construct canonical List 1 CSR plans for each target kernel."""
    from volumential.kernels.symmetry import (
        CASE_ENCODING_BIAS_DEFAULT,
        check_single_table_source_levels,
        get_kernel_scaling_policy,
        scaling_power_and_log_flag,
    )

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


def _fold_and_pack_octant_impl(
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


def _probe_sumpy_e2p_basis_impl(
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
    E2PFromSingleBox = _require_sumpy_e2p()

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


def _build_target_kernel_state_impl(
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
    cl, cla = _require_pyopencl()
    queue = self.wrangler.queue
    cfg = self.config
    tables, orbit_meta, unpack_orbit_matrix, _policy, plan, _is_per_lev = raw_entry
    tbl0 = tables[0]
    tbl_ext0 = float(tbl0.source_box_extent)
    d_alpha, d_ord, d_sgn = pk.total_deriv_alpha, pk.total_deriv_order, pk.deriv_sign
    up_pow = pk.base_power - d_ord
    up_col_par = [p ^ pk.up_parity_flip for p in src_raw_par]

    S_up_oct_unit: _ParitySparseMatrixDev | None = None
    tbox_up_scale_dev: pyopencl.array.Array | None = None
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

    disp_w_src_dev: pyopencl.array.Array | None = None
    disp_source_factor_dev: pyopencl.array.Array | None = None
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
            use_fp16_storage=getattr(
                self, "_use_fp16_table_storage", self._use_fp16_storage
            ),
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
    T_cases_T_dev: pyopencl.array.Array | dict[int, pyopencl.array.Array] | None = None
    T_cases_T_keep: np.ndarray | dict[int, np.ndarray] | None = None
    T_cases_fp16_bits: dict[int, pyopencl.array.Array | np.ndarray] | None = None
    T_cases_fp16_scales: dict[int, pyopencl.array.Array | np.ndarray] | None = None
    pair_cid_dev: pyopencl.array.Array | None = None
    pair_scale_dev: pyopencl.array.Array | None = None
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

    if getattr(self, "_use_fp16_table_storage", self._use_fp16_storage):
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


def _setup_common_impl(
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
    nlists_dev: pyopencl.array.Array,
    probe_conforming_basis: Callable[
        [Any, Any, np.ndarray, int, int, float | None, int | None], np.ndarray
    ],
    engine_name: str,
) -> dict[str, Any]:
    """Build shared geometry, Chebyshev/bubble bases, ``H_{deg_H}``, and List 1 state."""
    _, cla = _require_pyopencl()

    w = self.wrangler
    cfg = self.config
    queue = w.queue
    q = int(w.quad_order)
    n_q = q**dim
    active_lev_mask = np.asarray(raw_counts) == n_q
    if np.any(active_lev_mask):
        act_levs = box_levels_host[: len(raw_counts)][active_lev_mask]
        min_act_lev = int(np.min(act_levs))
        max_act_lev = int(np.max(act_levs))
    elif box_levels_host.size > 0:
        min_act_lev = int(np.min(box_levels_host))
        max_act_lev = int(np.max(box_levels_host))
    else:
        min_act_lev = max_act_lev = 0
    _resolve_precision_state_impl(
        self,
        dtype,
        q,
        queue,
        root_extent=float(root_extent),
        min_level=min_act_lev,
        max_level=max_act_lev,
    )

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

    tgt_pos_by_lev_dev: dict[int, pyopencl.array.Array] = {}
    tgt_act_by_lev_dev: dict[int, pyopencl.array.Array] = {}
    tgt_gidx_by_lev_dev: dict[int, pyopencl.array.Array] = {}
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
    self.uses_folded_list1 = _get_wants_orbit_fold()(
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
        sel = _require_sumpy_local()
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

    v_mats_vh = (
        (V_H_base_unit,)
        if (is_homogeneous and V_H_base_unit is not None)
        else tuple(V_H_base_by_lev.values())
    )
    vh_2_to_inf = max(
        (
            float(np.max(np.linalg.norm(vm, axis=1)))
            for vm in v_mats_vh
            if vm.size
        ),
        default=1.0,
    )
    if self._use_fp16_table_storage:
        req_tol_vh = (
            float(cfg.precision_tol)
            if cfg.precision_tol is not None
            else (1e-5 if q <= 4 else 1e-9)
        )
        if not fp16_compressed_table_safe(
            req_tol_vh,
            quad_order=q,
            dim=dim,
            pde_conforming=True,
            vh_2_to_inf=vh_2_to_inf,
        ):
            self._use_fp16_table_storage = False
            rep_cur = self.precision_report
            new_stages = dict(rep_cur.stage_dtypes)
            new_stages["storage"] = self.dtype.name
            self.precision_report = PrecisionReport(
                requested=rep_cur.requested,
                resolved=rep_cur.resolved,
                work_real_dtype=rep_cur.work_real_dtype,
                work_complex_dtype=rep_cur.work_complex_dtype,
                storage_dtype=self.dtype,
                vram_ratio_vs_fp64=rep_cur.vram_ratio_vs_fp64,
                stage_dtypes=new_stages,
                eps=rep_cur.eps,
                source=rep_cur.source,
                dynamic_range_safety_margin=rep_cur.dynamic_range_safety_margin,
                fallback_reason=(
                    rep_cur.fallback_reason
                    or "high_order_fp16_table_promoted_fp32"
                ),
            )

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
    if (
        eff_svd_tol is not None
        and cfg.orbit_svd_tol == "auto"
        and use_orbit_resident
        and vh_2_to_inf > 1.0
    ):
        # Orbit-resident SVD compresses the modal matrix T_orb directly
        # (unlike the expanded-case path, which already weights by the
        # Euclidean QR factor R_H of V_H so nodal L^2/L^inf error is bounded
        # directly). Scale the automatic modal SVD cutoff by the exact 2->inf
        # nodal amplification norm ||V_H||_{2->inf} of the target basis (which
        # grows as ~0.15*q^3 in 3D, e.g. ~164 at q=10) so pointwise L^inf
        # error stays within the requested tolerance on multi-scale sources.
        eff_svd_tol = max(eff_svd_tol / vh_2_to_inf, 1e-15)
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
    self._box_range_slices: dict[int, pyopencl.array.Array] = {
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
