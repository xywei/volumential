# SPDX-License-Identifier: MIT
"""Shared setup, compatibility, precision, and target-state builders."""

from __future__ import annotations

import math
import warnings
from collections.abc import Callable
from dataclasses import replace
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

_RawKernelEntry = tuple[
    list[Any], Any, Callable[[int, int], np.ndarray],
    Any, List1CanonicalCSRPlan, bool,
]
_SUMPY_HINT = (
    "optional BIE dependencies ('sumpy'). Install volumential[bie] "
    "(or volumential[inducer])."
)


def _require_sumpy_local() -> Any:
    """Lazily import ``sumpy.expansion.local`` for PDE-conforming Taylor bases."""
    try:
        import sumpy.expansion.local as sel
    except ImportError as exc:
        raise ImportError(
            f"PDE-conforming Sumpy Taylor basis construction requires {_SUMPY_HINT}"
        ) from exc
    return sel


def _require_sumpy_e2p() -> Any:
    """Lazily import ``sumpy.e2p.E2PFromSingleBox`` for Sumpy E2P probing."""
    try:
        from sumpy.e2p import E2PFromSingleBox
    except ImportError as exc:
        raise ImportError(
            f"PDE-conforming Sumpy E2P probing requires {_SUMPY_HINT}"
        ) from exc
    return E2PFromSingleBox


def _resolve_kernel_scaling(
    wrangler: Any, queue: cl.CommandQueue, out_knl: Any, tables: list[Any]
) -> tuple[Any, Any, Any]:
    """Return ``(payload, policy, scaling_info)`` for *out_knl* and *tables*."""
    from volumential.kernels.symmetry import (
        get_kernel_scaling_policy,
        scaling_power_and_log_flag,
    )

    payload, _ = _nearfield_payload_for_kernel(wrangler, queue, out_knl, tables)
    n_tbl = int(payload["table_data_shapes"]["n_tables"])
    policy = get_kernel_scaling_policy(
        out_knl, n_tbl, wrangler.list1_extra_kwargs, box_name="sbox"
    )
    return (
        payload,
        policy,
        scaling_power_and_log_flag(out_knl, n_tbl, wrangler.list1_extra_kwargs),
    )


def _check_common_compatibility_impl(
    wrangler: Any, *, device_tree: Any, root_extent: float, dim: int,
    counts: np.ndarray, box_levels: np.ndarray,
    target_filter: Callable[[_ParsedPDEKernel], str | None] | None = None,
    check_custom_table_extent: bool = False,
) -> tuple[bool, str, list[_ParsedPDEKernel]]:
    """Run compatibility checks shared by Sumpy and FMMLib engines."""
    q = int(wrangler.quad_order)
    for bad, msg in (
        (dim not in (2, 3), f"dim={dim} not in (2, 3)"),
        (q < 2, f"quad_order={q} < 2"),
        (
            int(getattr(wrangler, "potential_kind", 1)) != 1,
            f"potential_kind={wrangler.potential_kind} != 1",
        ),
        (bool(wrangler.source_extra_kwargs), "extra source kwargs present"),
        (
            not getattr(device_tree, "sources_are_targets", False),
            "tree.sources_are_targets is False",
        ),
        (not wrangler.tree_indep.target_kernels, "empty target_kernels"),
    ):
        if bad:
            return False, msg, []

    target_kernels = wrangler.tree_indep.target_kernels
    kkw = wrangler.kernel_extra_kwargs or {}
    parsed_tgts: list[_ParsedPDEKernel] = []
    for knl in target_kernels:
        pk = _parse_pde_kernel(knl, kkw)
        if pk is None or pk.dim != dim:
            return False, f"unsupported target kernel {knl!r}", []
        if target_filter is not None and (err := target_filter(pk)) is not None:
            return False, err, []
        parsed_tgts.append(pk)

    ref0 = parsed_tgts[0]
    if extra_k := set(kkw) - set(ref0.param_names):
        return False, f"unsupported extra kernel kwargs {sorted(extra_k)}", []
    if any(
        pk.base_kernel != ref0.base_kernel or pk.sigma != ref0.sigma
        for pk in parsed_tgts[1:]
    ):
        return False, "mixed base kernels across target_kernels", []

    n_q = q**dim
    if np.any((counts != 0) & (counts != n_q)):
        return False, "partially populated boxes detected", []

    act_levels = box_levels[: len(counts)][counts == n_q]
    if ref0.sigma != 0.0 and act_levels.size:
        b_max = float(root_extent) * (0.5 ** int(np.min(act_levels)))
        if abs(ref0.sigma) * b_max**2 > 25.0:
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
        if any(
            not (hasattr(t, "data") and hasattr(t, "source_box_extent"))
            for t in tables
        ):
            return (
                False,
                f"near-field table for {out_knl!r} lacks required data attributes",
                [],
            )
        _, policy, s_info = _resolve_kernel_scaling(
            wrangler, wrangler.queue, out_knl, tables
        )
        if s_info is None:
            return (
                False,
                f"unsupported custom List 1 scaling policy for {out_knl!r}",
                [],
            )
        exp_pow = pk.base_power - pk.total_deriv_order
        if policy.mode == "canonical_single_table" and s_info[0] != exp_pow:
            return (
                False,
                f"List 1 scaling power {s_info[0]} does not match "
                f"expected {exp_pow} for {out_knl!r}",
                [],
            )
        if (
            check_custom_table_extent
            and policy.mode in ("custom_single_table", "fixed_single_table")
            and act_levels.size
        ):
            tbl_ext = float(tables[0].source_box_extent)
            for lv in np.unique(act_levels).tolist():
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
    self: Any, V_H: np.ndarray, P_H: np.ndarray, deg_H: int, *,
    n_basis_cols: int | None = None,
) -> None:
    """Record rank and Lebesgue constant of ``V_H P_H``; reject unstable ones."""
    lam = _node_projection_lebesgue(V_H, P_H)
    rank = int(round(float(np.real(np.trace(V_H @ P_H)))))
    self.node_lebesgue = max(float(getattr(self, "node_lebesgue", 0.0)), lam)
    prev = getattr(self, "harm_rank", None)
    self.harm_rank = rank if prev is None else min(int(prev), rank)
    n_cols = int(V_H.shape[1]) if n_basis_cols is None else int(n_basis_cols)
    max_leb = _get_max_node_lebesgue()
    if not lam <= max_leb:
        raise _PDEConformingFallbackError(
            f"nodal projection onto H_{deg_H} has Lebesgue constant "
            f"{lam:.3g} > {max_leb:g} "
            f"(rank {rank} of {n_cols} on {V_H.shape[0]} nodes)"
        )


def _default_req_tol(cfg: Any, q: int) -> float:
    """Return requested precision tolerance for *cfg* and *q*."""
    if cfg.precision_tol is not None:
        return float(cfg.precision_tol)
    return 1e-3 if cfg.precision in ("fp16", "fp16_mixed") else (
        1e-5 if q <= 4 else 1e-9
    )


def _resolve_precision_state_impl(
    self: Any, dtype: np.dtype[Any], q: int, queue: cl.CommandQueue, *,
    root_extent: float | None = None, min_level: int = 0, max_level: int = 0,
) -> None:
    """Resolve per-stage dtypes and populate ``precision_report``."""
    cfg, pol, w_dt = self.config, self._precision_policy, np.dtype(dtype)
    is_cplx = w_dt.kind == "c"
    req_tol = _default_req_tol(cfg, q)
    dim_w = int(
        getattr(
            getattr(self.wrangler, "geometry", None),
            "dim",
            getattr(getattr(self.wrangler, "tree", None), "dimensions", 3),
        )
    )
    is_fp16_mode = cfg.precision in ("fp16", "fp16_mixed")
    eff_tol: float | None = (
        auto_precision_tol_for_quad_order(
            req_tol, quad_order=q, dim=dim_w, pde_conforming=True,
            fp64_max_tol=pol.fp64_max_tol, fp32_max_tol=pol.fp32_max_tol,
        )
        if cfg.precision == "auto"
        else (None if (cfg.precision_tol is None and is_fp16_mode) else req_tol)
    )
    cl_dev = getattr(queue, "device", None)
    has_fp16 = (
        device_has_native_fp16(cl_dev, backend=cfg.effective_backend)
        if cfg.precision == "auto" else device_supports_fp16(cl_dev)
    )
    rep = resolve_precision(
        cfg.precision, eps=eff_tol, has_fp16=has_fp16,
        dtype=w_dt if cfg.precision == "fp64" else None,
        is_complex=is_cplx, policy=pol,
    )
    resolved, fb_reason, rep_src = rep.resolved, rep.fallback_reason, rep.source
    rep_margin, rep_eps = rep.dynamic_range_safety_margin, rep.eps
    if eff_tol is not None and eff_tol < req_tol:
        rep_eps = req_tol
        fb_reason = {
            "fp64": "high_order_fp32_conditioning",
            "fp32": "high_order_fp16_conditioning",
        }.get(resolved, fb_reason)
    if root_extent is not None and resolved in ("fp32", "fp16", "mixed"):
        gc = check_geometry_fp32_safe(
            root_extent, dim=dim_w, min_level=min_level,
            max_level=max_level, policy=pol,
        )
        if not gc.fp32_safe:
            if not pol.allow_fallback:
                raise OverflowError(
                    f"Domain geometry scale ({gc.reason}; "
                    f"root_extent={root_extent:.3e}, "
                    f"levels=[{min_level}, {max_level}]) cannot be represented "
                    f"safely in {resolved}; use precision='fp64' or enable "
                    "allow_fallback"
                )
            resolved, rep_src = "fp64", "fallback_dynamic_range"
            rep_margin, fb_reason = (
                gc.safety_margin, gc.reason or "geometry_scale_overflow"
            )
    if w_dt in (np.dtype(np.float32), np.dtype(np.complex64)) and resolved == "fp64":
        resolved = "fp32"

    narrow_dt = np.dtype(np.complex64 if is_cplx else np.float32)
    work_dt = narrow_dt if resolved in ("fp32", "fp16") else w_dt
    far_dt = w_dt if resolved == "fp64" else narrow_dt
    fp16_ok = fp16_compressed_table_safe(
        req_tol, quad_order=q, dim=dim_w, pde_conforming=True
    )
    use_fp16 = (resolved == "fp16") and (not is_cplx) and fp16_ok
    if resolved == "fp16" and (not is_cplx) and not fp16_ok and fb_reason is None:
        fb_reason = "high_order_fp16_table_promoted_fp32"
    vram_r = {
        "fp64": 1.0, "fp32": 0.5,
        "fp16": 0.5 if is_cplx else 0.25, "mixed": 0.85,
    }
    out_acc = (
        work_dt.name
        if (resolved in ("fp32", "fp16") and cfg.return_work_dtype) else w_dt.name
    )
    stor_dt = (
        np.dtype(np.float64) if resolved == "fp64"
        else (
            np.dtype(np.float32)
            if (resolved == "fp16" and not use_fp16) else rep.storage_dtype
        )
    )
    self.precision_report = PrecisionReport(
        requested=rep.requested, resolved=resolved,
        work_real_dtype=(
            np.dtype(np.float64) if resolved == "fp64" else rep.work_real_dtype
        ),
        work_complex_dtype=(
            np.dtype(np.complex128) if resolved == "fp64" else rep.work_complex_dtype
        ),
        storage_dtype=stor_dt, vram_ratio_vs_fp64=vram_r[resolved],
        stage_dtypes={
            "geometry": "float64", "tables": "float64",
            "basis": "complex128" if is_cplx else "float64",
            "storage": "float16" if use_fp16 else work_dt.name,
            "list1": work_dt.name, "u_p": work_dt.name,
            "p2m": far_dt.name, "l2p": far_dt.name, "output_accum": out_acc,
        },
        eps=rep_eps, source=rep_src,
        dynamic_range_safety_margin=rep_margin, fallback_reason=fb_reason,
    )
    self.precision_mode, self.wrangler_dtype = resolved, w_dt
    self.dtype, self.far_dtype = work_dt, far_dt
    self.output_dtype = work_dt if cfg.return_work_dtype else w_dt
    self._use_fp16_storage = self._use_fp16_table_storage = use_fp16
    self._use_fp16_complex_leaf = (resolved == "fp16") and is_cplx and fp16_ok


def _build_per_kernel_raw_plans_impl(
    self: Any, target_kernels: list[Any], *, device_tree: Any, root_extent: float,
    n_q: int, raw_counts: np.ndarray, box_centers_host: np.ndarray,
    box_levels_host: np.ndarray, box_starts_tgt_host: np.ndarray,
    trav_tboxes_host: np.ndarray, trav_nstarts_host: np.ndarray,
    trav_nlists_host: np.ndarray, nlists_dev: pyopencl.array.Array,
    engine_name: str,
) -> list[_RawKernelEntry]:
    """Validate tables and construct canonical List 1 CSR plans per target."""
    from volumential.kernels.symmetry import (
        CASE_ENCODING_BIAS_DEFAULT,
        check_single_table_source_levels,
    )

    w, q = self.wrangler, self.wrangler.queue
    counts_h = np.zeros(int(box_centers_host.shape[1]), dtype=np.int32)
    counts_h[: len(raw_counts)] = raw_counts
    local_ids_h = _compute_box_local_ids(q, device_tree, n_q).get(q)
    bias = float(
        (w.list1_extra_kwargs or {}).get(
            "case_encoding_bias", CASE_ENCODING_BIAS_DEFAULT
        )
    )
    out: list[_RawKernelEntry] = []
    for out_knl in target_kernels:
        tables = w.near_field_table[repr(out_knl)]
        tbl_ext = float(tables[0].source_box_extent)
        tbl_slev = round(math.log2(float(root_extent) / tbl_ext))
        payload, policy, s_info = _resolve_kernel_scaling(w, q, out_knl, tables)
        if s_info is None:
            raise RuntimeError(
                f"{engine_name} requires supported scaling policy for {out_knl!r}"
            )
        check_single_table_source_levels(
            q, policy, nlists_dev, device_tree.box_levels, tbl_slev,
            validation_cache=w._table_layout_validation_cache,
        )
        orbit_meta = payload["get_orbit_metadata"]()
        plan = build_list1_loopy_plan(
            queue=q, orbit_data=orbit_meta, box_centers=box_centers_host,
            box_levels=box_levels_host, box_target_starts=box_starts_tgt_host,
            box_target_counts=counts_h, particle_local_ids=local_ids_h,
            target_boxes=trav_tboxes_host,
            neighbor_source_boxes_starts=trav_nstarts_host,
            neighbor_source_boxes_lists=trav_nlists_host,
            root_extent=float(root_extent), table_root_extent=tbl_ext,
            table_starting_level=tbl_slev, case_encoding_bias=bias,
            scaling_power=int(s_info[0]), has_log_disp=s_info[1],
            per_level_tables=(policy.mode == "per_level_tables"),
            potential_kind=int(w.potential_kind),
        )
        if plan is None:
            raise RuntimeError(f"{engine_name} requires fully populated q^d boxes")
        out.append((
            tables, orbit_meta, payload["unpack_orbit_matrix"],
            policy, plan, policy.mode == "per_level_tables",
        ))
    return out


def _fold_and_pack_octant_impl(
    self: Any, mat: np.ndarray, col_parities: list[int], dtype: np.dtype[Any], *,
    oct_meta: _OctantButterflyMeta | None = None, verify_tol: float = 1e-11,
) -> _ParitySparseMatrixDev:
    """Fold *mat* into positive-octant parity sectors and pack to device."""
    om = self._oct_meta if oct_meta is None else oct_meta
    m_oct = _fold_modal_to_octant_matrix(
        mat, col_parities, om, verify_tol=verify_tol
    )
    return _pack_parity_matrix(
        self.wrangler.queue, m_oct.astype(dtype), tol=0.0, n_par_blocks=om.n_par
    )


def _probe_sumpy_e2p_basis_impl(
    self: Any, actx: Any, loc_exp: Any, out_knl: Any, pts_c_unit: np.ndarray,
    b_ext: float, rscale: float, *, dim: int,
    col_indices: list[int] | None = None, probe_dtype: Any,
    out_dtype: np.dtype[Any],
) -> np.ndarray:
    """Evaluate or probe Sumpy ``E2PFromSingleBox`` on a box of extent *b_ext*."""
    e2p_cls = _require_sumpy_e2p()
    pts_sc, kkw = b_ext * pts_c_unit, self.wrangler.kernel_extra_kwargs or {}
    loc_base = loc_exp.with_kernel(out_knl.get_base_kernel())
    fast = _eval_conforming_taylor_basis_numpy(
        loc_base, out_knl, pts_sc, rscale, kernel_extra_kwargs=kkw,
        col_indices=col_indices, out_dtype=out_dtype,
    )
    if fast is not None:
        return fast
    n_q, n_loc = pts_c_unit.shape[1], len(loc_exp)
    cols = list(range(n_loc)) if col_indices is None else col_indices
    n_cols = len(cols)
    eye = np.zeros((n_cols, n_loc), dtype=probe_dtype)
    eye[np.arange(n_cols), cols] = 1.0
    tgt = np.tile(pts_sc, (1, n_cols))
    starts = _compact_index_array(np.arange(n_cols + 1, dtype=np.int64) * int(n_q))
    pot_d = _unwrap_single(
        e2p_cls(loc_base, [out_knl])(
            actx,
            centers=actx.from_numpy(np.zeros((dim, n_cols), dtype=np.float64)),
            targets=obj_array_1d([
                actx.from_numpy(np.ascontiguousarray(tgt[a])) for a in range(dim)
            ]),
            target_boxes=actx.from_numpy(np.arange(n_cols, dtype=np.int32)),
            box_target_starts=actx.from_numpy(starts),
            box_target_counts_nonchild=actx.from_numpy(
                np.full(n_cols, n_q, dtype=np.int32)
            ),
            src_expansions=actx.from_numpy(eye),
            rscale=float(rscale), src_base_ibox=0, **kkw,
        )
    )
    return np.ascontiguousarray(actx.to_numpy(pot_d).reshape(n_cols, n_q).T)


def _compact_unique_case_keys(
    plan: List1CanonicalCSRPlan, pair_case_h: np.ndarray, pair_mat_h: np.ndarray,
    csr_starts_h: np.ndarray, n_orbits: int, is_homogeneous: bool,
    tbox_levels: np.ndarray, active_tgt_levels: list[int],
) -> tuple[list[tuple[int, int, int]], np.ndarray]:
    """Compress ``(tlev, tgt_lv, case_id)`` tuples across all List 1 pairs."""
    if plan.n_pairs <= 0:
        return [(0, active_tgt_levels[0] if active_tgt_levels else 0, 0)], (
            np.zeros(0, dtype=np.int32)
        )
    p_tl = (pair_mat_h[: plan.n_pairs] // n_orbits).astype(np.int64, copy=False)
    p_c = pair_case_h[: plan.n_pairs].astype(np.int64, copy=False)
    p_lv = (
        np.zeros(plan.n_pairs, dtype=np.int64)
        if is_homogeneous
        else np.repeat(tbox_levels, np.diff(csr_starts_h)).astype(
            np.int64, copy=False
        )
    )
    c_sp, lv_sp = max(int(p_c.max()) + 1, 1), max(int(p_lv.max()) + 1, 1)
    packed = (p_tl * lv_sp + p_lv) * c_sp + p_c
    max_k = int(packed.max())
    if max_k < 1_000_000:
        uniq = np.flatnonzero(np.bincount(packed, minlength=max_k + 1) > 0)
        lut = np.empty(max_k + 1, dtype=np.int32)
        lut[uniq] = np.arange(uniq.size, dtype=np.int32)
        pair_cid = np.ascontiguousarray(lut[packed], dtype=np.int32)
    else:
        uniq, inv = np.unique(packed, return_inverse=True)
        pair_cid = np.ascontiguousarray(inv, dtype=np.int32)
    u_rem = uniq // c_sp
    return (
        list(zip(
            (u_rem // lv_sp).tolist(), (u_rem % lv_sp).tolist(),
            (uniq % c_sp).tolist(), strict=True,
        )),
        pair_cid,
    )


def _pack_list1_storage(
    self: Any, cla: Any, tf_kind: str, n_comp: int, csr_starts_h: np.ndarray,
    pair_sbox_h: np.ndarray, pair_cid: np.ndarray, pair_sc: np.ndarray,
    t_cases_h: np.ndarray | None, dense_h: dict[int, np.ndarray],
    svd_h: dict[int, tuple[np.ndarray, np.ndarray]], use_fp16: bool, has_disp: bool,
) -> tuple[dict[str, Any], int, int, int, bool]:
    """Pack projected List 1 cases into FP16, SVD, streamed, or resident form."""
    q, cfg, n_src, n_tgt = (
        self.wrangler.queue, self.config, self.n_src, self.n_tgt_H
    )
    case_b = n_src * n_tgt * int(self.dtype.itemsize)
    dense_b = n_comp * case_b
    svd_b = sum(int(u.nbytes + v.nbytes) for u, v in svd_h.values())
    st_kw: dict[str, Any] = {
        "T_cases_T_dev": None, "T_cases_T_host": None, "pair_cid_dev": None,
        "pair_scale_dev": None, "gpu_plan": None, "cpu_plan": None,
        "stream_plan": None, "svd_factors": None,
        "T_cases_fp16_bits": None, "T_cases_fp16_scales": None,
    }
    dev_b = 0

    def _mk_stream(cpu_tile: int) -> PDEList1StreamPlan:
        """Build a case-streamed List 1 plan with appropriate tile width."""
        tb = (
            _choose_gpu_stream_tile_b(
                q, n_tgt, self.dtype, n_src=n_src,
                gemm_threshold_bytes=cfg.list1_stream_gemm_threshold_bytes,
            )
            if tf_kind == "gpu" else cpu_tile
        )
        return build_pde_list1_stream_plan(
            q, csr_starts_h, pair_sbox_h, pair_cid, pair_sc, tile_b=tb
        )

    def _pack_svd(dkeys: frozenset[int], use_str: bool, eff_b: int) -> int:
        """Populate ``st_kw['svd_factors']`` and return device bytes used."""
        ranks = {c: int(uv[0].shape[1]) for c, uv in svd_h.items()}
        f_dev = None if use_str else {
            c: (cla.to_device(q, u), cla.to_device(q, v))
            for c, (u, v) in svd_h.items()
        }
        st_kw["svd_factors"] = PDEList1SVDFactors(
            ranks=ranks, factors_host=svd_h if use_str else None,
            factors_dev=f_dev, dense_case_ids=dkeys, n_src=n_src, n_tgt=n_tgt,
            total_dense_bytes=dense_b, total_effective_bytes=eff_b,
        )
        if not use_str:
            svd_h.clear()
        return 0 if use_str else svd_b

    if use_fp16:
        assert svd_h or t_cases_h is not None
        dmap = (
            dense_h if svd_h
            else {c: t_cases_h[c] for c in range(n_comp)}  # type: ignore[index]
        )
        bits_h, sc_h, fp16_b = {}, {}, 0
        for cid, arr in dmap.items():
            f16_t, sc_c = per_box_rescale(np.ascontiguousarray(arr.T, np.float32))
            bu = np.ascontiguousarray(f16_t.T.view(np.uint16))
            bits_h[cid], sc_h[cid] = bu, sc_c
            fp16_b += int(bu.nbytes + sc_c.nbytes)
        tbl_b = fp16_b + svd_b
        use_str = tbl_b > int(cfg.list1_stream_threshold_bytes)
        st_kw["stream_plan"] = _mk_stream(4)
        if use_str:
            st_kw["T_cases_fp16_bits"], st_kw["T_cases_fp16_scales"] = bits_h, sc_h
        else:
            st_kw["T_cases_fp16_bits"] = {
                c: cla.to_device(q, b) for c, b in bits_h.items()
            }
            st_kw["T_cases_fp16_scales"] = {
                c: cla.to_device(q, s) for c, s in sc_h.items()
            }
            dev_b += fp16_b
        if svd_h:
            dev_b += _pack_svd(frozenset(dmap), use_str, tbl_b)
        dense_h.clear()
        return st_kw, tbl_b, dense_b, dev_b, has_disp

    tbl_b = (
        len(dense_h) * case_b + svd_b if svd_h
        else int(t_cases_h.nbytes)  # type: ignore[union-attr]
    )
    use_str = tbl_b > int(cfg.list1_stream_threshold_bytes)
    if svd_h:
        st_kw["stream_plan"] = _mk_stream(4)
        dkeys = frozenset(dense_h)
        if use_str:
            st_kw["T_cases_T_host"] = dense_h
        else:
            st_kw["T_cases_T_dev"] = {
                c: cla.to_device(q, a) for c, a in dense_h.items()
            }
            dev_b += len(dense_h) * case_b
            dense_h.clear()
        dev_b += _pack_svd(dkeys, use_str, tbl_b)
        return st_kw, tbl_b, dense_b, dev_b, has_disp

    assert t_cases_h is not None
    if use_str:
        st_kw["T_cases_T_host"], st_kw["stream_plan"] = t_cases_h, _mk_stream(1)
        return st_kw, tbl_b, dense_b, dev_b, has_disp

    t_dev = cla.to_device(q, t_cases_h)
    st_kw["T_cases_T_dev"], dev_b = t_dev, dev_b + int(t_dev.nbytes)
    if tf_kind == "gpu" and n_src <= 144 and n_tgt <= 64:
        st_kw["gpu_plan"] = build_pde_list1_gpu_plan(
            q, csr_starts_h, pair_sbox_h, pair_cid, pair_sc
        )
    elif tf_kind == "gpu" or n_tgt >= 64:
        kw = (
            {"tile_b": _choose_gpu_stream_tile_b(q, n_tgt, self.dtype)}
            if tf_kind == "gpu" else {}
        )
        st_kw["cpu_plan"] = build_pde_list1_cpu_plan(
            q, csr_starts_h, pair_sbox_h, pair_cid, pair_sc, **kw
        )
    st_kw["pair_cid_dev"] = cla.to_device(q, pair_cid)
    st_kw["pair_scale_dev"] = cla.to_device(q, pair_sc)
    return st_kw, tbl_b, dense_b, dev_b, True


def _build_target_kernel_state_impl(
    self: Any, pk: _ParsedPDEKernel, raw_entry: _RawKernelEntry,
    ctx: dict[str, Any],
) -> tuple[_TargetKernelState, int, int, int]:
    """Build compressed List 1 and ``S_up`` state for a single target kernel."""
    cl, cla = _require_pyopencl()
    q, cfg = self.wrangler.queue, self.config
    dim, n_q, n_src, n_tgt = self.dim, self.n_q, self.n_src, self.n_tgt_H
    is_homo, om = self.is_homogeneous, self._oct_meta
    tables, orbit_meta, unpack_orb, _, plan, _ = raw_entry
    tbl0, inv_sc = tables[0], ctx["inv_scale_factor"]
    d_alpha, d_sgn = pk.total_deriv_alpha, pk.deriv_sign
    up_pow = pk.base_power - pk.total_deriv_order
    up_par = [p ^ pk.up_parity_flip for p in ctx["src_raw_par"]]

    s_up_u = tbox_up_sc = None
    s_up_lev: dict[int, _ParitySparseMatrixDev] = {}
    if is_homo:
        s_up_u = self._fold_and_pack_octant(
            ctx["S_up_u"][d_alpha][1], up_par, self.dtype, oct_meta=om
        )
        tbox_up_sc = cla.to_device(
            q, (inv_sc * d_sgn * (ctx["tbox_ext"] ** up_pow)).astype(self.dtype)
        )
    else:
        for lv in ctx["act_tgt_levs"]:
            b_l = float(ctx["root_extent"]) * (0.5**lv)
            s_up_lev[lv] = self._fold_and_pack_octant(
                (inv_sc * d_sgn * (b_l**up_pow))
                * ctx["S_up_lev"][(lv, d_alpha)][1],
                up_par, self.dtype, oct_meta=om,
            )

    csr_h = plan.csr_starts_dev.get(queue=q)
    sbox_h = plan.pair_sbox_dev.get(queue=q)[: plan.n_pairs]
    ukeys, pcid = _compact_unique_case_keys(
        plan, plan.pair_case_dev.get(queue=q), plan.pair_mat_id_dev.get(queue=q),
        csr_h, int(orbit_meta.n_orbits), is_homo, ctx["tbox_levs"],
        ctx["act_tgt_levs"],
    )
    n_comp = len(ukeys)
    self_cids = {
        c for c, cv in enumerate(tbl0.interaction_case_vecs)
        if all(int(v) == 0 for v in cv)
    }
    by_orb: dict[tuple[int, int], list[tuple[int, int, int]]] = {}
    for ik, (tlev, tlv, cid) in enumerate(ukeys):
        by_orb.setdefault((tlev, int(orbit_meta.case_to_orbit[cid])), []).append(
            (ik, tlv, cid)
        )

    tf_kind = resolve_transform_kind(q, cfg.transform)[0]
    disp_w = disp_sf = None
    if plan.disp_source_factor_dev is not None:
        vh_u = ctx["V_H_u"]
        assert vh_u is not None
        v0 = complex(vh_u[0, 0]) if self.dtype.kind == "c" else float(vh_u[0, 0])
        if not np.allclose(vh_u[:, 0], v0, rtol=1e-12, atol=1e-13):
            raise RuntimeError(
                "Expected mode 0 of Sumpy LinearPDEConforming basis to be constant"
            )
        int_v = (
            inv_sc * (float(tbl0.source_box_extent) ** dim) / v0
        ) * (ctx["w_c_unit"] @ ctx["V_src"])
        disp_w = cla.to_device(q, np.ascontiguousarray(int_v, dtype=self.dtype))
        disp_sf = cla.to_device(
            q, plan.disp_source_factor_dev.get(queue=q).astype(self.dtype)
        )

    psc = np.ascontiguousarray(
        plan.pair_scale_dev.get(queue=q)[: plan.n_pairs].astype(self.dtype)
    )
    use_fp16 = getattr(self, "_use_fp16_table_storage", self._use_fp16_storage)
    base_kw: dict[str, Any] = {
        "parsed": pk, "n_comp_cases": n_comp,
        "disp_w_src_dev": disp_w, "disp_source_factor_dev": disp_sf,
        "S_up_oct_unit": s_up_u, "tbox_up_scale_dev": tbox_up_sc,
        "S_up_oct_by_lev": s_up_lev, "l2p_by_lev": {},
    }
    mk_plan = lambda keep: _PDEList1Plan(  # noqa: E731
        plan.n_active_boxes, plan.n_tboxes, plan.n_pairs,
        plan.csr_starts_dev if keep else None, plan.pair_sbox_dev if keep else None,
    )
    use_svd, svd_tol = ctx["use_svd"], ctx["svd_tol"]

    if ctx["use_orb"]:
        orb_tbl = build_orbit_resident_projected_tables(
            dim=dim, q=self.q, keys_by_orbit=by_orb,
            unpack_orbit_matrix=unpack_orb, orbit_meta=orbit_meta,
            c_to_tbl=ctx["c_to_tbl"], v_src=ctx["V_src"],
            modes_src_act=ctx["modes_src_act"], p_tgt_unit=ctx["P_H_u"],
            p_tgt_by_lev=ctx["P_H_lev"], tgt_parities=ctx["tgt_par"],
            tgt_perm_mats_unit=ctx["perm_u"], tgt_perm_mats_by_lev=ctx["perm_lev"],
            is_homogeneous=is_homo, self_cids=self_cids, tables=tables,
            s_up_unit_by_alpha=ctx["S_up_u"], s_up_lev_by_alpha=ctx["S_up_lev"],
            d_alpha=d_alpha, d_sgn=d_sgn, up_pow=up_pow, inv_scale_factor=inv_sc,
            out_dtype=self.dtype, n_comp_cases=n_comp,
            svd_tol=svd_tol if use_svd else None,
            svd_rank_ratio=cfg.list1_svd_rank_ratio,
            use_fp16_storage=use_fp16, queue=q,
        )
        tb = (
            _choose_gpu_stream_tile_b(
                q, n_tgt, self.dtype, n_src=n_src,
                gemm_threshold_bytes=cfg.list1_stream_gemm_threshold_bytes,
            )
            if tf_kind == "gpu" else 4
        )
        oplan = build_pde_list1_orbit_plan(
            q, csr_h, sbox_h, pcid, psc, orb_tbl, tile_b=tb
        )
        return (
            _TargetKernelState(
                plan=mk_plan(disp_w is not None), T_cases_T_dev=None,
                T_cases_T_host=None, pair_cid_dev=None, pair_scale_dev=None,
                orbit_tables=orb_tbl, orbit_plan=oplan, **base_kw,
            ),
            orb_tbl.orbit_table_bytes, orb_tbl.dense_expanded_bytes,
            orb_tbl.orbit_device_bytes,
        )

    use_gpu_gemm = (
        tf_kind == "gpu"
        and bool(int(q.device.type) & int(cl.device_type.GPU))
        and int(getattr(q.device, "max_work_group_size", 0)) >= 512
        and n_q >= 216
    )
    dense_h: dict[int, np.ndarray] = {}
    svd_h: dict[int, tuple[np.ndarray, np.ndarray]] = {}
    t_h: np.ndarray | None = (
        None if use_svd else np.empty((n_comp, n_src, n_tgt), dtype=self.dtype)
    )
    _project_orbit_cases(
        q, self._mem_pool, keys_by_orbit=by_orb, unpack_orbit_matrix=unpack_orb,
        orbit_meta=orbit_meta, c_to_tbl=ctx["c_to_tbl"], V_src=ctx["V_src"],
        P_H_base_unit=ctx["P_H_u"], P_H_base_by_lev=ctx["P_H_lev"],
        is_homogeneous=is_homo, self_cids=self_cids, tables=tables,
        S_up_unit_by_alpha=ctx["S_up_u"], S_up_lev_by_alpha=ctx["S_up_lev"],
        d_alpha=d_alpha, d_sgn=d_sgn, up_pow=up_pow, inv_scale_factor=inv_sc,
        T_cases_T_host=t_h, use_gpu_gemm=use_gpu_gemm,
        sw_tbl=ctx["sw_tbl"] if use_svd else None,
        R_H_base_unit=ctx["r_u"] if use_svd else None,
        R_H_base_by_lev=ctx["r_lev"] if use_svd else None,
        svd_tol=svd_tol if use_svd else None,
        svd_rank_ratio=cfg.list1_svd_rank_ratio,
        svd_factors_out=svd_h if use_svd else None,
        dense_cases_out=dense_h if use_svd else None,
        n_tgt_H_override=n_tgt if use_svd else None,
        out_dtype_override=self.dtype if use_svd else None,
    )
    if use_svd and not svd_h:
        t_h = np.empty((n_comp, n_src, n_tgt), dtype=self.dtype)
        for ik, arr in dense_h.items():
            t_h[ik] = arr
        dense_h.clear()

    st_kw, tb_k, td_k, dev_b_k, keep = _pack_list1_storage(
        self, cla, tf_kind, n_comp, csr_h, sbox_h, pcid, psc, t_h,
        dense_h, svd_h, use_fp16, disp_w is not None,
    )
    return (
        _TargetKernelState(plan=mk_plan(keep), **st_kw, **base_kw),
        tb_k, td_k, dev_b_k,
    )


def _setup_common_impl(
    self: Any, *, device_tree: Any, root_extent: float, nsources: int, dim: int,
    dtype: np.dtype[Any], inv_scale_factor: float, raw_counts: np.ndarray,
    box_centers_host: np.ndarray, box_levels_host: np.ndarray,
    box_starts_tgt_host: np.ndarray, box_starts_src_host: np.ndarray,
    trav_tboxes_host: np.ndarray, trav_nstarts_host: np.ndarray,
    trav_nlists_host: np.ndarray, nlists_dev: pyopencl.array.Array,
    probe_conforming_basis: Callable[
        [Any, Any, np.ndarray, int, int, float | None, int | None], np.ndarray
    ],
    engine_name: str,
) -> dict[str, Any]:
    """Build shared geometry, Chebyshev/bubble bases, ``H_{deg_H}``, and List 1."""
    _, cla = _require_pyopencl()
    w, cfg, queue = self.wrangler, self.config, self.wrangler.queue
    q, n_q = int(w.quad_order), int(w.quad_order) ** dim
    act_mask = np.asarray(raw_counts) == n_q
    lev_src = (
        box_levels_host[: len(raw_counts)][act_mask]
        if np.any(act_mask) else box_levels_host
    )
    _resolve_precision_state_impl(
        self, dtype, q, queue, root_extent=float(root_extent),
        min_level=int(np.min(lev_src)) if lev_src.size else 0,
        max_level=int(np.max(lev_src)) if lev_src.size else 0,
    )

    kkw = w.kernel_extra_kwargs or {}
    target_kernels = list(w.tree_indep.target_kernels)
    parsed_tgts = [p for k in target_kernels if (p := _parse_pde_kernel(k, kkw))]
    assert len(parsed_tgts) == len(target_kernels)
    ref0 = parsed_tgts[0]
    base_knl, sigma, is_homo = ref0.base_kernel, ref0.sigma, (ref0.sigma == 0.0)

    per_knl_raw = self._build_per_kernel_raw_plans(
        target_kernels, device_tree=device_tree, root_extent=root_extent,
        n_q=n_q, raw_counts=raw_counts, box_centers_host=box_centers_host,
        box_levels_host=box_levels_host, box_starts_tgt_host=box_starts_tgt_host,
        trav_tboxes_host=trav_tboxes_host, trav_nstarts_host=trav_nstarts_host,
        trav_nlists_host=trav_nlists_host, nlists_dev=nlists_dev,
        engine_name=engine_name,
    )

    tbl0_ref, plan0 = per_knl_raw[0][0][0], per_knl_raw[0][4]
    xi_1d, w_1d, _, c_gl_1d = _build_1d_gl_to_cheb(q)
    pts_tbl = (
        np.asarray(tbl0_ref.q_points, dtype=np.float64).T
        / float(tbl0_ref.source_box_extent) - 0.5
    )
    strides = np.array([q ** (dim - 1 - a) for a in range(dim)], dtype=np.int64)
    tbl_to_c = sum(
        np.argmin(np.abs(pts_tbl[a, :, None] - xi_1d[None, :]), axis=1) * strides[a]
        for a in range(dim)
    )
    if len(np.unique(tbl_to_c)) != n_q:
        raise RuntimeError(
            "tbl0.q_points did not form a bijection with tensor-product GL grid"
        )
    c_to_tbl = np.empty(n_q, dtype=np.int64)
    c_to_tbl[tbl_to_c] = np.arange(n_q, dtype=np.int64)

    bg_src = (
        plan0.box_gather_idx_i32_dev
        if plan0.box_gather_idx_i32_dev is not None else plan0.box_gather_idx_dev
    )
    tg_src = (
        plan0.target_gather_idx_i32_dev
        if plan0.target_gather_idx_i32_dev is not None
        else plan0.target_gather_idx_dev
    )
    box_gidx_c = _compact_index_array(bg_src.get(queue=queue)[:, c_to_tbl])
    tgt_gidx_c = _compact_index_array(tg_src.get(queue=queue)[:, c_to_tbl])
    pts_c_unit = np.stack(
        [g.ravel() for g in np.meshgrid(*([xi_1d] * dim), indexing="ij")], axis=0
    )
    w_c_unit = w_1d
    for _ in range(dim - 1):
        w_c_unit = np.multiply.outer(w_c_unit, w_1d)
    w_c_unit = w_c_unit.ravel()

    n_boxes = int(box_levels_host.size)
    full_bids = np.flatnonzero(act_mask)
    box_to_act = _match_starts_to_compact(
        box_gidx_c, box_starts_src_host, full_bids, n_boxes
    )
    box_to_tgt = _match_starts_to_compact(
        tgt_gidx_c, box_starts_tgt_host, full_bids, n_boxes
    )
    tbox_levs = np.empty(plan0.n_tboxes, dtype=np.int32)
    tbox_act = np.empty(plan0.n_tboxes, dtype=np.int32)
    tgt_bids = np.flatnonzero(box_to_tgt >= 0)
    if tgt_bids.size:
        tp = box_to_tgt[tgt_bids]
        tbox_levs[tp] = box_levels_host[tgt_bids].astype(np.int32, copy=False)
        tbox_act[tp] = box_to_act[tgt_bids]
    tbox_ext = float(root_extent) * (0.5 ** tbox_levs.astype(np.float64))

    act_bids = np.flatnonzero(box_to_act >= 0)
    act_src_levs = (
        np.unique(box_levels_host[act_bids]).astype(int).tolist()
        if act_bids.size else []
    )
    act_tgt_levs = (
        np.unique(tbox_levs).astype(int).tolist() if tbox_levs.size else []
    )

    tgt_pos_lev, tgt_act_lev, tgt_gidx_lev = {}, {}, {}
    if not is_homo:
        for lv in act_tgt_levs:
            pl = np.flatnonzero(tbox_levs == lv).astype(np.int32)
            tgt_pos_lev[lv] = cla.to_device(queue, np.ascontiguousarray(pl))
            tgt_act_lev[lv] = cla.to_device(
                queue, np.ascontiguousarray(tbox_act[pl], np.int32)
            )
            tgt_gidx_lev[lv] = cla.to_device(
                queue, _compact_index_array(tgt_gidx_c[pl])
            )

    om = self._oct_meta = _build_octant_butterfly_meta(queue, dim, q, self.dtype)
    modes_src = select_chebyshev_mode_indices(dim, q, cfg.source_truncation)
    mode_flat = np.array(
        [sum(m[a] * int(strides[a]) for a in range(dim)) for m in modes_src],
        dtype=np.int32,
    )
    n_src_raw = len(modes_src)
    src_raw_par = [_mode_parity(m) for m in modes_src]
    all_alphas = list(dict.fromkeys([pk.total_deriv_alpha for pk in parsed_tgts]))
    pde_kw = {
        "deriv_alphas": all_alphas, "pde_kind": ref0.pde_kind,
        "tensor_comps": ref0.tensor_comps, "mu": ref0.mu, "nu": ref0.nu,
    }

    use_strip = bool(cfg.strip_muted) and (is_homo or len(act_src_levs) <= 1)
    if use_strip:
        s_sig = (
            0.0 if is_homo
            else ((float(root_extent) * (0.5 ** act_src_levs[0])) ** 2) * sigma
        )
        P_act, R_act, P_mut, U_mut = _strip_muted_bubbles_basis(
            dim, modes_src, pts_c_unit, sigma_hat=s_sig, **pde_kw
        )
    else:
        P_act = R_act = np.eye(n_src_raw, dtype=np.float64)
        P_mut = np.zeros((0, n_src_raw), dtype=np.float64)
        U_mut = {a: np.zeros((n_q, 0), dtype=np.float64) for a in all_alphas}
    n_src = R_act.shape[1]

    v_ax = [chebvander(2.0 * pts_c_unit[a], q - 1) for a in range(dim)]
    V_src = np.ascontiguousarray(
        np.column_stack([
            np.prod([v_ax[a][:, m[a]] for a in range(dim)], axis=0)
            for m in modes_src
        ]) @ R_act
    )
    is_pure = bool(
        np.all(np.sum(np.abs(R_act) > 1e-14, axis=0) == 1)
        and np.allclose(R_act[np.abs(R_act) > 1e-14], 1.0)
    )
    modes_src_act = (
        [modes_src[int(np.flatnonzero(np.abs(R_act[:, c]) > 1e-14)[0])]
         for c in range(n_src)]
        if is_pure else None
    )

    use_orb = False
    if is_pure and cfg.orbit_resident_tables is not False:
        if cfg.orbit_resident_tables is True:
            use_orb = True
        elif dim == 3 and int(cfg.list1_stream_threshold_bytes) >= 1024:
            use_orb = max(
                (int(np.unique(rp.pair_case_dev.get(queue=queue)[: rp.n_pairs]).size)
                 for _, _, _, _, rp, _ in per_knl_raw if rp.n_pairs > 0),
                default=0,
            ) > 27
    self.uses_folded_list1 = _get_wants_orbit_fold()(
        cfg, dim=dim, quad_order=q, dtype=self.dtype,
        precision_mode=self.precision_mode, pure_modes=is_pure,
    )
    use_orb = use_orb or self.uses_folded_list1

    is_rsig = abs(complex(sigma).imag) == 0.0
    can_rec = dim == 3 and ref0.pde_order == 2 and (
        ref0.pde_kind == "laplace"
        or (ref0.pde_kind == "yukawa" and is_rsig and float(np.real(sigma)) >= 0.0)
        or (
            ref0.pde_kind == "helmholtz"
            and is_rsig
            and float(np.real(sigma)) <= 0.0
        )
    )
    eff_pde = ref0.pde_kind if can_rec else None
    deg_H = (
        _default_harm_deg(dim, q, ref0.pde_order, pde_kind=eff_pde)
        if cfg.harm_deg is None else int(cfg.harm_deg)
    )
    req_hd = _required_harm_deg(dim, q, ref0.pde_order, pde_kind=eff_pde)
    if req_hd is not None and deg_H < req_hd:
        warnings.warn(
            f"PDE-conforming harm_deg={deg_H} is below the {dim}D accuracy "
            f"rule {req_hd} for quad_order={q}: the compressed List 1 then "
            "truncates smooth remainder content and its node error can exceed "
            "the plain tables' by orders of magnitude",
            UserWarning, skip_file_prefixes=(_PACKAGE_DIR,),
        )
    use_rec = can_rec and deg_H > _MAX_3D_SECOND_ORDER_HARM_DEG
    basis_dt = np.dtype(np.complex128 if np.dtype(dtype).kind == "c" else np.float64)
    if use_rec:
        loc_H, n_tgt_raw, h_ids = None, (deg_H + 1) ** 2, []
        h_par = _solid_harmonic_axis_parities_3d(deg_H)
    else:
        loc_H = _require_sumpy_local().LinearPDEConformingVolumeTaylorLocalExpansion(
            base_knl, deg_H, use_rscale=True
        )
        n_tgt_raw = len(loc_H)
        h_ids = list(loc_H.get_coefficient_identifiers())
        h_par = [_mode_parity(mi) for mi in h_ids]
    n_tgt_H = n_tgt_raw
    if n_tgt_H > n_q:
        raise ValueError(
            f"PDE-conforming basis H_{deg_H} has {n_tgt_H} modes, exceeding "
            f"{q}^{dim}={n_q} Gauss-Legendre nodes; reduce harm_deg."
        )

    def _probe_vh(lv: int | None) -> np.ndarray:
        """Probe raw conforming target basis at level *lv* (or unit box)."""
        b_l = None if lv is None else float(root_extent) * (0.5**lv)
        if use_rec:
            return _eval_3d_recurrence_target_basis(
                pts_c_unit, deg_H, ref0.pde_kind, sigma=sigma,
                box_extent=b_l, out_dtype=basis_dt,
            )
        return probe_conforming_basis(
            loc_H, base_knl, pts_c_unit, deg_H, n_tgt_raw, b_l, lv
        )

    use_wd = dim == 2 or ref0.pde_order == 2
    V_H_u = P_H_u = V_oct_u = m_h2q_u = perm_u = None
    V_H_lev, P_H_lev, V_oct_lev, S_up_u, S_up_lev = {}, {}, {}, {}, {}
    tgt_par, perm_lev, m_h2q_lev = list(h_par), {}, {}

    def _store_basis(
        lv: int | None, vm: np.ndarray, pm: np.ndarray, par: list[int],
        qs: np.ndarray, ps: np.ndarray, m_h2q: Any = None, perms: Any = None,
    ) -> None:
        """Fold, pack, and record target basis and local ``S_up`` for *lv*."""
        nonlocal V_H_u, P_H_u, V_oct_u, S_up_u, perm_u, m_h2q_u
        vo = self._fold_and_pack_octant(vm, par, self.dtype, oct_meta=om)
        sh = 0.0 if lv is None else ((float(root_extent) * (0.5**lv)) ** 2) * sigma
        up_m = _build_particular_solver_derivatives(
            dim, modes_src, pts_c_unit, sigma_hat=sh, **pde_kw
        )
        sp = {
            da: (
                np.ascontiguousarray(so @ R_act),
                _whole_density_particular_operator(
                    so, R_act, P_act, U_mut[da], P_mut, qs, ps
                )
                if use_wd else np.ascontiguousarray(
                    (so @ R_act) @ P_act + U_mut[da] @ P_mut
                ),
            )
            for da, so in up_m.items()
        }
        if lv is None:
            V_H_u, P_H_u, V_oct_u, m_h2q_u, perm_u, S_up_u = (
                vm, pm, vo, m_h2q, perms, sp
            )
        else:
            V_H_lev[lv], P_H_lev[lv], V_oct_lev[lv] = vm, pm, vo
            if m_h2q is not None:
                m_h2q_lev[lv] = m_h2q
            if perms is not None:
                perm_lev[lv] = perms
            for da, pair in sp.items():
                S_up_lev[(lv, da)] = pair

    lv_keys: list[int | None] = [None] if is_homo else list(act_tgt_levs)
    if use_orb:
        bd_map = {
            lv: build_bd_equivariant_target_basis(
                _probe_vh(lv), w_c_unit, q, dim, h_par
            )
            for lv in lv_keys
        }
        if len({(b.n_orth, b.q_par) for b in bd_map.values()}) <= 1 and bd_map:
            rep = next(iter(bd_map.values()))
            n_tgt_H, tgt_par = rep.n_orth, list(rep.q_par)
            for lv, bd in bd_map.items():
                self._check_node_projection(
                    bd.Q_H, bd.P_Q, deg_H, n_basis_cols=n_tgt_raw
                )
                _store_basis(
                    lv, bd.Q_H, bd.P_Q, tgt_par, bd.Q_H, bd.P_Q,
                    bd.M_H_to_Q, bd.A_Q_by_perm,
                )
        else:
            use_orb = self.uses_folded_list1 = False
            if cfg.list1_fold is True:
                raise List1FoldUnsupportedError(
                    "the folded List 1 needs one target basis size on all "
                    "levels, and the levels of this tree differ"
                )

    if not use_orb:
        lev_e: dict[int | None, tuple[Any, ...]] = {}
        for lv in lv_keys:
            vm = _probe_vh(lv)
            pm, qo, po, qp = _build_equilibrated_projector_with_orthonormal(
                vm, w_c_unit, deg_H, q, dim, col_parities=h_par
            )
            self._check_node_projection(qo, po, deg_H, n_basis_cols=vm.shape[1])
            lev_e[lv] = (vm, pm, qo, po, qp)
        need_o = any(
            float(np.max(np.abs(vm))) * float(np.max(np.abs(pm))) > 1e3
            or qo.shape[1] < n_tgt_H
            for vm, pm, qo, _, _ in lev_e.values()
        )
        sigs = {(int(qo.shape[1]), tuple(qp)) for _, _, qo, _, qp in lev_e.values()}
        use_o = need_o and len(sigs) <= 1 and bool(lev_e)
        if use_o:
            n_tgt_H, rp = next(iter(sigs))
            tgt_par = list(rp)
        for lv, (vm, pm, qo, po, _) in lev_e.items():
            if use_o:
                _store_basis(
                    lv, qo, po, tgt_par, qo, po, np.ascontiguousarray(po @ vm)
                )
            else:
                _store_basis(lv, vm, pm, h_par, qo, po)

    vmats = (V_H_u,) if (is_homo and V_H_u is not None) else tuple(V_H_lev.values())
    vh_inf = max(
        (float(np.max(np.linalg.norm(vm, axis=1))) for vm in vmats if vm.size),
        default=1.0,
    )
    if (
        self._use_fp16_table_storage
        or self._use_fp16_storage
        or self._use_fp16_complex_leaf
    ) and not fp16_compressed_table_safe(
        _default_req_tol(cfg, q), quad_order=q, dim=dim, pde_conforming=True,
        vh_2_to_inf=vh_inf,
    ):
        self._use_fp16_table_storage = self._use_fp16_storage = False
        self._use_fp16_complex_leaf = False
        rc = self.precision_report
        self.precision_report = replace(
            rc, storage_dtype=self.dtype,
            stage_dtypes={**rc.stage_dtypes, "storage": self.dtype.name},
            fallback_reason=(
                rc.fallback_reason or "high_order_fp16_table_promoted_fp32"
            ),
        )

    sw_tbl = np.ascontiguousarray(np.sqrt(w_c_unit[tbl_to_c]), dtype=np.float64)
    tf_kind = resolve_transform_kind(queue, cfg.transform)[0]
    eff_svd = resolve_orbit_svd_tol(
        cfg.orbit_svd_tol, precision_mode=self.precision_mode,
        precision_tol=cfg.precision_tol, list1_svd_tol=cfg.list1_svd_tol,
        dim=dim, quad_order=q, device_kind=tf_kind, orbit_resident=use_orb,
    )
    if (
        eff_svd is not None
        and cfg.orbit_svd_tol == "auto"
        and use_orb
        and vh_inf > 1.0
    ):
        eff_svd = max(eff_svd / vh_inf, 1e-15)
    self.resolved_orbit_svd_tol = eff_svd
    use_svd = eff_svd is not None
    r_u = (
        np.ascontiguousarray(np.linalg.qr(V_H_u, mode="r"))
        if (use_svd and not use_orb and is_homo and V_H_u is not None) else None
    )
    r_lev = (
        {lv: np.ascontiguousarray(np.linalg.qr(v, mode="r"))
         for lv, v in V_H_lev.items()}
        if (use_svd and not use_orb and not is_homo) else {}
    )

    self.dim, self.q, self.n_q = dim, q, n_q
    self.n_src, self.n_src_raw = n_src, n_src_raw
    self.n_tgt_H, self.harm_deg = n_tgt_H, deg_H
    self.is_homogeneous, self.pde_kind = is_homo, ref0.pde_kind
    tgt_ctx = {
        "root_extent": root_extent, "inv_scale_factor": inv_scale_factor,
        "src_raw_par": src_raw_par, "tbox_levs": tbox_levs, "tbox_ext": tbox_ext,
        "act_tgt_levs": act_tgt_levs, "c_to_tbl": c_to_tbl, "w_c_unit": w_c_unit,
        "sw_tbl": sw_tbl, "V_src": V_src, "V_H_u": V_H_u, "P_H_u": P_H_u,
        "P_H_lev": P_H_lev, "r_u": r_u, "r_lev": r_lev, "S_up_u": S_up_u,
        "S_up_lev": S_up_lev, "use_svd": use_svd, "svd_tol": eff_svd,
        "use_orb": use_orb, "modes_src_act": modes_src_act, "tgt_par": tgt_par,
        "perm_u": perm_u, "perm_lev": perm_lev,
    }
    target_states: list[_TargetKernelState] = []
    tot_tb = tot_td = tot_tdev = 0
    for pk, raw_e in zip(parsed_tgts, per_knl_raw, strict=True):
        st, tb_k, td_k, tdev_k = self._build_target_kernel_state(pk, raw_e, tgt_ctx)
        target_states.append(st)
        tot_tb, tot_td, tot_tdev = tot_tb + tb_k, tot_td + td_k, tot_tdev + tdev_k

    cp0 = target_states[0].plan
    self.n_target_kernels, self.n_comp_cases = (
        len(target_states), target_states[0].n_comp_cases
    )
    self.plan = cp0
    self.table_bytes, self.table_dense_bytes, self.table_device_bytes = (
        tot_tb, tot_td, tot_tdev
    )
    fp64_it = 16 if self.wrangler_dtype.kind == "c" else 8
    self.fp64_table_dense_bytes = int(
        tot_td * (fp64_it // max(1, self.dtype.itemsize))
    )
    self.uses_orbit_resident_list1 = any(
        st.orbit_tables is not None for st in target_states
    )
    self.uses_streamed_list1 = any(
        st.T_cases_T_host is not None
        or (st.svd_factors is not None and st.svd_factors.factors_host is not None)
        or (
            st.T_cases_fp16_bits is not None
            and any(isinstance(v, np.ndarray) for v in st.T_cases_fp16_bits.values())
        )
        for st in target_states
    )
    self.uses_svd_list1 = any(
        (st.svd_factors is not None and bool(st.svd_factors.ranks))
        or (st.orbit_tables is not None and st.orbit_tables.uses_svd)
        for st in target_states
    )
    st0 = target_states[0]
    if st0.orbit_tables is not None and st0.orbit_tables.uses_svd:
        orb0 = st0.orbit_tables
        self.orbit_svd_ranks = dict(orb0.svd_orbit_ranks)
        self.svd_case_ranks = {
            cid: int(orb0.svd_orbit_ranks[int(orb0.case_orbit_id[cid])])
            for cid in range(st0.n_comp_cases)
            if int(orb0.case_orbit_id[cid]) in orb0.svd_orbit_ranks
        }
    elif st0.svd_factors is not None:
        self.orbit_svd_ranks, self.svd_case_ranks = {}, dict(st0.svd_factors.ranks)
    else:
        self.orbit_svd_ranks, self.svd_case_ranks = {}, {}

    self._target_states, self._parsed_tgts = target_states, parsed_tgts
    self._active_src_levels, self._active_tgt_levels = act_src_levs, act_tgt_levs
    self._box_to_active, self._box_to_tgt_pos = box_to_act, box_to_tgt
    self._tbox_active_dev = cla.to_device(queue, tbox_act)
    max_r = max(cp0.n_tboxes, cp0.n_active_boxes, 1)
    self._box_range_dev = cla.to_device(queue, np.arange(max_r, dtype=np.int32))
    self._box_range_slices = {
        cp0.n_tboxes: self._box_range_dev[: cp0.n_tboxes],
        cp0.n_active_boxes: self._box_range_dev[: cp0.n_active_boxes],
    }
    self._tgt_pos_by_lev_dev = tgt_pos_lev
    self._tgt_act_by_lev_dev = tgt_act_lev
    self._tgt_gidx_by_lev_dev = tgt_gidx_lev
    self._tgt_gidx_c_host = _compact_index_array(tgt_gidx_c)
    self._box_gidx_c_dev = cla.to_device(queue, box_gidx_c)
    self._tgt_gidx_c_dev = (
        self._box_gidx_c_dev
        if np.array_equal(tgt_gidx_c, box_gidx_c)
        else cla.to_device(queue, tgt_gidx_c)
    )
    c1d_h = np.ascontiguousarray(c_gl_1d, dtype=self.dtype)
    c1d_wh = np.ascontiguousarray(c_gl_1d / w_1d[None, :], dtype=self.dtype)
    self._c1d_dev = (
        attach_transposed_2d_cache(
            queue, cla.to_device(queue, c1d_h), host_mat=c1d_h
        ),
    ) * dim
    self._c1d_weighted_dev = (
        attach_transposed_2d_cache(
            queue, cla.to_device(queue, c1d_wh), host_mat=c1d_wh
        ),
    ) * dim
    self._mode_flat_idx_dev = cla.to_device(queue, mode_flat)
    self._p_act_parity = (
        _pack_parity_matrix(queue, np.ascontiguousarray(P_act, dtype=self.dtype))
        if use_strip and n_src < n_src_raw else None
    )
    self._V_H_oct_unit_dev, self._V_H_oct_by_lev_dev = V_oct_u, V_oct_lev

    act_inv = np.zeros(cp0.n_active_boxes, dtype=np.float64)
    if act_bids.size:
        b_l_arr = float(root_extent) * (
            0.5 ** box_levels_host[act_bids].astype(np.float64)
        )
        act_inv[box_to_act[act_bids]] = 1.0 / (b_l_arr**dim)
    self._act_inv_vol_f64_dev = cla.to_device(
        queue, np.ascontiguousarray(act_inv, dtype=np.float64)
    )
    self._act_inv_vol_dev = (
        self._act_inv_vol_f64_dev if self.dtype == np.float64
        else cla.to_device(queue, np.ascontiguousarray(act_inv, dtype=self.dtype))
    )
    self._inv_w_unit_f64_dev = cla.to_device(
        queue, np.ascontiguousarray(1.0 / w_c_unit, dtype=np.float64)
    )
    self._nsources = int(nsources)
    self._act_inv_vol_host, self._w_c_unit_host = act_inv, w_c_unit
    self._box_gidx_c_host, self._inv_w_tree_host_cache = box_gidx_c, None

    return {
        "pts_c_unit": pts_c_unit, "w_c_unit": w_c_unit, "V_src": V_src,
        "h_ids": h_ids, "target_basis_is_sumpy_taylor": not use_rec,
        "tgt_par": tgt_par, "m_h_to_q_unit": m_h2q_u, "m_h_to_q_by_lev": m_h2q_lev,
        "V_H_base_unit": V_H_u, "P_H_base_unit": P_H_u,
        "V_H_base_by_lev": V_H_lev, "P_H_base_by_lev": P_H_lev,
    }
