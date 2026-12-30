# SPDX-License-Identifier: MIT
"""Per-kernel List 1 plan, octant folding, E2P probing, and target-state builders."""

from __future__ import annotations

import math
from collections.abc import Callable, Sequence
from typing import TYPE_CHECKING, Any

import numpy as np

from pytools.obj_array import new_1d as obj_array_1d

from volumential._runtime.device import resolve_transform_kind
from volumential._runtime.precision import per_box_rescale
from volumential.fmm.pde_conforming._projected_cache import (
    build_orbit_resident_projected_tables,
)
from volumential.fmm.pde_conforming.basis import (
    _eval_conforming_taylor_basis_numpy,
    _fold_modal_to_octant_matrix,
    _OctantButterflyMeta,
    _pack_parity_matrix,
    _ParitySparseMatrixDev,
)
from volumential.fmm.pde_conforming.config import _ParsedPDEKernel
from volumential.fmm.pde_conforming.engine._helpers import (
    _nearfield_payload_for_kernel,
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
    import pyopencl.array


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


def _build_per_kernel_raw_plans_impl(
    self: Any,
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
) -> list[
    tuple[
        list[Any],
        Any,
        Callable[[int, int], np.ndarray],
        Any,
        List1CanonicalCSRPlan,
        bool,
    ]
]:
    """Validate tables and construct canonical List 1 CSR plans per target kernel."""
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
    particle_local_ids_host = _compute_box_local_ids(queue, device_tree, n_q).get(
        queue
    )
    case_encoding_bias = float(
        (w.list1_extra_kwargs or {}).get(
            "case_encoding_bias", CASE_ENCODING_BIAS_DEFAULT
        )
    )
    per_knl_raw = []
    for out_knl in target_kernels:
        tables = w.near_field_table[repr(out_knl)]
        table_ext = float(tables[0].source_box_extent)
        table_start_lev = round(math.log2(float(root_extent) / table_ext))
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
            scaling_power=int(scaling_power),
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
                payload["unpack_orbit_matrix"],
                policy,
                plan,
                policy.mode == "per_level_tables",
            )
        )
    return per_knl_raw


def _fold_and_pack_octant_impl(
    self: Any,
    mat: np.ndarray,
    col_parities: list[int],
    dtype: np.dtype[Any],
    *,
    oct_meta: _OctantButterflyMeta | None = None,
    verify_tol: float = 1e-11,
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
    self: Any,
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
    e2p_cls = _require_sumpy_e2p()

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

    l2p_knl = e2p_cls(loc_with_base, [out_knl])
    tgt_tile = np.tile(pts_scaled, (1, n_cols))
    pot_dev = _unwrap_single(
        l2p_knl(
            actx,
            centers=actx.from_numpy(np.zeros((dim, n_cols), dtype=np.float64)),
            targets=obj_array_1d(
                [
                    actx.from_numpy(np.ascontiguousarray(tgt_tile[a]))
                    for a in range(dim)
                ]
            ),
            target_boxes=actx.from_numpy(np.arange(n_cols, dtype=np.int32)),
            box_target_starts=actx.from_numpy(
                _compact_index_array(
                    np.arange(n_cols + 1, dtype=np.int64) * int(n_q)
                )
            ),
            box_target_counts_nonchild=actx.from_numpy(
                np.full(n_cols, n_q, dtype=np.int32)
            ),
            src_expansions=actx.from_numpy(eye_mat),
            rscale=float(rscale),
            src_base_ibox=0,
            **kkw,
        )
    )
    return np.ascontiguousarray(actx.to_numpy(pot_dev).reshape(n_cols, n_q).T)


def _build_target_kernel_state_impl(
    self: Any,
    pk: _ParsedPDEKernel,
    raw_entry: tuple[
        list[Any],
        Any,
        Callable[[int, int], np.ndarray],
        Any,
        List1CanonicalCSRPlan,
        bool,
    ],
    *,
    dim: int,
    q: int,
    n_q: int,
    n_src: int,
    n_tgt_H: int,  # noqa: N803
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
    V_src: np.ndarray,  # noqa: N803
    V_H_base_unit: np.ndarray | None,  # noqa: N803
    P_H_base_unit: np.ndarray | None,  # noqa: N803
    P_H_base_by_lev: dict[int, np.ndarray],  # noqa: N803
    R_H_base_unit: np.ndarray | None,  # noqa: N803
    R_H_base_by_lev: dict[int, np.ndarray],  # noqa: N803
    S_up_unit_by_alpha: dict[  # noqa: N803
        tuple[int, ...], tuple[np.ndarray, np.ndarray]
    ],
    S_up_lev_by_alpha: dict[  # noqa: N803
        tuple[int, tuple[int, ...]], tuple[np.ndarray, np.ndarray]
    ],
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

    s_up_oct_unit: _ParitySparseMatrixDev | None = None
    tbox_up_scale_dev: pyopencl.array.Array | None = None
    s_up_oct_by_lev: dict[int, _ParitySparseMatrixDev] = {}
    if is_homogeneous:
        _, s_raw_u = S_up_unit_by_alpha[d_alpha]
        s_up_oct_unit = self._fold_and_pack_octant(
            s_raw_u, up_col_par, self.dtype, oct_meta=oct_meta
        )
        tbox_up_scale_dev = cla.to_device(
            queue, (inv_scale_factor * d_sgn * (tbox_ext**up_pow)).astype(self.dtype)
        )
    else:
        for lv in active_tgt_levels:
            b_l = float(root_extent) * (0.5**lv)
            _, s_raw_lv = S_up_lev_by_alpha[(lv, d_alpha)]
            s_up_oct_by_lev[lv] = self._fold_and_pack_octant(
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
        pair_tlev = (pair_mat_host[: plan.n_pairs] // n_orbits).astype(
            np.int64, copy=False
        )
        pair_case_sub = pair_case_host[: plan.n_pairs].astype(np.int64, copy=False)
        pair_tgt_lv = (
            np.zeros(plan.n_pairs, dtype=np.int64)
            if is_homogeneous
            else np.repeat(tbox_levels, np.diff(csr_starts_host)).astype(
                np.int64, copy=False
            )
        )
        c_span = max(int(pair_case_sub.max()) + 1, 1)
        lv_span = max(int(pair_tgt_lv.max()) + 1, 1)
        packed = (pair_tlev * lv_span + pair_tgt_lv) * c_span + pair_case_sub
        max_key = int(packed.max())
        if max_key < 1_000_000:
            uniq_packed = np.flatnonzero(
                np.bincount(packed, minlength=max_key + 1) > 0
            )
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
            for tl, tlv, c in zip(
                (u_rem // lv_span).tolist(),
                (u_rem % lv_span).tolist(),
                u_c.tolist(),
                strict=True,
            )
        ]
    else:
        unique_keys = [(0, active_tgt_levels[0] if active_tgt_levels else 0, 0)]
        pair_comp_cid = np.zeros(0, dtype=np.int32)

    n_comp_cases = len(unique_keys)
    self_cids = {
        cid
        for cid, cv in enumerate(tbl0.interaction_case_vecs)
        if all(int(v) == 0 for v in cv)
    }
    keys_by_orbit: dict[tuple[int, int], list[tuple[int, int, int]]] = {}
    for idx_k, (tlev, tgt_lv, cid) in enumerate(unique_keys):
        keys_by_orbit.setdefault(
            (tlev, int(orbit_meta.case_to_orbit[cid])), []
        ).append((idx_k, tgt_lv, cid))

    tf_kind = resolve_transform_kind(queue, cfg.transform)[0]

    disp_w_src_dev: pyopencl.array.Array | None = None
    disp_source_factor_dev: pyopencl.array.Array | None = None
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
        int_v_src = (inv_scale_factor * (tbl_ext0**dim) / v0) * (w_c_unit @ V_src)
        disp_w_src_dev = cla.to_device(
            queue, np.ascontiguousarray(int_v_src, dtype=self.dtype)
        )
        disp_source_factor_dev = cla.to_device(
            queue, plan.disp_source_factor_dev.get(queue=queue).astype(self.dtype)
        )

    pair_scale_cast = np.ascontiguousarray(
        pair_scale_host[: plan.n_pairs].astype(self.dtype)
    )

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
                S_up_oct_unit=s_up_oct_unit,
                tbox_up_scale_dev=tbox_up_scale_dev,
                S_up_oct_by_lev=s_up_oct_by_lev,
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
    t_cases_t_host: np.ndarray | None = (
        None
        if use_svd_attempt
        else np.empty((n_comp_cases, n_src, n_tgt_H), dtype=self.dtype)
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
        T_cases_T_host=t_cases_t_host,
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
        t_cases_t_host = np.empty((n_comp_cases, n_src, n_tgt_H), dtype=self.dtype)
        for idx_k, arr in dense_cases_host.items():
            t_cases_t_host[idx_k] = arr
        dense_cases_host.clear()

    case_dense_bytes = n_src * n_tgt_H * int(self.dtype.itemsize)
    table_dense_bytes_k = n_comp_cases * case_dense_bytes
    svd_bytes_k = sum(int(u.nbytes + v.nbytes) for u, v in svd_factors_host.values())

    gpu_plan: PDEList1GPUPlan | None = None
    cpu_plan: PDEList1CPUPlan | None = None
    stream_plan: PDEList1StreamPlan | None = None
    svd_factors: PDEList1SVDFactors | None = None
    t_cases_t_dev: pyopencl.array.Array | dict[int, pyopencl.array.Array] | None = (
        None
    )
    t_cases_t_keep: np.ndarray | dict[int, np.ndarray] | None = None
    t_cases_fp16_bits: dict[int, pyopencl.array.Array | np.ndarray] | None = None
    t_cases_fp16_scales: dict[int, pyopencl.array.Array | np.ndarray] | None = None
    pair_cid_dev: pyopencl.array.Array | None = None
    pair_scale_dev: pyopencl.array.Array | None = None
    table_dev_bytes_k = 0

    def _make_stream_plan(cpu_tile: int) -> PDEList1StreamPlan:
        tile_b = (
            _choose_gpu_stream_tile_b(
                queue,
                n_tgt_H,
                self.dtype,
                n_src=n_src,
                gemm_threshold_bytes=cfg.list1_stream_gemm_threshold_bytes,
            )
            if tf_kind == "gpu"
            else cpu_tile
        )
        return build_pde_list1_stream_plan(
            queue,
            csr_starts_host,
            plan.pair_sbox_dev.get(queue=queue)[: plan.n_pairs],
            pair_comp_cid,
            pair_scale_cast,
            tile_b=tile_b,
        )

    def _pack_svd_factors(
        dense_keys: frozenset[int], use_stream: bool, eff_bytes: int
    ) -> tuple[PDEList1SVDFactors, int]:
        ranks_k = {cid: int(uv[0].shape[1]) for cid, uv in svd_factors_host.items()}
        if use_stream:
            return (
                PDEList1SVDFactors(
                    ranks=ranks_k,
                    factors_host=svd_factors_host,
                    factors_dev=None,
                    dense_case_ids=dense_keys,
                    n_src=n_src,
                    n_tgt=n_tgt_H,
                    total_dense_bytes=table_dense_bytes_k,
                    total_effective_bytes=eff_bytes,
                ),
                0,
            )
        f_dev = {
            cid: (cla.to_device(queue, u_c), cla.to_device(queue, v_c))
            for cid, (u_c, v_c) in svd_factors_host.items()
        }
        svd_factors_host.clear()
        return (
            PDEList1SVDFactors(
                ranks=ranks_k,
                factors_host=None,
                factors_dev=f_dev,
                dense_case_ids=dense_keys,
                n_src=n_src,
                n_tgt=n_tgt_H,
                total_dense_bytes=table_dense_bytes_k,
                total_effective_bytes=eff_bytes,
            ),
            svd_bytes_k,
        )

    if getattr(self, "_use_fp16_table_storage", self._use_fp16_storage):
        dense_map = (
            dense_cases_host
            if svd_factors_host
            else {cid: t_cases_t_host[cid] for cid in range(n_comp_cases)}  # type: ignore[index]
        )
        bits_h: dict[int, np.ndarray] = {}
        scales_h: dict[int, np.ndarray] = {}
        fp16_bytes = 0
        for cid, arr in dense_map.items():
            f16_t, sc_col = per_box_rescale(
                np.ascontiguousarray(arr.T, dtype=np.float32)
            )
            b_u16 = np.ascontiguousarray(f16_t.T.view(np.uint16))
            bits_h[cid], scales_h[cid] = b_u16, sc_col
            fp16_bytes += int(b_u16.nbytes + sc_col.nbytes)
        table_bytes_k = fp16_bytes + svd_bytes_k
        use_stream = table_bytes_k > int(cfg.list1_stream_threshold_bytes)
        stream_plan = _make_stream_plan(4)
        if use_stream:
            t_cases_fp16_bits = dict(bits_h)
            t_cases_fp16_scales = dict(scales_h)
        else:
            t_cases_fp16_bits = {
                c: cla.to_device(queue, b) for c, b in bits_h.items()
            }
            t_cases_fp16_scales = {
                c: cla.to_device(queue, s) for c, s in scales_h.items()
            }
            table_dev_bytes_k += fp16_bytes
        if svd_factors_host:
            svd_factors, svd_dev_b = _pack_svd_factors(
                frozenset(dense_map.keys()), use_stream, table_bytes_k
            )
            table_dev_bytes_k += svd_dev_b
        dense_cases_host.clear()
        t_cases_t_host = None
        keep_csr = disp_w_src_dev is not None
    else:
        table_bytes_k = (
            len(dense_cases_host) * case_dense_bytes + svd_bytes_k
            if svd_factors_host
            else int(t_cases_t_host.nbytes)  # type: ignore[union-attr]
        )
        use_stream = table_bytes_k > int(cfg.list1_stream_threshold_bytes)
        if svd_factors_host:
            stream_plan = _make_stream_plan(4)
            dense_cids_k = frozenset(dense_cases_host.keys())
            if use_stream:
                t_cases_t_keep = dense_cases_host
            else:
                t_cases_t_dev = {
                    c: cla.to_device(queue, a) for c, a in dense_cases_host.items()
                }
                table_dev_bytes_k += len(dense_cases_host) * case_dense_bytes
                dense_cases_host.clear()
            svd_factors, svd_dev_b = _pack_svd_factors(
                dense_cids_k, use_stream, table_bytes_k
            )
            table_dev_bytes_k += svd_dev_b
            keep_csr = disp_w_src_dev is not None
        elif use_stream:
            assert t_cases_t_host is not None
            t_cases_t_keep = t_cases_t_host
            stream_plan = _make_stream_plan(1)
            keep_csr = disp_w_src_dev is not None
        else:
            assert t_cases_t_host is not None
            t_dev = cla.to_device(queue, t_cases_t_host)
            t_cases_t_dev = t_dev
            table_dev_bytes_k += int(t_dev.nbytes)
            del t_cases_t_host
            if tf_kind == "gpu":
                pair_sbox_h = plan.pair_sbox_dev.get(queue=queue)[: plan.n_pairs]
                if n_src <= 144 and n_tgt_H <= 64:
                    gpu_plan = build_pde_list1_gpu_plan(
                        queue,
                        csr_starts_host,
                        pair_sbox_h,
                        pair_comp_cid,
                        pair_scale_cast,
                    )
                else:
                    cpu_plan = build_pde_list1_cpu_plan(
                        queue,
                        csr_starts_host,
                        pair_sbox_h,
                        pair_comp_cid,
                        pair_scale_cast,
                        tile_b=_choose_gpu_stream_tile_b(queue, n_tgt_H, self.dtype),
                    )
            elif n_tgt_H >= 64:
                cpu_plan = build_pde_list1_cpu_plan(
                    queue,
                    csr_starts_host,
                    plan.pair_sbox_dev.get(queue=queue)[: plan.n_pairs],
                    pair_comp_cid,
                    pair_scale_cast,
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
            T_cases_T_dev=t_cases_t_dev,
            T_cases_T_host=t_cases_t_keep,
            pair_cid_dev=pair_cid_dev,
            pair_scale_dev=pair_scale_dev,
            disp_w_src_dev=disp_w_src_dev,
            disp_source_factor_dev=disp_source_factor_dev,
            S_up_oct_unit=s_up_oct_unit,
            tbox_up_scale_dev=tbox_up_scale_dev,
            S_up_oct_by_lev=s_up_oct_by_lev,
            l2p_by_lev={},
            gpu_plan=gpu_plan,
            cpu_plan=cpu_plan,
            stream_plan=stream_plan,
            svd_factors=svd_factors,
            T_cases_fp16_bits=t_cases_fp16_bits,
            T_cases_fp16_scales=t_cases_fp16_scales,
        ),
        table_bytes_k,
        table_dense_bytes_k,
        table_dev_bytes_k,
    )
