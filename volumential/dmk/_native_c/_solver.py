# SPDX-License-Identifier: MIT
"""Full 7-stage Native-C DMKBoxTreeSolver evaluation driver."""

from __future__ import annotations

import math
from typing import TYPE_CHECKING, Any

import numpy as np

from volumential._runtime.native_c_backend import (
    gather_channels_1d_native_c,
    gather_leaf_particles_native_c,
    per_box_rescale_native_c,
    scatter_add_leaf_particles_native_c,
    tensor_contract_nd_native_c,
    zero_array_native_c,
)
from volumential._runtime.precision import (
    PrecisionReport,
    PrecisionTrace,
    resolve_precision,
)
from volumential.dmk._native_c._host_helpers import (
    _coerce_to_tree_host,
    _dump_proxy_host,
    _eval_proxy2pw_host,
    _eval_pw2proxy_host,
    _gather_proxy_host,
    _is_cl_array,
    _load_leaf_chunk_host,
    _octant_coarsen_3d_host,
    _octant_refine_3d_host,
    _require_pyopencl_array,
    _scatter_proxy_host,
)
from volumential.dmk._native_c._kernels import (
    _gather_octant_leaves_knl,
    _gather_octants_knl,
    _scatter_octant_leaves_knl,
    _scatter_octants_knl,
)
from volumential.dmk._native_c._ops import (
    pw_colleague_translate_native_c,
    pw_directional_colleague_translate_native_c,
)
from volumential.dmk._native_c._state import (
    _get_dmk_native_c_state,
    _PWSlabHost,
    eval_box_dmk_local_native_c,
)


if TYPE_CHECKING:
    import pyopencl.array


def eval_dmk_solver_native_c(
    solver: Any,
    charges: pyopencl.array.Array | np.ndarray,
    *,
    q_weights: pyopencl.array.Array | np.ndarray | None = None,
    in_tree_order: bool = False,
    include_local: bool = True,
    return_device: bool = False,
    return_work_dtype: bool | None = None,
    trace_precision: bool | None = None,
    _stage_snapshots: dict[str, np.ndarray] | None = None,
) -> pyopencl.array.Array | np.ndarray:
    """Execute all 7 stages of :class:`DMKBoxTreeSolver` in Loopty Native-C."""
    st = _get_dmk_native_c_state(solver)
    eff_return_work = (
        solver.return_work_dtype
        if return_work_dtype is None
        else bool(return_work_dtype)
    )
    active_trace = (
        solver.trace_precision if trace_precision is None else bool(trace_precision)
    ) and _stage_snapshots is None
    snaps: dict[str, np.ndarray] | None = (
        _stage_snapshots
        if _stage_snapshots is not None
        else ({} if active_trace else None)
    )

    is_1d_input = False
    q_in: Any = charges if _is_cl_array(charges) else np.asarray(charges)
    in_dtype_orig = np.dtype(q_in.dtype)
    if q_in.ndim == 1:
        if solver.n_in != 1:
            raise ValueError(f"1D charges require n_in=1, got n_in={solver.n_in}")
        is_1d_input = True
        q_in = q_in.reshape(1, solver.n_pts)

    # Dynamic-range / overflow safety guard for host inputs in narrow modes
    if (
        not _is_cl_array(q_in)
        and solver.precision_mode in ("fp16", "fp32", "mixed")
        and _stage_snapshots is None
    ):
        dr = solver.precision_policy.check_dynamic_range(q_in, per_box=True)
        solver._last_safety_margin = dr.safety_margin
        if solver.precision_policy.allow_fallback:
            need_fp64 = (not dr.fp32_safe) and dr.reason != "nonfinite_values"
            need_fp32 = (
                solver.precision_mode == "fp16" and not dr.fp16_safe and dr.fp32_safe
            )
            if need_fp64 or need_fp32:
                fb_mode = "fp64" if need_fp64 else "fp32"
                fb_solver = (
                    solver._get_fp64_trace_ref_solver()
                    if need_fp64
                    else solver._get_fp32_fallback_solver()
                )
                fb_rep = resolve_precision(
                    fb_mode,
                    eps=solver.precision_report.eps,
                    has_fp16=False,
                    is_complex=solver.is_complex,
                    policy=solver.precision_policy,
                )
                fb_report = PrecisionReport(
                    requested=solver.precision_report.requested,
                    resolved=fb_rep.resolved,
                    work_real_dtype=fb_rep.work_real_dtype,
                    work_complex_dtype=fb_rep.work_complex_dtype,
                    storage_dtype=fb_rep.storage_dtype,
                    vram_ratio_vs_fp64=fb_rep.vram_ratio_vs_fp64,
                    stage_dtypes=fb_rep.stage_dtypes,
                    eps=solver.precision_report.eps,
                    source="fallback_dynamic_range",
                    dynamic_range_safety_margin=dr.safety_margin,
                    fallback_reason=dr.reason,
                )
                solver.last_precision_trace = PrecisionTrace(
                    report=fb_report,
                    table_bytes=fb_solver.proxy_memory_bytes,
                    fp64_table_bytes=solver.fp64_proxy_memory_bytes,
                    dynamic_range_safety_margin=dr.safety_margin,
                    fallback_reason=dr.reason,
                )
                return fb_solver.evaluate(
                    charges,
                    q_weights=q_weights,
                    in_tree_order=in_tree_order,
                    include_local=include_local,
                    return_device=return_device,
                    return_work_dtype=eff_return_work,
                    trace_precision=False,
                )

    in_is_narrow = in_dtype_orig in (
        np.dtype(np.float16),
        np.dtype(np.float32),
        np.dtype(np.complex64),
    )
    if solver.precision_mode == "fp64" or eff_return_work:
        out_ret_dtype = solver.proxy_dtype
    elif in_is_narrow:
        out_ret_dtype = np.dtype(np.complex64 if solver.is_complex else np.float32)
    else:
        out_ret_dtype = np.dtype(np.complex128 if solver.is_complex else np.float64)

    target_in_dtype = (
        solver.complex_dtype if solver.is_complex else solver.real_dtype
    )
    local_in_dtype = (
        np.dtype(np.complex128 if solver.is_complex else np.float64)
        if solver.precision_mode == "mixed"
        else None
    )
    charges_tree, charges_local_tree = _coerce_to_tree_host(
        solver,
        st,
        q_in,
        in_tree_order=in_tree_order,
        expected_shape=(solver.n_in, solver.n_pts),
        target_dtype=target_in_dtype,
        local_dtype=local_in_dtype,
        name="charges",
    )

    weights_tree: np.ndarray | None = None
    weights_local_tree: np.ndarray | None = None
    if q_weights is not None:
        weights_tree, weights_local_tree = _coerce_to_tree_host(
            solver,
            st,
            q_weights,
            in_tree_order=in_tree_order,
            expected_shape=(solver.n_pts,),
            target_dtype=solver.real_dtype,
            local_dtype=np.dtype(np.float64)
            if solver.precision_mode == "mixed"
            else None,
            name="q_weights",
            flatten_1d=True,
        )
    elif solver.volume_projection:
        weights_tree = st.default_gl_weights

    q_shape = (solver.q_order,) * solver.dim
    bytes_per_leaf_work = (
        2
        * max(solver.n_in, solver.n_out)
        * (max(solver.q_order, solver.n_proxy) ** solver.dim)
        * solver.proxy_dtype.itemsize
    )
    leaf_chunk = max(1, solver.max_workspace_bytes // max(1, bytes_per_leaf_work))

    # --- Stage 1: P2Proxy + streamed Leaf2Parent ---
    zero_array_native_c(st.proxy_q)
    if st.proxy_q_scales is not None:
        zero_array_native_c(st.proxy_q_scales)

    leaf_f16: tuple[np.ndarray, np.ndarray] | None = None
    if solver._use_fp16_storage and solver.n_leaves > 0:
        raw_leaf = gather_leaf_particles_native_c(charges_tree, st.leaf_gather_idx)
        bits_2d, sc_1d = per_box_rescale_native_c(
            raw_leaf.reshape(solver.n_leaves * solver.n_in, solver.n_q)
        )
        leaf_f16 = (
            bits_2d.reshape(solver.n_leaves, solver.n_in, solver.n_q),
            sc_1d.reshape(solver.n_leaves, solver.n_in),
        )

    if (
        st.stored_leaf_gather_idx is not None
        and st.stored_leaf_proxy_slots is not None
    ):
        for c0 in range(0, solver._n_stored_leaves, leaf_chunk):
            c1 = min(solver._n_stored_leaves, c0 + leaf_chunk)
            leaf_q = _load_leaf_chunk_host(
                solver,
                charges_tree,
                weights_tree,
                st.stored_leaf_gather_idx[c0:c1],
                None if st.stored_leaf_pos is None else st.stored_leaf_pos[c0:c1],
                leaf_f16,
            )
            leaf_proxy_q = tensor_contract_nd_native_c(
                leaf_q.reshape(c1 - c0, solver.n_in, *q_shape), st.p2proxy_mats
            )
            _scatter_proxy_host(
                leaf_proxy_q,
                st.stored_leaf_proxy_slots[c0:c1],
                st.proxy_q,
                st.proxy_q_scales,
                accumulate=False,
            )

    if st.streamed_shared_parent_slots is not None:
        shared_pa = st.streamed_shared_parent_slots
        n_sl = int(shared_pa.size)
        use_oct_factored = (
            solver.dim == 3
            and not solver.is_complex
            and st.streamed_oct_gidx is not None
            and st.m_l2p_stack is not None
        )
        if use_oct_factored:
            assert st.streamed_oct_gidx is not None and st.m_l2p_stack is not None
            bytes_per_pa = (
                max(
                    8 * solver.n_q,
                    4 * solver.q_order * solver.q_order * solver.n_proxy,
                    2 * solver.q_order * solver.n_proxy * solver.n_proxy,
                    solver.n_proxy**3,
                )
                * 2
                * solver.n_in
                * solver.proxy_dtype.itemsize
            )
            oct_chunk = max(1, solver.max_workspace_bytes // max(1, bytes_per_pa))
            direct_slice = (
                st.streamed_shared_parent_slice
                if not solver._use_fp16_storage
                else None
            )
            q_ord = solver.q_order
            is_fp16_lf = leaf_f16 is not None and st.streamed_oct_lpos is not None
            weighted_lf = weights_tree is not None
            g_oct_lf_knl = _gather_octant_leaves_knl(
                np.dtype(charges_tree.dtype).str, weighted_lf, is_fp16_lf
            )
            for c0 in range(0, n_sl, oct_chunk):
                c1 = min(n_sl, c0 + oct_chunk)
                nb_c = c1 - c0
                out_dt_oct = (
                    np.dtype(np.float32)
                    if is_fp16_lf
                    else np.dtype(charges_tree.dtype)
                )
                in_oct = st.scratch.get(
                    "oct_in_lf",
                    (nb_c, solver.n_in, 2, q_ord, 2, q_ord, 2, q_ord),
                    out_dt_oct,
                )
                sub_gidx = st.streamed_oct_gidx[c0:c1].reshape(
                    nb_c, 8, q_ord, q_ord, q_ord
                )
                if is_fp16_lf:
                    assert leaf_f16 is not None and st.streamed_oct_lpos is not None
                    lb_h, ls_h = leaf_f16
                    kw_lf: dict[str, Any] = {
                        "leaf_bits": lb_h.reshape(
                            solver.n_leaves, solver.n_in, q_ord, q_ord, q_ord
                        ),
                        "leaf_scales": ls_h,
                        "oct_lpos": st.streamed_oct_lpos[c0:c1],
                        "out_oct": in_oct,
                    }
                    if weighted_lf:
                        assert weights_tree is not None
                        kw_lf["weights"] = weights_tree
                        kw_lf["oct_gidx"] = sub_gidx
                    g_oct_lf_knl(**kw_lf)
                elif weighted_lf:
                    assert weights_tree is not None
                    g_oct_lf_knl(
                        values=charges_tree,
                        weights=weights_tree,
                        oct_gidx=sub_gidx,
                        out_oct=in_oct,
                    )
                else:
                    g_oct_lf_knl(
                        values=charges_tree, oct_gidx=sub_gidx, out_oct=in_oct
                    )

                if direct_slice is not None:
                    s0, s1 = direct_slice[0] + c0, direct_slice[0] + c1
                    _octant_coarsen_3d_host(
                        in_oct,
                        st.m_l2p_stack,
                        st.m_l2p_stack_t,
                        q_ord,
                        solver.n_proxy,
                        out=st.proxy_q[s0:s1],
                        pool=st.scratch,
                    )
                else:
                    coarsened_pa = _octant_coarsen_3d_host(
                        in_oct,
                        st.m_l2p_stack,
                        st.m_l2p_stack_t,
                        q_ord,
                        solver.n_proxy,
                        pool=st.scratch,
                    )
                    _scatter_proxy_host(
                        coarsened_pa,
                        shared_pa[c0:c1],
                        st.proxy_q,
                        st.proxy_q_scales,
                        accumulate=False,
                    )
        else:
            active_slots = [
                (slot, gidx, lpos)
                for slot, (gidx, lpos) in enumerate(
                    zip(
                        st.streamed_slot_gather_idx,
                        st.streamed_slot_leaf_pos,
                        strict=True,
                    )
                )
                if gidx is not None
            ]
            for c0 in range(0, n_sl, leaf_chunk):
                c1 = min(n_sl, c0 + leaf_chunk)
                coarsened_accum: np.ndarray | None = None
                for slot, gidx, lpos in active_slots:
                    leaf_q = _load_leaf_chunk_host(
                        solver,
                        charges_tree,
                        weights_tree,
                        gidx[c0:c1],
                        None if lpos is None else lpos[c0:c1],
                        leaf_f16,
                    )
                    coarsened_accum = tensor_contract_nd_native_c(
                        leaf_q.reshape(c1 - c0, solver.n_in, *q_shape),
                        st.leaf2parent_mats[slot],
                        out=coarsened_accum,
                        accumulate=(coarsened_accum is not None),
                    )
                assert coarsened_accum is not None
                _scatter_proxy_host(
                    coarsened_accum,
                    shared_pa[c0:c1],
                    st.proxy_q,
                    st.proxy_q_scales,
                    accumulate=False,
                )
    else:
        for slot, (gidx, pa_slots, lpos) in enumerate(
            zip(
                st.streamed_slot_gather_idx,
                st.streamed_slot_parent_slots,
                st.streamed_slot_leaf_pos,
                strict=True,
            )
        ):
            if gidx is None or pa_slots is None:
                continue
            n_sl = int(pa_slots.size)
            for c0 in range(0, n_sl, leaf_chunk):
                c1 = min(n_sl, c0 + leaf_chunk)
                leaf_q = _load_leaf_chunk_host(
                    solver,
                    charges_tree,
                    weights_tree,
                    gidx[c0:c1],
                    None if lpos is None else lpos[c0:c1],
                    leaf_f16,
                )
                coarsened_q = tensor_contract_nd_native_c(
                    leaf_q.reshape(c1 - c0, solver.n_in, *q_shape),
                    st.leaf2parent_mats[slot],
                )
                _scatter_proxy_host(
                    coarsened_q,
                    pa_slots[c0:c1],
                    st.proxy_q,
                    st.proxy_q_scales,
                    accumulate=True,
                )

    # --- Stage 2: Upward Proxy2Parent ---
    for oct_map in reversed(st.octant_levels):
        if (
            solver.dim == 3
            and not solver.is_complex
            and oct_map.shared_parents is not None
            and oct_map.oct_children is not None
            and st.m_coa_stack is not None
        ):
            shared_pa = oct_map.shared_parents
            n_pa = int(shared_pa.size)
            bytes_per_pa = (
                12 * solver.n_in * (solver.n_proxy**3) * solver.proxy_dtype.itemsize
            )
            oct_chunk = max(1, solver.max_workspace_bytes // max(1, bytes_per_pa))
            direct_slice = (
                oct_map.shared_parents_slice
                if not solver._use_fp16_storage
                else None
            )
            is_fp16_p = st.proxy_q_scales is not None
            g_oct_knl = _gather_octants_knl(
                np.dtype(st.proxy_q.dtype).str, is_fp16_p
            )
            out_dt_o = (
                np.dtype(np.float32) if is_fp16_p else np.dtype(st.proxy_q.dtype)
            )
            n_p = solver.n_proxy
            for c0 in range(0, n_pa, oct_chunk):
                c1 = min(n_pa, c0 + oct_chunk)
                nb_c = c1 - c0
                in_oct = st.scratch.get(
                    "oct_in_up",
                    (nb_c, solver.n_in, 2, n_p, 2, n_p, 2, n_p),
                    out_dt_o,
                )
                if is_fp16_p:
                    g_oct_knl(
                        src_bits=st.proxy_q,
                        src_scales=st.proxy_q_scales,
                        oct_slots=oct_map.oct_children[c0:c1],
                        out_oct=in_oct,
                    )
                else:
                    g_oct_knl(
                        src_proxy=st.proxy_q,
                        oct_slots=oct_map.oct_children[c0:c1],
                        out_oct=in_oct,
                    )
                if direct_slice is not None:
                    s0, s1 = direct_slice[0] + c0, direct_slice[0] + c1
                    _octant_coarsen_3d_host(
                        in_oct,
                        st.m_coa_stack,
                        st.m_coa_stack_t,
                        n_p,
                        n_p,
                        out=st.proxy_q[s0:s1],
                        pool=st.scratch,
                    )
                else:
                    coarsened_pa = _octant_coarsen_3d_host(
                        in_oct,
                        st.m_coa_stack,
                        st.m_coa_stack_t,
                        n_p,
                        n_p,
                        pool=st.scratch,
                    )
                    _scatter_proxy_host(
                        coarsened_pa,
                        shared_pa[c0:c1],
                        st.proxy_q,
                        st.proxy_q_scales,
                        accumulate=False,
                    )
        elif oct_map.shared_parents is not None:
            accum_up: np.ndarray | None = None
            for slot, ch_arr in enumerate(oct_map.slot_children):
                if ch_arr is None:
                    continue
                child_q = _gather_proxy_host(
                    solver, st.proxy_q, st.proxy_q_scales, ch_arr
                )
                accum_up = tensor_contract_nd_native_c(
                    child_q,
                    st.proxy2parent_mats[slot],
                    out=accum_up,
                    accumulate=(accum_up is not None),
                )
            if accum_up is not None:
                _scatter_proxy_host(
                    accum_up,
                    oct_map.shared_parents,
                    st.proxy_q,
                    st.proxy_q_scales,
                    accumulate=True,
                )
        else:
            for slot, (ch_arr, pa_arr) in enumerate(
                zip(oct_map.slot_children, oct_map.slot_parents, strict=True)
            ):
                if ch_arr is None or pa_arr is None:
                    continue
                child_q = _gather_proxy_host(
                    solver, st.proxy_q, st.proxy_q_scales, ch_arr
                )
                coarsened_q = tensor_contract_nd_native_c(
                    child_q, st.proxy2parent_mats[slot]
                )
                _scatter_proxy_host(
                    coarsened_q,
                    pa_arr,
                    st.proxy_q,
                    st.proxy_q_scales,
                    accumulate=True,
                )

    if snaps is not None:
        snaps["proxy_q_upward"] = _dump_proxy_host(st.proxy_q, st.proxy_q_scales)

    # --- Stage 3 & 4: Root G_root & Multilevel Difference D_ell PW ---
    zero_array_native_c(st.proxy_u)
    if st.proxy_u_scales is not None:
        zero_array_native_c(st.proxy_u_scales)

    rp = st.root_pw_plan
    if solver._use_fp16_storage:
        root_src_p = _gather_proxy_host(
            solver, st.proxy_q, st.proxy_q_scales, st.root_slot
        )
        root_pw_src = _eval_proxy2pw_host(solver, root_src_p, rp)
        root_pw_loc = pw_colleague_translate_native_c(
            root_pw_src,
            rp.symbol,
            rp.shifts_1d,
            rp.csr_starts,
            rp.pair_sbox,
            rp.pair_sids_1d,
        )
        root_loc_p = _eval_pw2proxy_host(solver, root_pw_loc, rp)
        _scatter_proxy_host(
            root_loc_p, st.root_slot, st.proxy_u, st.proxy_u_scales, accumulate=False
        )
    else:
        root_pw_src = _eval_proxy2pw_host(solver, st.proxy_q[0:1], rp)
        root_pw_loc = pw_colleague_translate_native_c(
            root_pw_src,
            rp.symbol,
            rp.shifts_1d,
            rp.csr_starts,
            rp.pair_sbox,
            rp.pair_sids_1d,
        )
        _eval_pw2proxy_host(
            solver, root_pw_loc, rp, out=st.proxy_u[0:1], accumulate=False
        )

    direct_raw = not solver._use_fp16_storage
    for lp in st.diff_pw_plans:
        if lp.n_active == 0 or lp.n_pairs == 0:
            continue
        acc_lvl = lp.level == 0
        if (
            lp.slabs is not None
            and lp.shifts_minus is not None
            and lp.shifts_plus is not None
        ):
            pw_shape = tuple(int(s) for s in lp.symbol.shape[2:])
            box_pw_bytes = (
                solver.n_in
                * int(math.prod(pw_shape))
                * solver.complex_dtype.itemsize
            )
            carry_pw: np.ndarray | None = None
            prev_slab: _PWSlabHost | None = None
            for s_idx, slab in enumerate(lp.slabs):
                n_halo = int(slab.halo_proxy_slots.size)
                overlap_planes = (
                    max(0, prev_slab.halo_stop - slab.halo_start)
                    if (prev_slab is not None and slab.plane_size > 0)
                    else 0
                )
                n_ov = overlap_planes * slab.plane_size
                if carry_pw is not None and 0 < n_ov < n_halo:
                    src_pw = st.scratch.get(
                        "pw_src_slab",
                        (n_halo, solver.n_in, *pw_shape),
                        solver.complex_dtype,
                    )
                    src_pw[:n_ov] = carry_pw
                    carry_pw = None
                    src_new = _gather_proxy_host(
                        solver,
                        st.proxy_q,
                        st.proxy_q_scales,
                        slab.halo_proxy_slots[n_ov:],
                    )
                    _eval_proxy2pw_host(
                        solver,
                        src_new,
                        lp,
                        out_pw=src_pw[n_ov:],
                        pool=st.scratch,
                    )
                else:
                    carry_pw = None
                    src_proxy = _gather_proxy_host(
                        solver, st.proxy_q, st.proxy_q_scales, slab.halo_proxy_slots
                    )
                    src_pw = _eval_proxy2pw_host(
                        solver, src_proxy, lp, pool=st.scratch
                    )

                if s_idx + 1 < len(lp.slabs) and slab.plane_size > 0:
                    nxt_slab = lp.slabs[s_idx + 1]
                    nxt_ov_planes = max(0, slab.halo_stop - nxt_slab.halo_start)
                    nxt_ov = nxt_ov_planes * slab.plane_size
                    if (
                        0 < nxt_ov < n_halo
                        and nxt_ov * box_pw_bytes <= solver.max_workspace_bytes // 2
                    ):
                        carry_pw = st.scratch.get(
                            "pw_carry",
                            (nxt_ov, solver.n_in, *pw_shape),
                            solver.complex_dtype,
                        )
                        np.copyto(carry_pw, src_pw[n_halo - nxt_ov :])

                loc_pw = pw_directional_colleague_translate_native_c(
                    src_pw,
                    lp.symbol,
                    lp.shifts_minus,
                    lp.shifts_plus,
                    slab.nbr_minus,
                    slab.nbr_plus,
                    has_minus=slab.has_minus,
                    has_plus=slab.has_plus,
                    inner_slice=(slab.inner_offset, slab.inner_count),
                    nbr_self_0=slab.nbr_self_0,
                    pool=st.scratch,
                )
                if direct_raw and slab.tgt_slice is not None:
                    _eval_pw2proxy_host(
                        solver,
                        loc_pw,
                        lp,
                        out=st.proxy_u[slab.tgt_slice[0] : slab.tgt_slice[1]],
                        accumulate=acc_lvl,
                        pool=st.scratch,
                    )
                else:
                    loc_proxy = _eval_pw2proxy_host(
                        solver, loc_pw, lp, pool=st.scratch
                    )
                    _scatter_proxy_host(
                        loc_proxy,
                        slab.tgt_proxy_slots,
                        st.proxy_u,
                        st.proxy_u_scales,
                        accumulate=acc_lvl,
                    )
                prev_slab = slab
        elif lp.csr_chunks is not None:
            for ch in lp.csr_chunks:
                src_proxy = _gather_proxy_host(
                    solver, st.proxy_q, st.proxy_q_scales, ch.src_proxy_slots
                )
                src_pw = _eval_proxy2pw_host(solver, src_proxy, lp)
                loc_pw = pw_colleague_translate_native_c(
                    src_pw,
                    lp.symbol,
                    lp.shifts_1d,
                    ch.csr_starts,
                    ch.pair_sbox,
                    ch.pair_sids_1d,
                )
                loc_proxy = _eval_pw2proxy_host(solver, loc_pw, lp)
                _scatter_proxy_host(
                    loc_proxy,
                    ch.tgt_proxy_slots,
                    st.proxy_u,
                    st.proxy_u_scales,
                    accumulate=acc_lvl,
                )
        else:
            if direct_raw and lp.active_slice is not None:
                src_proxy = st.proxy_q[lp.active_slice[0] : lp.active_slice[1]]
            else:
                src_proxy = _gather_proxy_host(
                    solver, st.proxy_q, st.proxy_q_scales, lp.active_boxes
                )
            src_pw = _eval_proxy2pw_host(solver, src_proxy, lp, pool=st.scratch)
            if (
                lp.nbr_minus is not None
                and lp.has_minus is not None
                and lp.nbr_plus is not None
                and lp.has_plus is not None
                and lp.shifts_minus is not None
                and lp.shifts_plus is not None
            ):
                loc_pw = pw_directional_colleague_translate_native_c(
                    src_pw,
                    lp.symbol,
                    lp.shifts_minus,
                    lp.shifts_plus,
                    lp.nbr_minus,
                    lp.nbr_plus,
                    has_minus=lp.has_minus,
                    has_plus=lp.has_plus,
                    pool=st.scratch,
                )
            else:
                loc_pw = pw_colleague_translate_native_c(
                    src_pw,
                    lp.symbol,
                    lp.shifts_1d,
                    lp.csr_starts,
                    lp.pair_sbox,
                    lp.pair_sids_1d,
                )
            if direct_raw and lp.active_slice is not None:
                _eval_pw2proxy_host(
                    solver,
                    loc_pw,
                    lp,
                    out=st.proxy_u[lp.active_slice[0] : lp.active_slice[1]],
                    accumulate=acc_lvl,
                    pool=st.scratch,
                )
            else:
                loc_proxy = _eval_pw2proxy_host(solver, loc_pw, lp, pool=st.scratch)
                _scatter_proxy_host(
                    loc_proxy,
                    lp.active_boxes,
                    st.proxy_u,
                    st.proxy_u_scales,
                    accumulate=acc_lvl,
                )

    if snaps is not None:
        snaps["proxy_u_pw"] = _dump_proxy_host(st.proxy_u, st.proxy_u_scales)

    # --- Stage 5: Downward Parent2Child ---
    for oct_map in st.octant_levels:
        if (
            solver.dim == 3
            and not solver.is_complex
            and oct_map.shared_parents is not None
            and oct_map.oct_children is not None
            and st.m_ref_stack is not None
        ):
            shared_pa = oct_map.shared_parents
            n_pa = int(shared_pa.size)
            bytes_per_pa = (
                12 * solver.n_out * (solver.n_proxy**3) * solver.proxy_dtype.itemsize
            )
            oct_chunk = max(1, solver.max_workspace_bytes // max(1, bytes_per_pa))
            direct_slice = (
                oct_map.shared_parents_slice
                if not solver._use_fp16_storage
                else None
            )
            is_fp16_u = st.proxy_u_scales is not None
            sc_oct_knl = _scatter_octants_knl(
                np.dtype(st.proxy_u.dtype).str, True, is_fp16_u
            )
            n_p = solver.n_proxy
            for c0 in range(0, n_pa, oct_chunk):
                c1 = min(n_pa, c0 + oct_chunk)
                if direct_slice is not None:
                    parent_u = st.proxy_u[
                        direct_slice[0] + c0 : direct_slice[0] + c1
                    ]
                else:
                    parent_u = _gather_proxy_host(
                        solver, st.proxy_u, st.proxy_u_scales, shared_pa[c0:c1]
                    )
                out_oct = _octant_refine_3d_host(
                    parent_u,
                    st.m_ref_stack,
                    st.m_ref_stack_t,
                    n_p,
                    n_p,
                    pool=st.scratch,
                )
                oct_flat = oct_map.oct_children[c0:c1].reshape(-1)
                if is_fp16_u:
                    sc_oct_knl(
                        in_oct=out_oct,
                        oct_slots=oct_flat,
                        out_bits=st.proxy_u,
                        out_scales=st.proxy_u_scales,
                        n_ch=solver.n_out,
                        n_p=n_p,
                    )
                else:
                    sc_oct_knl(
                        in_oct=out_oct,
                        oct_slots=oct_flat,
                        out_proxy=st.proxy_u,
                        n_ch=solver.n_out,
                        n_p=n_p,
                    )
        elif oct_map.shared_parents is not None:
            parent_u = _gather_proxy_host(
                solver, st.proxy_u, st.proxy_u_scales, oct_map.shared_parents
            )
            for slot, ch_arr in enumerate(oct_map.slot_children):
                if ch_arr is None:
                    continue
                child_u = tensor_contract_nd_native_c(
                    parent_u, st.parent2child_mats[slot]
                )
                _scatter_proxy_host(
                    child_u, ch_arr, st.proxy_u, st.proxy_u_scales, accumulate=True
                )
        else:
            for slot, (ch_arr, pa_arr) in enumerate(
                zip(oct_map.slot_children, oct_map.slot_parents, strict=True)
            ):
                if ch_arr is None or pa_arr is None:
                    continue
                parent_u = _gather_proxy_host(
                    solver, st.proxy_u, st.proxy_u_scales, pa_arr
                )
                child_u = tensor_contract_nd_native_c(
                    parent_u, st.parent2child_mats[slot]
                )
                _scatter_proxy_host(
                    child_u, ch_arr, st.proxy_u, st.proxy_u_scales, accumulate=True
                )

    # --- Stage 6: Proxy2P + streamed Parent2Leaf ---
    out_pot_tree = st.scratch.get(
        "out_pot_tree", (solver.n_out, solver.n_pts), solver.proxy_dtype
    )
    zero_array_native_c(out_pot_tree)

    if (
        st.stored_leaf_gather_idx is not None
        and st.stored_leaf_proxy_slots is not None
    ):
        for c0 in range(0, solver._n_stored_leaves, leaf_chunk):
            c1 = min(solver._n_stored_leaves, c0 + leaf_chunk)
            leaf_proxy_u = _gather_proxy_host(
                solver,
                st.proxy_u,
                st.proxy_u_scales,
                st.stored_leaf_proxy_slots[c0:c1],
            )
            leaf_u = tensor_contract_nd_native_c(leaf_proxy_u, st.proxy2p_mats)
            scatter_add_leaf_particles_native_c(
                leaf_u.reshape(c1 - c0, solver.n_out, solver.n_q),
                st.stored_leaf_gather_idx[c0:c1],
                out_pot_tree,
                accumulate=False,
            )

    if st.streamed_shared_parent_slots is not None:
        shared_pa = st.streamed_shared_parent_slots
        n_sl = int(shared_pa.size)
        use_oct_factored = (
            solver.dim == 3
            and not solver.is_complex
            and st.streamed_oct_gidx is not None
            and st.m_p2l_stack is not None
        )
        if use_oct_factored:
            assert st.streamed_oct_gidx is not None and st.m_p2l_stack is not None
            bytes_per_pa = (
                max(
                    8 * solver.n_q,
                    4 * solver.q_order * solver.q_order * solver.n_proxy,
                    2 * solver.q_order * solver.n_proxy * solver.n_proxy,
                    solver.n_proxy**3,
                )
                * 2
                * solver.n_out
                * solver.proxy_dtype.itemsize
            )
            oct_chunk = max(1, solver.max_workspace_bytes // max(1, bytes_per_pa))
            direct_slice = (
                st.streamed_shared_parent_slice
                if not solver._use_fp16_storage
                else None
            )
            sc_lf_knl = _scatter_octant_leaves_knl(np.dtype(out_pot_tree.dtype).str)
            q_ord = solver.q_order
            for c0 in range(0, n_sl, oct_chunk):
                c1 = min(n_sl, c0 + oct_chunk)
                nb_c = c1 - c0
                if direct_slice is not None:
                    parent_u = st.proxy_u[
                        direct_slice[0] + c0 : direct_slice[0] + c1
                    ]
                else:
                    parent_u = _gather_proxy_host(
                        solver, st.proxy_u, st.proxy_u_scales, shared_pa[c0:c1]
                    )
                out_oct = _octant_refine_3d_host(
                    parent_u,
                    st.m_p2l_stack,
                    st.m_p2l_stack_t,
                    solver.n_proxy,
                    q_ord,
                    pool=st.scratch,
                )
                sc_lf_knl(
                    in_oct=out_oct,
                    oct_gidx=st.streamed_oct_gidx[c0:c1].reshape(
                        8 * nb_c, q_ord, q_ord, q_ord
                    ),
                    out_pts=out_pot_tree,
                    n_ch=solver.n_out,
                )
        else:
            active_slots_6 = [
                (slot, gidx)
                for slot, gidx in enumerate(st.streamed_slot_gather_idx)
                if gidx is not None
            ]
            for c0 in range(0, n_sl, leaf_chunk):
                c1 = min(n_sl, c0 + leaf_chunk)
                parent_u = _gather_proxy_host(
                    solver, st.proxy_u, st.proxy_u_scales, shared_pa[c0:c1]
                )
                for slot, gidx in active_slots_6:
                    leaf_u = tensor_contract_nd_native_c(
                        parent_u, st.parent2leaf_mats[slot]
                    )
                    scatter_add_leaf_particles_native_c(
                        leaf_u.reshape(c1 - c0, solver.n_out, solver.n_q),
                        gidx[c0:c1],
                        out_pot_tree,
                        accumulate=False,
                    )
    else:
        for slot, (gidx, pa_slots) in enumerate(
            zip(
                st.streamed_slot_gather_idx,
                st.streamed_slot_parent_slots,
                strict=True,
            )
        ):
            if gidx is None or pa_slots is None:
                continue
            n_sl = int(pa_slots.size)
            for c0 in range(0, n_sl, leaf_chunk):
                c1 = min(n_sl, c0 + leaf_chunk)
                parent_u = _gather_proxy_host(
                    solver, st.proxy_u, st.proxy_u_scales, pa_slots[c0:c1]
                )
                leaf_u = tensor_contract_nd_native_c(
                    parent_u, st.parent2leaf_mats[slot]
                )
                scatter_add_leaf_particles_native_c(
                    leaf_u.reshape(c1 - c0, solver.n_out, solver.n_q),
                    gidx[c0:c1],
                    out_pot_tree,
                    accumulate=False,
                )

    if snaps is not None:
        snaps["smooth_potential"] = out_pot_tree.copy()

    if (
        solver.precision_mode == "mixed"
        and np.dtype(out_pot_tree.dtype) != solver.output_accum_dtype
    ):
        out_pot_tree = np.ascontiguousarray(
            out_pot_tree, dtype=solver.output_accum_dtype
        )

    # --- Stage 7: Leaf local residual G_local on List 1 ---
    if include_local:
        if solver.local_evaluator is not None:
            local_charges = (
                charges_local_tree
                if charges_local_tree is not None
                else charges_tree
            )
            local_weights = (
                weights_local_tree
                if (
                    solver.precision_mode == "mixed"
                    and weights_local_tree is not None
                )
                else weights_tree
            )
            use_bare = (
                bool(getattr(solver.local_evaluator, "_accepts_bare_density", False))
                and st.default_gl_weights is not None
                and weights_tree is st.default_gl_weights
            )
            use_fp16 = leaf_f16 is not None and bool(
                getattr(solver.local_evaluator, "_accepts_fp16_leaves", False)
            )
            if bool(getattr(solver.local_evaluator, "_supports_native_c", False)):
                if use_fp16:
                    eval_box_dmk_local_native_c(
                        solver.local_evaluator,
                        solver,
                        local_charges,
                        out_pot_tree,
                        is_bare_density=use_bare,
                        f_leaf_fp16=leaf_f16,
                        weights_tree=weights_tree,
                    )
                elif use_bare:
                    eval_box_dmk_local_native_c(
                        solver.local_evaluator,
                        solver,
                        local_charges,
                        out_pot_tree,
                        is_bare_density=True,
                    )
                else:
                    weighted = (
                        local_charges
                        if local_weights is None
                        else np.ascontiguousarray(
                            local_charges * local_weights[None, :]
                        )
                    )
                    eval_box_dmk_local_native_c(
                        solver.local_evaluator,
                        solver,
                        weighted,
                        out_pot_tree,
                        is_bare_density=False,
                    )
            else:
                # Generic external OpenCL local_evaluator callback fallback
                cla_mod = _require_pyopencl_array()
                q = solver.queue
                if q is None:
                    raise ValueError(
                        "An OpenCL command queue is required for an external OpenCL "
                        "local_evaluator callback."
                    )
                out_dev = cla_mod.to_device(q, out_pot_tree)
                weighted = (
                    local_charges
                    if local_weights is None
                    else np.ascontiguousarray(local_charges * local_weights[None, :])
                )
                w_dev = cla_mod.to_device(q, weighted)
                solver.local_evaluator(solver, w_dev, out_dev, q)
                out_pot_tree = np.ascontiguousarray(out_dev.get(queue=q))
        else:
            if solver.volume_projection:
                raise ValueError(
                    "volume_projection=True requires a volume-consistent "
                    "local_evaluator "
                    "(such as BoxDMKLocalEvaluator) when include_local=True; pass "
                    "include_local=False to evaluate only the smooth volume pass"
                )
            local_q = (
                charges_local_tree
                if charges_local_tree is not None
                else charges_tree
            )
            if weights_tree is not None:
                w_ref = (
                    weights_local_tree
                    if weights_local_tree is not None
                    else weights_tree
                )
                local_q = local_q * w_ref[None, :]
            out_pot_tree = out_pot_tree + solver._eval_local_direct(local_q)

    if snaps is not None:
        snaps["total_potential"] = out_pot_tree.copy()
        if active_trace:
            solver._record_precision_trace(
                snaps,
                charges,
                q_weights=q_weights,
                in_tree_order=in_tree_order,
                include_local=include_local,
                transform=solver.transform,
            )

    if in_tree_order:
        # Return an owned copy so callers never alias the solver's scratch buffer.
        pot_out = out_pot_tree.copy()
    else:
        pot_out = gather_channels_1d_native_c(out_pot_tree, st.sorted_target_ids)
    if np.dtype(pot_out.dtype) != out_ret_dtype:
        pot_out = pot_out.astype(out_ret_dtype, copy=False)
    if is_1d_input and solver.n_out == 1:
        pot_out = pot_out.reshape(solver.n_pts)
    if return_device:
        cla_mod = _require_pyopencl_array()
        if solver.queue is None:
            raise ValueError(
                "return_device=True requires an OpenCL command queue."
            )
        return cla_mod.to_device(solver.queue, np.ascontiguousarray(pot_out))
    return pot_out
