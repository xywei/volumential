# SPDX-License-Identifier: MIT
"""Native-C host-state and leaf-stage evaluation helpers for PDE-conforming engines."""

from __future__ import annotations

from typing import Any

import numpy as np

from volumential._runtime.device import to_host
from volumential._runtime.native_c_backend import SolverCalls
from volumential.fmm.pde_conforming.basis import _ParitySparseMatrixDev
from volumential.fmm.pde_conforming.engine._helpers import (
    _is_cl_array,
    _require_pyopencl,
)
from volumential.fmm.pde_conforming.kernels import _compact_index_array


def _nc_calls_impl(self) -> SolverCalls:
    """Arrays and calls that stay from one solve of the wrangler to the next."""
    calls = getattr(self.wrangler, "_solver_calls", None)
    if calls is None:
        calls = self._nc_own_calls
    return calls


def _ensure_native_c_host_state_impl(self) -> None:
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
                        if _is_cl_array(st.T_cases_T_dev)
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


def _encode_src_modes_native_c_impl(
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


def _decode_u_H_to_pot_native_c_impl(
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


def _eval_direct_target_native_c_impl(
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
        cl, cla = _require_pyopencl()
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
