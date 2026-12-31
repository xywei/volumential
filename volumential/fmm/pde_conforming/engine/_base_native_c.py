# SPDX-License-Identifier: MIT
"""Native-C host-state and leaf-stage evaluation helpers."""

from __future__ import annotations

from typing import Any

import numpy as np

from volumential._runtime.device import to_host
from volumential._runtime.native_c_backend import SolverCalls
from volumential.fmm.pde_conforming.engine._helpers import (
    _check_fp16_leaf_range,
    _is_cl_array,
    _require_pyopencl,
)
from volumential.fmm.pde_conforming.kernels import _compact_index_array


def _nc_calls_impl(self: Any) -> SolverCalls:
    """Arrays and calls that stay from one solve of the wrangler to the next."""
    calls = getattr(self.wrangler, "_solver_calls", None)
    return self._nc_own_calls if calls is None else calls


def _m_arr(q: Any, arr: Any, dt: Any) -> np.ndarray | None:
    """Mirror an optional device/host array to contiguous host *dt*."""
    return None if arr is None else np.ascontiguousarray(to_host(q, arr), dtype=dt)


def _m_dict(q: Any, mp: Any, dt: Any) -> dict[int, np.ndarray] | None:
    """Mirror an optional ``{id: arr}`` mapping to contiguous host *dt*."""
    return None if mp is None else {
        int(k): np.ascontiguousarray(to_host(q, v), dtype=dt) for k, v in mp.items()
    }


def _m_cases(q: Any, h_obj: Any, d_obj: Any, dt: Any) -> Any:
    """Mirror dense case table array or dict preferring existing host storage."""
    src = h_obj if h_obj is not None else d_obj
    if isinstance(src, dict):
        return _m_dict(q, src, dt)
    if isinstance(src, np.ndarray) or _is_cl_array(src):
        return _m_arr(q, src, dt)
    return None


def _ensure_native_c_host_state_impl(self: Any) -> None:
    """Lazily mirror static device tables to host once for ``backend='loopty-c'``."""
    if self._nc_host_ready:
        return
    q, dt = self.wrangler.queue, self.dtype
    self._nc_scratch = self._nc_calls.new_pool()
    self._nc_c1d_host = tuple(
        np.ascontiguousarray(to_host(q, m), dtype=dt) for m in self._c1d_dev
    )
    self._nc_c1d_weighted_host = tuple(
        np.ascontiguousarray(to_host(q, m), dtype=dt)
        for m in self._c1d_weighted_dev
    )
    self._nc_mode_flat_idx_host = _m_arr(q, self._mode_flat_idx_dev, np.int32)
    self._nc_act_inv_vol_dt_host = np.ascontiguousarray(
        self._act_inv_vol_host, dtype=dt
    )
    self._nc_inv_w_unit_f64_host = np.ascontiguousarray(
        1.0 / self._w_c_unit_host, dtype=np.float64
    )
    self._nc_oct_idx_host = np.ascontiguousarray(
        self._oct_meta.node_oct_idx_host, dtype=np.int32
    )
    self._nc_par_signs_host = np.ascontiguousarray(
        self._oct_meta.node_par_signs_host, dtype=dt
    )
    self._nc_tbox_active_host = _m_arr(q, self._tbox_active_dev, np.int32)
    self._nc_tgt_pos_by_lev_host = _m_dict(q, self._tgt_pos_by_lev_dev, np.int32)
    self._nc_tgt_act_by_lev_host = _m_dict(q, self._tgt_act_by_lev_dev, np.int32)
    self._nc_tgt_gidx_by_lev_host = {
        lv: _compact_index_array(to_host(q, arr))
        for lv, arr in self._tgt_gidx_by_lev_dev.items()
    }
    self._nc_target_host = {}
    for i, st in enumerate(self._target_states):
        svd_src = (
            None if st.svd_factors is None
            else (
                st.svd_factors.factors_host
                if st.svd_factors.factors_host is not None
                else st.svd_factors.factors_dev
            )
        )
        self._nc_target_host[i] = {
            "tbox_up_scale": _m_arr(q, st.tbox_up_scale_dev, dt),
            "disp_w_src": _m_arr(q, st.disp_w_src_dev, dt),
            "disp_source_factor": _m_arr(q, st.disp_source_factor_dev, dt),
            "csr_starts": (
                None if st.plan.csr_starts_dev is None
                else _compact_index_array(to_host(q, st.plan.csr_starts_dev))
            ),
            "pair_sbox": _m_arr(q, st.plan.pair_sbox_dev, np.int32),
            "pair_cid": _m_arr(q, st.pair_cid_dev, np.int32),
            "pair_scale": _m_arr(q, st.pair_scale_dev, dt),
            "T_cases_T": _m_cases(q, st.T_cases_T_host, st.T_cases_T_dev, dt),
            "fp16_bits": _m_dict(q, st.T_cases_fp16_bits, np.uint16),
            "fp16_scales": _m_dict(q, st.T_cases_fp16_scales, np.float32),
            "svd_factors_host": (
                None if svd_src is None else {
                    int(c): (
                        np.ascontiguousarray(to_host(q, u), dtype=dt),
                        np.ascontiguousarray(to_host(q, v), dtype=dt),
                    )
                    for c, (u, v) in svd_src.items()
                }
            ),
        }
    self._nc_host_ready = True


def _encode_src_modes_native_c_impl(
    self: Any, values_tree_host: np.ndarray, *, is_weighted: bool
) -> tuple[np.ndarray, np.ndarray]:
    """Host Native-C separable Chebyshev source encode with zero OpenCL calls."""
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
    n_act, empty, hold = (
        self.plan.n_active_boxes, self._nc_calls.empty, self._nc_calls.hold
    )
    vals = np.ascontiguousarray(values_tree_host)
    gidx = self._box_gidx_c_host
    f_flat = gather_leaf_particles_native_c(
        vals.reshape(1, int(vals.size)), gidx,
        out=empty("leaf f", (len(gidx), 1, gidx.shape[1]), vals.dtype),
    )

    def _ftz(tag: str, arr: np.ndarray) -> np.ndarray:
        """Flush FP32 subnormals into a cached scratch buffer."""
        return flush_fp32_subnormals_native_c(
            arr, out=empty(f"{tag} ftz", arr.shape, np.float32),
            thresh_buf=empty(f"{tag} ftz thresh", (1,), np.float32),
        )

    def _rounded(name: str, x: np.ndarray) -> np.ndarray:
        """Flush FP32 subnormals and round-trip *x* through per-box FP16."""
        xf = _ftz(f"leaf {name} f32", hold(f"leaf {name} f32", x, np.float32))
        bits, sc = per_box_rescale_native_c(xf, temporary=True)
        return per_box_unscale_native_c(
            bits, sc, out=empty(f"leaf {name} f16", x.shape, np.float32)
        )

    if self._use_fp16_storage and n_act > 0:
        self._last_precision_fallback_reason = None
        if np.dtype(f_flat.dtype) == np.dtype(np.float32):
            f_flat = _rounded("re", f_flat.reshape(n_act, self.n_q))
        else:
            ok, margin, fb = _check_fp16_leaf_range(
                self._precision_policy, f_flat, n_act, self.n_q
            )
            self._last_safety_margin, self._last_precision_fallback_reason = (
                margin, fb
            )
            f_flat = (
                _rounded("re", f_flat.reshape(n_act, self.n_q))
                if ok else hold("leaf re f32", f_flat, np.float32)
            )
    elif self._use_fp16_complex_leaf and n_act > 0:
        fh = f_flat.reshape(n_act, self.n_q)
        f_flat = hold(
            "leaf f cast",
            _rounded("re", np.real(fh)) + 1j * _rounded("im", np.imag(fh)),
            np.complex64,
        )
    elif np.dtype(f_flat.dtype) != self.dtype:
        f_flat = hold("leaf f cast", f_flat, self.dtype)

    if self.dtype == np.dtype(np.float32) and n_act > 0:
        f_flat = _ftz("leaf f", f_flat)

    cheb_nd = tensor_contract_nd_native_c(
        f_flat.reshape(n_act, *((self.q,) * self.dim)),
        self._nc_c1d_weighted_host if is_weighted else self._nc_c1d_host,
        empty=lambda axis, *spec: empty(f"leaf {axis}", *spec),
    )
    kind = "weighted" if is_weighted else "plain"
    src_raw = empty(f"leaf raw {kind}", (n_act, self.n_src_raw), self.dtype)
    run_extract_modes_native_c(
        cheb_nd.reshape(n_act, self.n_q), self._nc_mode_flat_idx_host, src_raw,
        box_scale=self._nc_act_inv_vol_dt_host if is_weighted else None,
    )
    if self._p_act_parity is None:
        return src_raw, src_raw
    src_act = empty(f"leaf modes {kind}", (n_act, self.n_src), self.dtype)
    br = self._get_box_range_host(n_act)
    run_parity_matvec_native_c(
        src_raw, self._p_act_parity, src_act,
        src_idx=br, dst_idx=br, accumulate=False, queue=self.wrangler.queue,
    )
    return src_raw, src_act


def _decode_u_H_to_pot_native_c_impl(
    self: Any, u_H_host: np.ndarray, pot_host: np.ndarray, *,
    accumulate: bool, extra_tail_by_lev: dict[int, Any] | None,
) -> None:
    """Decode ``u_H_host`` (plus optional tail) into ``pot_host`` in Native-C."""
    from volumential.fmm.pde_conforming._native_c import (
        run_octant_butterfly_scatter_native_c,
        run_parity_matvec_native_c,
    )

    self._ensure_native_c_host_state()
    om, plan, q = self._oct_meta, self.plan, self.wrangler.queue
    n_oct = om.n_par * om.n_oct
    if self.is_homogeneous:
        assert self._V_H_oct_unit_dev is not None
        br = self._get_box_range_host(plan.n_tboxes)
        tails = (
            [(ti, tp, self._get_box_range_host(int(p.size)), p)
             for ti, tp, p, _ in extra_tail_by_lev.values()]
            if extra_tail_by_lev else []
        )
        slices = [
            ("y_oct_h", plan.n_tboxes, self._V_H_oct_unit_dev,
             br, br, self._tgt_gidx_c_host, tails)
        ]
    else:
        slices = []
        for lv in self._active_tgt_levels:
            has_t = bool(extra_tail_by_lev and lv in extra_tail_by_lev)
            if has_t:
                assert extra_tail_by_lev is not None
                ti, tp, pos, gidx = extra_tail_by_lev[lv]
            else:
                ti = tp = None
                pos = self._nc_tgt_pos_by_lev_host[lv]
                gidx = self._nc_tgt_gidx_by_lev_host[lv]
            n_lv = int(pos.size)
            br_lv = self._get_box_range_host(n_lv)
            assert gidx is not None
            slices.append((
                f"y_oct_lv_{lv}", n_lv, self._V_H_oct_by_lev_dev[lv], pos, br_lv,
                gidx, [(ti, tp, br_lv, br_lv)] if has_t else [],
            ))
    for s_name, n_b, pmat, s_idx, d_idx, gidx, tails in slices:
        y_oct = self._nc_scratch.get(s_name, (n_b, n_oct), self.dtype)
        run_parity_matvec_native_c(
            u_H_host, pmat, y_oct, src_idx=s_idx, dst_idx=d_idx,
            accumulate=False, queue=q,
        )
        for ti, tp, ts, td in tails:
            run_parity_matvec_native_c(
                ti, tp, y_oct, src_idx=ts, dst_idx=td, accumulate=True, queue=q
            )
        run_octant_butterfly_scatter_native_c(
            y_oct, self._nc_oct_idx_host, self._nc_par_signs_host,
            gidx, pot_host, accumulate=accumulate,
        )


def _eval_direct_target_native_c_impl(
    self: Any, st_idx: int, src_raw_host: np.ndarray, src_act_host: np.ndarray,
    pot_host: np.ndarray, *, defer_decode: bool,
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
    st, st_h = self._target_states[st_idx], self._nc_target_host[st_idx]
    om, plan, q = self._oct_meta, st.plan, self.wrangler.queue
    n_oct = om.n_par * om.n_oct
    up_iters = (
        [(
            "y_oct_up", plan.n_tboxes, st.S_up_oct_unit,
            self._nc_tbox_active_host, st_h["tbox_up_scale"], self._tgt_gidx_c_host,
        )]
        if self.is_homogeneous else [
            (
                f"y_oct_up_{lv}", int(self._nc_tgt_act_by_lev_host[lv].size),
                st.S_up_oct_by_lev[lv], self._nc_tgt_act_by_lev_host[lv],
                None, self._nc_tgt_gidx_by_lev_host[lv],
            )
            for lv in self._active_tgt_levels
        ]
    )
    for s_name, n_b, pmat, s_idx, bsc, gidx in up_iters:
        y_up = self._nc_scratch.get(s_name, (n_b, n_oct), self.dtype)
        run_parity_matvec_native_c(
            src_raw_host, pmat, y_up, src_idx=s_idx,
            dst_idx=self._get_box_range_host(n_b), box_scale=bsc,
            accumulate=False, queue=q,
        )
        run_octant_butterfly_scatter_native_c(
            y_up, self._nc_oct_idx_host, self._nc_par_signs_host,
            gidx, pot_host, accumulate=False,
        )

    dm: np.ndarray | None = None
    if st_h["disp_w_src"] is not None:
        dm_arr = self._nc_scratch.get(
            "box_disp_mass", (plan.n_active_boxes,), self.dtype
        )
        run_box_disp_mass_native_c(
            src_act_host, st_h["disp_w_src"], st_h["disp_source_factor"], dm_arr
        )
        dm = dm_arr
    dkw = {
        "box_disp_mass": dm, "csr_starts": st_h["csr_starts"],
        "pair_sbox": st_h["pair_sbox"], "n_pairs": plan.n_pairs,
    }
    if st.orbit_tables is not None and st.orbit_plan is not None:
        u_f = self._nc_scratch.get(
            f"u_H_full_{st_idx}",
            (plan.n_tboxes + st.orbit_plan.pad_rows, self.n_tgt_H), self.dtype,
        )
        run_l1 = (
            run_folded_orbit_list1_native_c
            if self.uses_folded_list1 else run_orbit_resident_list1_native_c
        )
        run_l1(src_act_host, st.orbit_tables, st.orbit_plan, u_f, queue=q, **dkw)
        u_H = u_f[: plan.n_tboxes]
    elif st.stream_plan is not None:
        u_f = self._nc_scratch.get(
            f"u_H_stream_{st_idx}",
            (plan.n_tboxes + st.stream_plan.pad_rows, self.n_tgt_H), self.dtype,
        )
        run_stream_plan_list1_native_c(
            src_act_host, st.stream_plan, u_f, t_cases_host=st_h["T_cases_T"],
            fp16_bits_host=st_h["fp16_bits"], fp16_scales_host=st_h["fp16_scales"],
            svd_ranks=None if st.svd_factors is None else st.svd_factors.ranks,
            svd_factors_host=st_h["svd_factors_host"], queue=q, **dkw,
        )
        u_H = u_f[: plan.n_tboxes]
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
            src_act_host, st_h["T_cases_T"], st_h["csr_starts"],
            st_h["pair_sbox"], st_h["pair_cid"], st_h["pair_scale"], u_H,
            n_pairs=plan.n_pairs, box_disp_mass=dm,
        )
    else:
        cl, cla = _require_pyopencl()
        pot_d = cla.to_device(q, np.ascontiguousarray(pot_host))
        u_hd, evt = self._eval_direct_target(
            st, cla.to_device(q, np.ascontiguousarray(src_raw_host)),
            cla.to_device(q, np.ascontiguousarray(src_act_host)), pot_d,
            defer_decode=defer_decode, evt=cl.enqueue_marker(q),
        )
        evt.wait()
        pot_host[:] = pot_d.get(queue=q)
        return u_hd.get(queue=q) if u_hd is not None else None

    if defer_decode:
        return u_H
    self._decode_u_H_to_pot_native_c(
        u_H, pot_host, accumulate=True, extra_tail_by_lev=None
    )
    return None
