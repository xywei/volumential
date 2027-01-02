# SPDX-License-Identifier: MIT
"""Native-C host-state and leaf-stage evaluation helpers."""

from __future__ import annotations

from typing import Any

import numpy as np

from volumential._runtime.device import to_host
from volumential._runtime.native_c_backend import SolverCalls
from volumential.fmm.pde_conforming.engine._base_eval import (
    _build_decode_slices,
    _build_up_slices,
)
from volumential.fmm.pde_conforming.engine._helpers import (
    _check_fp16_leaf_range,
    _is_cl_array,
    _require_pyopencl,
)
from volumential.fmm.pde_conforming.kernels import _compact_index_array


_C = np.ascontiguousarray


def _nc_calls_impl(self: Any) -> SolverCalls:
    calls = getattr(self.wrangler, "_solver_calls", None)
    return self._nc_own_calls if calls is None else calls


def _m_arr(q: Any, arr: Any, dt: Any) -> np.ndarray | None:
    return None if arr is None else _C(to_host(q, arr), dtype=dt)


def _m_dict(q: Any, mp: Any, dt: Any) -> dict[int, np.ndarray] | None:
    return None if mp is None else {
        int(k): _C(to_host(q, v), dtype=dt) for k, v in mp.items()
    }


def _m_cases(q: Any, h_obj: Any, d_obj: Any, dt: Any) -> Any:
    src = h_obj if h_obj is not None else d_obj
    if isinstance(src, dict):
        return _m_dict(q, src, dt)
    if isinstance(src, np.ndarray) or _is_cl_array(src):
        return _m_arr(q, src, dt)
    return None


def _ensure_native_c_host_state_impl(self: Any) -> None:
    if self._nc_host_ready:
        return
    q, dt = self.wrangler.queue, self.dtype
    self._nc_scratch = self._nc_calls.new_pool()
    self._nc_c1d_host = tuple(_C(to_host(q, m), dt) for m in self._c1d_dev)
    self._nc_c1d_weighted_host = tuple(
        _C(to_host(q, m), dt) for m in self._c1d_weighted_dev
    )
    self._nc_mode_flat_idx_host = _m_arr(q, self._mode_flat_idx_dev, np.int32)
    self._nc_act_inv_vol_dt_host = _C(self._act_inv_vol_host, dt)
    self._nc_inv_w_unit_f64_host = _C(1.0 / self._w_c_unit_host, np.float64)
    self._nc_oct_idx_host = _C(self._oct_meta.node_oct_idx_host, np.int32)
    self._nc_par_signs_host = _C(self._oct_meta.node_par_signs_host, dt)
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
            None if st.svd_factors is None else (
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
            "svd_factors_host": None if svd_src is None else {
                int(c): (_C(to_host(q, u), dt), _C(to_host(q, v), dt))
                for c, (u, v) in svd_src.items()
            },
        }
    self._nc_host_ready = True


def _encode_src_modes_native_c_impl(
    self: Any, values_tree_host: np.ndarray, *, is_weighted: bool
) -> tuple[np.ndarray, np.ndarray]:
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
    vals, gidx = _C(values_tree_host), self._box_gidx_c_host
    f_flat = gather_leaf_particles_native_c(
        vals.reshape(1, int(vals.size)), gidx,
        out=empty("leaf f", (len(gidx), 1, gidx.shape[1]), vals.dtype),
    )

    def _ftz(tag: str, arr: np.ndarray) -> np.ndarray:
        return flush_fp32_subnormals_native_c(
            arr, out=empty(f"{tag} ftz", arr.shape, np.float32),
            thresh_buf=empty(f"{tag} ftz thresh", (1,), np.float32),
        )

    def _rounded(name: str, x: np.ndarray) -> np.ndarray:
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
    from volumential.fmm.pde_conforming._native_c import (
        run_octant_butterfly_scatter_native_c,
        run_parity_matvec_native_c,
    )

    self._ensure_native_c_host_state()
    om, q = self._oct_meta, self.wrangler.queue
    n_oct = om.n_par * om.n_oct
    for s_name, n_b, pmat, s_idx, gidx, tails in _build_decode_slices(
        self, extra_tail_by_lev, host=True
    ):
        br = self._get_box_range_host(n_b)
        y_oct = self._nc_scratch.get(s_name, (n_b, n_oct), self.dtype)
        run_parity_matvec_native_c(
            u_H_host, pmat, y_oct,
            src_idx=br if s_idx is None else s_idx, dst_idx=br,
            accumulate=False, queue=q,
        )
        for ti, tp, p_dst, _ in tails:
            ts = br if p_dst is None else self._get_box_range_host(int(p_dst.size))
            run_parity_matvec_native_c(
                ti, tp, y_oct, src_idx=ts, dst_idx=br if p_dst is None else p_dst,
                accumulate=True, queue=q,
            )
        assert gidx is not None
        run_octant_butterfly_scatter_native_c(
            y_oct, self._nc_oct_idx_host, self._nc_par_signs_host,
            gidx, pot_host, accumulate=accumulate,
        )


def _eval_direct_target_native_c_impl(
    self: Any, st_idx: int, src_raw_host: np.ndarray, src_act_host: np.ndarray,
    pot_host: np.ndarray, *, defer_decode: bool,
) -> np.ndarray | None:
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
    for s_name, n_b, pmat, s_idx, bsc, gidx, _ in _build_up_slices(
        self, st, host=True, tbox_up_scale=st_h["tbox_up_scale"]
    ):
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
        dm = self._nc_scratch.get("box_disp_mass", (plan.n_active_boxes,), self.dtype)
        run_box_disp_mass_native_c(
            src_act_host, st_h["disp_w_src"], st_h["disp_source_factor"], dm
        )
    dkw = {
        "box_disp_mass": dm, "csr_starts": st_h["csr_starts"],
        "pair_sbox": st_h["pair_sbox"], "n_pairs": plan.n_pairs,
    }
    if st.orbit_tables is not None and st.orbit_plan is not None:
        u_f = self._nc_scratch.get(
            f"u_H_full_{st_idx}",
            (plan.n_tboxes + st.orbit_plan.pad_rows, self.n_tgt_H), self.dtype,
        )
        (
            run_folded_orbit_list1_native_c
            if self.uses_folded_list1 else run_orbit_resident_list1_native_c
        )(src_act_host, st.orbit_tables, st.orbit_plan, u_f, queue=q, **dkw)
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
        and st_h["csr_starts"] is not None and st_h["pair_sbox"] is not None
        and st_h["pair_cid"] is not None and st_h["pair_scale"] is not None
    ):
        u_H = self._nc_scratch.get(
            f"u_H_csr_{st_idx}", (plan.n_tboxes, self.n_tgt_H), self.dtype
        )
        run_compressed_list1_csr_native_c(
            src_act_host, st_h["T_cases_T"], st_h["csr_starts"], st_h["pair_sbox"],
            st_h["pair_cid"], st_h["pair_scale"], u_H,
            n_pairs=plan.n_pairs, box_disp_mass=dm,
        )
    else:
        cl, cla = _require_pyopencl()
        pot_d = cla.to_device(q, _C(pot_host))
        u_hd, evt = self._eval_direct_target(
            st, cla.to_device(q, _C(src_raw_host)),
            cla.to_device(q, _C(src_act_host)), pot_d,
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
