# SPDX-License-Identifier: MIT
# pyright: reportInvalidTypeForm=false, reportGeneralTypeIssues=false
# pyright: reportInvalidTypeArguments=false
"""Verified Loopty @kernels, schedules, and launch helpers for 3D ExpM2L."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from functools import lru_cache
from typing import Any

import numpy as np
from loopty import (
    Arr,
    Const,
    Distinct,
    Fin,
    Ragged,
    Rows,
    Schedule,
    dims,
    kernel,
    reduce_sum,
    scratch,
)

from volumential._runtime.device import collect_events
from volumential.fmm.taylor_m2l import kernels as _tk
from volumential.fmm.taylor_m2l.kernels import _launch as _ln, _schedules as _sc


_COMPILED_CACHE, _is_cl_array = _ln._COMPILED_CACHE, _ln._is_cl_array
_require_pyopencl, _launch_2d = _ln._require_pyopencl, _ln.launch_2d
T_mat, T_out, T_val = _tk.T_mat, _tk.T_out, _tk.T_val
_unpack_fp16_expr, k_par_l2l, pairs = _tk._unpack_fp16_expr, _tk.k_par_l2l, _tk.pairs
n_boxes, n_cases, n_children = _tk.n_boxes, _tk.n_cases, _tk.n_children
n_cids, n_exp, n_in_dim, n_lam = _tk.n_cids, _tk.n_exp, _tk.n_in_dim, _tk.n_lam
n_merge_k, n_out_boxes, n_out_dim = _tk.n_merge_k, _tk.n_out_boxes, _tk.n_out_dim
n_parents, n_pts, n_q, n_slabs = _tk.n_parents, _tk.n_pts, _tk.n_q, _tk.n_slabs
n_src_boxes, n_tgt_boxes = _tk.n_src_boxes, _tk.n_tgt_boxes
exp_e2e_merge_kernel = _tk.taylor_e2e_merge_kernel
exp_e2e_merge_schedule = _tk.taylor_e2e_merge_schedule
exp_e2e_split_y_kernel = _tk.taylor_e2e_split_y_kernel
exp_e2e_split_y_schedule = _tk.taylor_e2e_split_y_schedule
exp_e2e_split_z_kernel = _tk.taylor_e2e_split_z_kernel
exp_e2e_split_z_schedule = _tk.taylor_e2e_split_z_schedule
exp_list34_csr_kernel = _tk.taylor_list34_csr_kernel
exp_list34_csr_schedule = _tk.taylor_list34_csr_schedule
exp_l2l_apply_wh_kernel = _tk.taylor_l2l_apply_wh_kernel
exp_l2l_apply_wh_schedule = _tk.taylor_l2l_apply_wh_schedule
exp_m2m_apply_wh_kernel = _tk.taylor_m2m_apply_wh_kernel
exp_m2m_apply_wh_schedule = _tk.taylor_m2m_apply_wh_schedule
exp_octant_wh_backward_kernel = _tk.taylor_octant_wh_backward_kernel
exp_octant_wh_backward_schedule = _tk.taylor_octant_wh_backward_schedule
exp_octant_wh_forward_kernel = _tk.taylor_octant_wh_forward_kernel
exp_octant_wh_forward_schedule = _tk.taylor_octant_wh_forward_schedule
__all__ = [
    "_COMPILED_CACHE", "T_mat", "T_out", "T_val", "_is_cl_array", "_launch_2d",
    "_require_pyopencl", "_unpack_fp16_expr", "exp_e2e_csr_kernel",
    "exp_e2e_csr_schedule", "exp_e2e_fp16_csr_kernel", "exp_e2e_fp16_csr_schedule",
    "exp_e2e_merge_kernel", "exp_e2e_merge_schedule", "exp_e2e_split_y_kernel",
    "exp_e2e_split_y_schedule", "exp_e2e_split_z_kernel", "exp_e2e_split_z_schedule",
    "exp_e2l_azimuthal_kernel", "exp_e2l_azimuthal_schedule",
    "exp_e2l_radial_kernel", "exp_e2l_radial_schedule", "exp_l2l_apply_wh_kernel",
    "exp_l2l_apply_wh_schedule", "exp_l2p_volume_kernel", "exp_l2p_volume_schedule",
    "exp_list34_csr_kernel", "exp_list34_csr_schedule", "exp_m2e_azimuthal_kernel",
    "exp_m2e_azimuthal_schedule", "exp_m2e_radial_kernel", "exp_m2e_radial_schedule",
    "exp_m2m_apply_wh_kernel", "exp_m2m_apply_wh_schedule",
    "exp_octant_wh_backward_kernel", "exp_octant_wh_backward_schedule",
    "exp_octant_wh_forward_kernel", "exp_octant_wh_forward_schedule",
    "exp_p2m_volume_kernel", "exp_p2m_volume_schedule", "exp_wigner_rotate_kernel",
    "exp_wigner_rotate_schedule", "k_par_l2l", "k_rad_e", "k_rad_o", "n_boxes",
    "n_cases", "n_ch", "n_ch_im", "n_ch_re", "n_children", "n_cids", "n_exp",
    "n_in_dim", "n_lam", "n_merge_k", "n_out_boxes", "n_out_dim", "n_parents",
    "n_pts", "n_q", "n_sh", "n_slabs", "n_src_boxes", "n_tgt_boxes", "pairs",
    "ring_modes",
]
n_sh, n_ch, n_ch_re, n_ch_im, k_rad_e, k_rad_o = dims(
    "n_sh n_ch n_ch_re n_ch_im k_rad_e k_rad_o")
ring_modes = Ragged("ring_modes")
@kernel
def exp_p2m_volume_kernel(
    src_weights: Arr[Fin[n_pts], T_val],
    box_gidx: Arr[Fin[n_boxes], Fin[n_q], Fin[n_pts]],
    p2m_mat: Arr[Fin[n_sh], Fin[n_q], T_mat],
    dst_idx: Arr[Fin[n_boxes], Distinct[Fin[n_out_boxes]]],
    mpole: Arr[Fin[n_out_boxes], Fin[n_sh], T_out],
):
    """Form real spherical-harmonic multipoles from leaf ``q^3`` weights."""
    for b in box_gidx.dom:
        for sh in p2m_mat.dom:
            mpole[dst_idx[b], sh] = reduce_sum(
                p2m_mat[sh, q] * src_weights[box_gidx[b, q]]
                for q in p2m_mat.dom[sh]
            )
@kernel
def exp_wigner_rotate_kernel(
    inp: Arr[Fin[n_boxes], Fin[n_sh], T_val],
    w_val: Arr[Fin[n_ch], Fin[n_sh], T_mat],
    w_col: Arr[Fin[n_ch], Fin[n_sh], Fin[n_sh]],
    out: Arr[Fin[n_boxes], Fin[n_sh], T_out], *, accumulate: Const[bool] = False,
):
    """Apply packed block-diagonal Wigner axis rotation across real harmonics."""
    for b in out.dom:
        for r in out.dom[b]:
            val = reduce_sum(w_val[k, r] * inp[b, w_col[k, r]] for k in w_val.dom)
            if accumulate:
                out[b, r] += val
            else:
                out[b, r] = val
@kernel
def exp_m2e_radial_kernel(
    mpole: Arr[Fin[n_boxes], Fin[n_sh], T_val],
    rad_even_val: Arr[Fin[n_lam], Fin[k_rad_e], Fin[n_ch], T_mat],
    rad_even_col: Arr[Fin[k_rad_e], Fin[n_ch], Fin[n_sh]],
    rad_odd_val: Arr[Fin[n_lam], Fin[k_rad_o], Fin[n_ch], T_mat],
    rad_odd_col: Arr[Fin[k_rad_o], Fin[n_ch], Fin[n_sh]],
    c_pos: Arr[Fin[n_boxes], Fin[n_lam], Fin[n_ch], T_out],
    c_neg: Arr[Fin[n_boxes], Fin[n_lam], Fin[n_ch], T_out],
):
    """Contract multipoles into paired ``+d`` and ``-d`` radial harmonic rings."""
    for b in c_pos.dom:
        for j in c_pos.dom[b]:
            for c in c_pos.dom[b, j]:
                ev = reduce_sum(
                    rad_even_val[j, r, c] * mpole[b, rad_even_col[r, c]]
                    for r in rad_even_val.dom[j]
                )
                od = reduce_sum(
                    rad_odd_val[j, r, c] * mpole[b, rad_odd_col[r, c]]
                    for r in rad_odd_val.dom[j]
                )
                c_pos[b, j, c], c_neg[b, j, c] = ev + od, ev - od
@kernel
def exp_m2e_azimuthal_kernel(
    c_ring: Arr[Fin[n_boxes], Fin[n_lam], Fin[n_ch], T_val],
    ring_of_mode: Arr[Fin[n_exp], Fin[n_lam]],
    ch_re_idx: Arr[Fin[n_ch_re], Fin[n_ch]], ch_im_idx: Arr[Fin[n_ch_im], Fin[n_ch]],
    az_re: Arr[Fin[n_ch_re], Fin[n_exp], T_mat],
    az_im: Arr[Fin[n_ch_im], Fin[n_exp], T_mat],
    w_re: Arr[Fin[n_boxes], Fin[n_exp], T_out],
    w_im: Arr[Fin[n_boxes], Fin[n_exp], T_out],
):
    """Transform radial rings into half-circle directional exponential modes."""
    for b in w_re.dom:
        for mu in w_re.dom[b]:
            j = ring_of_mode[mu]
            w_re[b, mu] = reduce_sum(
                az_re[e, mu] * c_ring[b, j, ch_re_idx[e]] for e in ch_re_idx.dom
            )
            w_im[b, mu] = reduce_sum(
                az_im[o, mu] * c_ring[b, j, ch_im_idx[o]] for o in ch_im_idx.dom
            )
@kernel
def exp_e2e_csr_kernel(
    w_re: Arr[Fin[n_src_boxes], Fin[n_exp], T_val],
    w_im: Arr[Fin[n_src_boxes], Fin[n_exp], T_val],
    phi_re: Arr[Fin[n_cids], Fin[n_exp], T_mat],
    phi_im: Arr[Fin[n_cids], Fin[n_exp], T_mat],
    pair_sbox: Arr[Fin[n_tgt_boxes], pairs, Fin[n_src_boxes]],
    pair_cid: Arr[Fin[n_tgt_boxes], pairs, Fin[n_cids]],
    v_re: Arr[Fin[n_tgt_boxes], Fin[n_exp], T_out],
    v_im: Arr[Fin[n_tgt_boxes], Fin[n_exp], T_out],
):
    """Coalesced diagonal complex FMA E2E shift & accumulate across CSR cousins."""
    for t in v_re.dom:
        for mu in v_re.dom[t]:
            acc = scratch(Fin[2], dtype=T_out)
            acc[0], acc[1] = 0.0, 0.0
            for j in pair_sbox.dom[t]:
                s, c = pair_sbox[t, j], pair_cid[t, j]
                wr, wi = w_re[s, mu], w_im[s, mu]
                pr, pi = phi_re[c, mu], phi_im[c, mu]
                acc[0] += pr * wr - pi * wi
                acc[1] += pr * wi + pi * wr
            v_re[t, mu], v_im[t, mu] = acc[0], acc[1]
@kernel
def exp_e2e_fp16_csr_kernel(
    w_re_bits: Arr[Fin[n_src_boxes], Fin[n_exp], np.uint16],
    w_im_bits: Arr[Fin[n_src_boxes], Fin[n_exp], np.uint16],
    w_re_scales: Arr[Fin[n_src_boxes], np.float32],
    w_im_scales: Arr[Fin[n_src_boxes], np.float32],
    phi_re: Arr[Fin[n_cids], Fin[n_exp], np.float32],
    phi_im: Arr[Fin[n_cids], Fin[n_exp], np.float32],
    pair_sbox: Arr[Fin[n_tgt_boxes], pairs, Fin[n_src_boxes]],
    pair_cid: Arr[Fin[n_tgt_boxes], pairs, Fin[n_cids]],
    v_re: Arr[Fin[n_tgt_boxes], Fin[n_exp], np.float32],
    v_im: Arr[Fin[n_tgt_boxes], Fin[n_exp], np.float32],
):
    """Diagonal E2E unpacking per-box IEEE-754 binary16 with FP32 accum."""
    for t in v_re.dom:
        for mu in v_re.dom[t]:
            acc = scratch(Fin[2], dtype=np.float32)
            acc[0], acc[1] = np.float32(0.0), np.float32(0.0)
            for j in pair_sbox.dom[t]:
                s, c = pair_sbox[t, j], pair_cid[t, j]
                wr = _unpack_fp16_expr(w_re_bits[s, mu], w_re_scales[s])
                wi = _unpack_fp16_expr(w_im_bits[s, mu], w_im_scales[s])
                pr, pi = phi_re[c, mu], phi_im[c, mu]
                acc[0] += pr * wr - pi * wi
                acc[1] += pr * wi + pi * wr
            v_re[t, mu], v_im[t, mu] = acc[0], acc[1]
@kernel
def exp_e2l_azimuthal_kernel(
    v_re: Arr[Fin[n_boxes], Fin[n_exp], T_val],
    v_im: Arr[Fin[n_boxes], Fin[n_exp], T_val],
    ring_mode_idx: Arr[Fin[n_lam], ring_modes, Fin[n_exp]],
    az_adj: Arr[Fin[n_exp], Fin[n_ch], T_mat],
    ch_is_imag: Arr[Fin[n_ch], np.int32],
    d_ring: Arr[Fin[n_boxes], Fin[n_lam], Fin[n_ch], T_out],
):
    """Adjoint azimuthal projection from directional exponentials to rings."""
    for b in d_ring.dom:
        for j in d_ring.dom[b]:
            for c in d_ring.dom[b, j]:
                if ch_is_imag[c] != 0:
                    d_ring[b, j, c] = reduce_sum(
                        az_adj[ring_mode_idx[j, r], c] * v_im[b, ring_mode_idx[j, r]]
                        for r in ring_mode_idx.dom[j]
                    )
                else:
                    d_ring[b, j, c] = reduce_sum(
                        az_adj[ring_mode_idx[j, r], c] * v_re[b, ring_mode_idx[j, r]]
                        for r in ring_mode_idx.dom[j]
                    )
@kernel
def exp_e2l_radial_kernel(
    d_pos: Arr[Fin[n_boxes], Fin[n_lam], Fin[n_ch], T_val],
    d_neg: Arr[Fin[n_boxes], Fin[n_lam], Fin[n_ch], T_val],
    rad_adj: Arr[Fin[n_lam], Fin[n_sh], T_mat],
    sh_to_ch: Arr[Fin[n_sh], Fin[n_ch]], sh_z_par: Arr[Fin[n_sh], T_mat],
    inv_box_ext: T_mat, loc_out: Arr[Fin[n_boxes], Fin[n_sh], T_out],
    *, accumulate: Const[bool] = False,
):
    """Contract paired ``+d`` and ``-d`` radial rings into local expansions."""
    for b in loc_out.dom:
        for sh in loc_out.dom[b]:
            c, sgn = sh_to_ch[sh], sh_z_par[sh]
            val = inv_box_ext * reduce_sum(
                rad_adj[j, sh] * (d_pos[b, j, c] + sgn * d_neg[b, j, c])
                for j in d_pos.dom[b]
            )
            if accumulate:
                loc_out[b, sh] += val
            else:
                loc_out[b, sh] = val

@kernel
def exp_l2p_volume_kernel(
    loc: Arr[Fin[n_src_boxes], Fin[n_sh], T_val],
    src_idx: Arr[Fin[n_boxes], Fin[n_src_boxes]],
    l2p_mat: Arr[Fin[n_q], Fin[n_sh], T_mat],
    box_gidx: Arr[Fin[n_boxes], Fin[n_q], Distinct[Fin[n_pts]]],
    pot: Arr[Fin[n_pts], T_out], *, accumulate: Const[bool] = False,
):
    """Evaluate real spherical-harmonic local expansions at leaf ``q^3`` nodes."""
    for b in src_idx.dom:
        for q in l2p_mat.dom:
            val = reduce_sum(
                l2p_mat[q, sh] * loc[src_idx[b], sh] for sh in l2p_mat.dom[q]
            )
            if accumulate:
                pot[box_gidx[b, q]] += val
            else:
                pot[box_gidx[b, q]] = val

def _acc(fn: Callable[..., Schedule], acc: bool) -> Callable[..., Schedule]:
    """Return a cached 3-arg schedule wrapper with fixed *accumulate* flag."""
    @lru_cache(maxsize=64)
    def _w(tf: str = "auto", wg: int = 1, owg: int = 1) -> Schedule:
        return fn(tf, wg, owg, accumulate=acc)
    return _w
_m = _sc._make_2d_sched
exp_p2m_volume_schedule = _m(exp_p2m_volume_kernel, "b", "sh")
exp_wigner_rotate_schedule = _m(
    exp_wigner_rotate_kernel, "b", "r", has_accumulate=True
)
exp_m2e_radial_schedule = _m(exp_m2e_radial_kernel, "b", "c", gpu_extra="j")
exp_m2e_azimuthal_schedule = _m(exp_m2e_azimuthal_kernel, "b", "mu")
exp_e2e_csr_schedule = _m(exp_e2e_csr_kernel, "t", "mu")
exp_e2e_fp16_csr_schedule = _m(exp_e2e_fp16_csr_kernel, "t", "mu")
exp_e2l_azimuthal_schedule = _m(exp_e2l_azimuthal_kernel, "b", "c", gpu_extra="j")
exp_e2l_radial_schedule = _m(exp_e2l_radial_kernel, "b", "sh", has_accumulate=True)
exp_l2p_volume_schedule = _m(exp_l2p_volume_kernel, "b", "q", has_accumulate=True)
_exp_m2m_apply_wh_acc_schedule = _acc(exp_m2m_apply_wh_schedule, True)
_exp_l2p_volume_overwrite_schedule = _acc(exp_l2p_volume_schedule, False)
_exp_wigner_rotate_overwrite_schedule = _acc(exp_wigner_rotate_schedule, False)
_exp_wigner_rotate_acc_schedule = _acc(exp_wigner_rotate_schedule, True)
_exp_e2l_radial_overwrite_schedule = _acc(exp_e2l_radial_schedule, False)
_exp_e2l_radial_acc_schedule = _acc(exp_e2l_radial_schedule, True)
_exp_list34_csr_overwrite_schedule = _acc(exp_list34_csr_schedule, False)
_exp_list34_csr_acc_schedule = _acc(exp_list34_csr_schedule, True)
def _run_e2e_csr(
    queue: Any, w_re: Any, w_im: Any, phi_re: Any, phi_im: Any, starts_dev: Any,
    sbox_dev: Any, cid_dev: Any, v_re: Any, v_im: Any, *, use_fp16_storage: bool,
    transform: str, allocator: Any, wait_for: Sequence[Any] | None = None,
) -> Any:
    """Execute diagonal E2E CSR shift-and-accumulate in FP64, FP32, or FP16."""
    cl, (nt, ne) = _require_pyopencl()[0], (int(v_re.shape[0]), int(v_re.shape[1]))
    if not (nt and ne):
        return cl.enqueue_marker(queue, wait_for=list(wait_for or ()))
    if int(sbox_dev.size) == 0:
        v_re.fill(0, queue=queue)
        v_im.fill(0, queue=queue)
        return cl.enqueue_marker(
            queue, wait_for=collect_events(wait_for, v_re, v_im) or None)
    args: dict[str, Any] = {
        "phi_re": phi_re, "phi_im": phi_im, "v_re": v_re, "v_im": v_im,
        "pair_sbox": Rows(sbox_dev, offsets=starts_dev),
        "pair_cid": Rows(cid_dev, offsets=starts_dev)}
    if use_fp16_storage:
        from volumential._runtime.precision import per_box_rescale_device as _pbr
        f32 = np.dtype(np.float32)
        kw = {"transform": transform, "wait_for": wait_for, "allocator": allocator}
        wr32 = w_re if w_re.dtype == f32 else w_re.astype(f32, queue=queue)
        wi32 = w_im if w_im.dtype == f32 else w_im.astype(f32, queue=queue)
        wr_b, wr_s, er = _pbr(queue, wr32, **kw)
        wi_b, wi_s, ei = _pbr(queue, wi32, **kw)
        args.update(
            w_re_bits=wr_b, w_im_bits=wi_b, w_re_scales=wr_s, w_im_scales=wi_s)
        sched, spec, wf = exp_e2e_fp16_csr_schedule, (), [er, ei]
    else:
        args.update(w_re=w_re, w_im=w_im)
        sched, wf = exp_e2e_csr_schedule, wait_for
        spec = (("T_val", np.dtype(w_re.dtype)), ("T_mat", np.dtype(phi_re.dtype)),
                ("T_out", np.dtype(v_re.dtype)))
    return _launch_2d(sched, queue, transform, ne, nt, spec, args, wait_for=wf)
