# SPDX-License-Identifier: MIT
# pyright: reportInvalidTypeForm=false, reportGeneralTypeIssues=false
# pyright: reportInvalidTypeArguments=false
"""Verified Loopty @kernels, schedules, and launch helpers for 3D ExpM2L."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import loopty as lt
import numpy as np
from loopty import Arr, Const, Distinct, Fin, Rows, kernel, reduce_sum, scratch

from volumential._runtime.device import collect_events
from volumential.fmm.taylor_m2l import kernels as _tk
from volumential.fmm.taylor_m2l.engine import _schedules as _es
from volumential.fmm.taylor_m2l.kernels import (
    _common as _tc,
    _launch as _ln,
    _schedules as _sc,
)


_COMPILED_CACHE, _is_cl_array = _ln._COMPILED_CACHE, _ln._is_cl_array
_require_pyopencl, _launch_2d = _ln._require_pyopencl, _ln.launch_2d
T_mat, T_out, T_val, _unpack_fp16_expr = (
    _tk.T_mat, _tk.T_out, _tk.T_val, _tk._unpack_fp16_expr
)
_TK_SHARED = frozenset((
    "k_par_l2l", "pairs", "n_boxes", "n_cases", "n_children", "n_cids",
    "n_exp", "n_in_dim", "n_lam", "n_merge_k", "n_out_boxes", "n_out_dim",
    "n_parents", "n_pts", "n_q", "n_slabs", "n_src_boxes", "n_tgt_boxes",
))
_TK_ALIAS = {
    f"exp_{b}_{s}": f"taylor_{b}_{s}" for b in (
        "e2e_merge", "e2e_split_y", "e2e_split_z", "list34_csr",
        "l2l_apply_wh", "m2m_apply_wh", "octant_wh_backward", "octant_wh_forward",
    ) for s in ("kernel", "schedule")
}
# Materialize the 8 shared TaylorM2L @kernels & schedules in module globals
# so ``vars(em_kernels)`` exposes all 17 ExpM2L @kernels to audit gates.
globals().update({k: getattr(_tk, v) for k, v in _TK_ALIAS.items()})
n_sh, n_ch, n_ch_re, n_ch_im, k_rad_e, k_rad_o = lt.dims(
    "n_sh n_ch n_ch_re n_ch_im k_rad_e k_rad_o"
)
ring_modes = lt.Ragged("ring_modes")
_NB, _NQ, _NP = Fin[_tc.n_boxes], Fin[_tc.n_q], Fin[_tc.n_pts]
_NO, _NS, _NT = Fin[_tc.n_out_boxes], Fin[_tc.n_src_boxes], Fin[_tc.n_tgt_boxes]
_NL, _NE, _NC = Fin[_tc.n_lam], Fin[_tc.n_exp], Fin[_tc.n_cids]
_SH, _CH, _CR, _CI = Fin[n_sh], Fin[n_ch], Fin[n_ch_re], Fin[n_ch_im]
_KE, _KO = Fin[k_rad_e], Fin[k_rad_o]


def _emit_e2e(
    v_re: Any, v_im: Any, pair_sbox: Any, pair_cid: Any, phi_re: Any, phi_im: Any,
    w_re: Any, w_im: Any, w_rs: Any = None, w_is: Any = None, *, fp16: bool = False,
) -> None:
    dt, z = (np.float32, np.float32(0.0)) if fp16 else (T_out, 0.0)
    for t in v_re.dom:
        for mu in v_re.dom[t]:
            acc = scratch(Fin[2], dtype=dt)
            acc[0], acc[1] = z, z
            for j in pair_sbox.dom[t]:
                s, c = pair_sbox[t, j], pair_cid[t, j]
                wr = _unpack_fp16_expr(w_re[s, mu], w_rs[s]) if fp16 else w_re[s, mu]
                wi = _unpack_fp16_expr(w_im[s, mu], w_is[s]) if fp16 else w_im[s, mu]
                pr, pi = phi_re[c, mu], phi_im[c, mu]
                acc[0] += pr * wr - pi * wi
                acc[1] += pr * wi + pi * wr
            v_re[t, mu], v_im[t, mu] = acc[0], acc[1]


@kernel
def exp_p2m_volume_kernel(
    src_weights: Arr[_NP, T_val], box_gidx: Arr[_NB, _NQ, _NP],
    p2m_mat: Arr[_SH, _NQ, T_mat], dst_idx: Arr[_NB, Distinct[_NO]],
    mpole: Arr[_NO, _SH, T_out],
):
    """Form real spherical-harmonic multipoles from leaf ``q^3`` weights."""
    for b in box_gidx.dom:
        for sh in p2m_mat.dom:
            mpole[dst_idx[b], sh] = reduce_sum(
                p2m_mat[sh, q] * src_weights[box_gidx[b, q]] for q in p2m_mat.dom[sh]
            )


@kernel
def exp_wigner_rotate_kernel(
    inp: Arr[_NB, _SH, T_val], w_val: Arr[_CH, _SH, T_mat],
    w_col: Arr[_CH, _SH, _SH], out: Arr[_NB, _SH, T_out],
    *, accumulate: Const[bool] = False,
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
    mpole: Arr[_NB, _SH, T_val],
    rad_even_val: Arr[_NL, _KE, _CH, T_mat], rad_even_col: Arr[_KE, _CH, _SH],
    rad_odd_val: Arr[_NL, _KO, _CH, T_mat], rad_odd_col: Arr[_KO, _CH, _SH],
    c_pos: Arr[_NB, _NL, _CH, T_out], c_neg: Arr[_NB, _NL, _CH, T_out],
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
    c_ring: Arr[_NB, _NL, _CH, T_val], ring_of_mode: Arr[_NE, _NL],
    ch_re_idx: Arr[_CR, _CH], ch_im_idx: Arr[_CI, _CH],
    az_re: Arr[_CR, _NE, T_mat], az_im: Arr[_CI, _NE, T_mat],
    w_re: Arr[_NB, _NE, T_out], w_im: Arr[_NB, _NE, T_out],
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
    w_re: Arr[_NS, _NE, T_val], w_im: Arr[_NS, _NE, T_val],
    phi_re: Arr[_NC, _NE, T_mat], phi_im: Arr[_NC, _NE, T_mat],
    pair_sbox: Arr[_NT, _tc.pairs, _NS], pair_cid: Arr[_NT, _tc.pairs, _NC],
    v_re: Arr[_NT, _NE, T_out], v_im: Arr[_NT, _NE, T_out],
):
    """Coalesced diagonal complex FMA E2E shift & accumulate across CSR cousins."""
    _emit_e2e(v_re, v_im, pair_sbox, pair_cid, phi_re, phi_im, w_re, w_im)


@kernel
def exp_e2e_fp16_csr_kernel(
    w_re_bits: Arr[_NS, _NE, np.uint16], w_im_bits: Arr[_NS, _NE, np.uint16],
    w_re_scales: Arr[_NS, np.float32], w_im_scales: Arr[_NS, np.float32],
    phi_re: Arr[_NC, _NE, np.float32], phi_im: Arr[_NC, _NE, np.float32],
    pair_sbox: Arr[_NT, _tc.pairs, _NS], pair_cid: Arr[_NT, _tc.pairs, _NC],
    v_re: Arr[_NT, _NE, np.float32], v_im: Arr[_NT, _NE, np.float32],
):
    """Diagonal E2E unpacking per-box IEEE-754 binary16 with FP32 accum."""
    _emit_e2e(
        v_re, v_im, pair_sbox, pair_cid, phi_re, phi_im,
        w_re_bits, w_im_bits, w_re_scales, w_im_scales, fp16=True,
    )


@kernel
def exp_e2l_azimuthal_kernel(
    v_re: Arr[_NB, _NE, T_val], v_im: Arr[_NB, _NE, T_val],
    ring_mode_idx: Arr[_NL, ring_modes, _NE], az_adj: Arr[_NE, _CH, T_mat],
    ch_is_imag: Arr[_CH, np.int32], d_ring: Arr[_NB, _NL, _CH, T_out],
):
    """Adjoint azimuthal projection from directional exponentials to rings."""
    for b in d_ring.dom:
        for j in d_ring.dom[b]:
            for c in d_ring.dom[b, j]:
                if ch_is_imag[c] != 0:
                    d_ring[b, j, c] = reduce_sum(
                        az_adj[ring_mode_idx[j, r], c]
                        * v_im[b, ring_mode_idx[j, r]]
                        for r in ring_mode_idx.dom[j]
                    )
                else:
                    d_ring[b, j, c] = reduce_sum(
                        az_adj[ring_mode_idx[j, r], c]
                        * v_re[b, ring_mode_idx[j, r]]
                        for r in ring_mode_idx.dom[j]
                    )


@kernel
def exp_e2l_radial_kernel(
    d_pos: Arr[_NB, _NL, _CH, T_val], d_neg: Arr[_NB, _NL, _CH, T_val],
    rad_adj: Arr[_NL, _SH, T_mat], sh_to_ch: Arr[_SH, _CH],
    sh_z_par: Arr[_SH, T_mat], inv_box_ext: T_mat, loc_out: Arr[_NB, _SH, T_out],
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
    loc: Arr[_NS, _SH, T_val], src_idx: Arr[_NB, _NS],
    l2p_mat: Arr[_NQ, _SH, T_mat], box_gidx: Arr[_NB, _NQ, Distinct[_NP]],
    pot: Arr[_NP, T_out], *, accumulate: Const[bool] = False,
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
_exp_m2m_apply_wh_acc_schedule = _es._m2m_acc_sched
_exp_list34_csr_overwrite_schedule = _es._list34_ow_sched
_exp_list34_csr_acc_schedule = _es._list34_acc_sched
_exp_l2p_volume_overwrite_schedule = _es._bind_acc(exp_l2p_volume_schedule, False)
_exp_wigner_rotate_overwrite_schedule = _es._bind_acc(
    exp_wigner_rotate_schedule, False
)
_exp_wigner_rotate_acc_schedule = _es._bind_acc(exp_wigner_rotate_schedule, True)
_exp_e2l_radial_overwrite_schedule = _es._bind_acc(exp_e2l_radial_schedule, False)
_exp_e2l_radial_acc_schedule = _es._bind_acc(exp_e2l_radial_schedule, True)


def _run_e2e_csr(
    queue: Any, w_re: Any, w_im: Any, phi_re: Any, phi_im: Any, starts_dev: Any,
    sbox_dev: Any, cid_dev: Any, v_re: Any, v_im: Any, *, use_fp16_storage: bool,
    transform: str, allocator: Any, wait_for: Sequence[Any] | None = None,
) -> Any:
    cl, (nt, ne) = _require_pyopencl()[0], (int(v_re.shape[0]), int(v_re.shape[1]))
    if not (nt and ne):
        return cl.enqueue_marker(queue, wait_for=list(wait_for or ()))
    if int(sbox_dev.size) == 0:
        v_re.fill(0, queue=queue)
        v_im.fill(0, queue=queue)
        return cl.enqueue_marker(
            queue, wait_for=collect_events(wait_for, v_re, v_im) or None
        )
    args: dict[str, Any] = {
        "phi_re": phi_re, "phi_im": phi_im, "v_re": v_re, "v_im": v_im,
        "pair_sbox": Rows(sbox_dev, offsets=starts_dev),
        "pair_cid": Rows(cid_dev, offsets=starts_dev),
    }
    if use_fp16_storage:
        from volumential._runtime.precision import per_box_rescale_device as _pbr

        f32 = np.dtype(np.float32)
        kw = {"transform": transform, "wait_for": wait_for, "allocator": allocator}
        wr32 = w_re if w_re.dtype == f32 else w_re.astype(f32, queue=queue)
        wi32 = w_im if w_im.dtype == f32 else w_im.astype(f32, queue=queue)
        wr_b, wr_s, er = _pbr(queue, wr32, **kw)
        wi_b, wi_s, ei = _pbr(queue, wi32, **kw)
        args.update(
            w_re_bits=wr_b, w_im_bits=wi_b, w_re_scales=wr_s, w_im_scales=wi_s
        )
        sched, spec, wf = exp_e2e_fp16_csr_schedule, (), [er, ei]
    else:
        args.update(w_re=w_re, w_im=w_im)
        sched, wf = exp_e2e_csr_schedule, wait_for
        spec = (
            ("T_val", np.dtype(w_re.dtype)), ("T_mat", np.dtype(phi_re.dtype)),
            ("T_out", np.dtype(v_re.dtype)),
        )
    return _launch_2d(sched, queue, transform, ne, nt, spec, args, wait_for=wf)


def __getattr__(name: str) -> Any:
    """Resolve shared TaylorM2L dims and re-exported kernels/schedules."""
    if name in _TK_SHARED:
        return getattr(_tk, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


_ALL_SET = frozenset((
    "_COMPILED_CACHE", "T_mat", "T_out", "T_val", "_is_cl_array", "_launch_2d",
    "_require_pyopencl", "_unpack_fp16_expr", *_TK_SHARED, "k_rad_e", "k_rad_o",
    "n_ch", "n_ch_im", "n_ch_re", "n_sh", "ring_modes", *_TK_ALIAS,
    *(f"exp_{b}_{s}" for b in (
        "e2e_csr", "e2e_fp16_csr", "e2l_azimuthal", "e2l_radial", "l2p_volume",
        "m2e_azimuthal", "m2e_radial", "p2m_volume", "wigner_rotate",
    ) for s in ("kernel", "schedule")),
))
__all__ = [n for n in sorted(_ALL_SET) if n]
