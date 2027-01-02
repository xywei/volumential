# SPDX-License-Identifier: MIT
# pyright: reportInvalidTypeForm=false, reportInvalidTypeArguments=false
"""3D adaptive FMM Walsh--Hadamard octant M2M and L2L Loopty kernels."""

from __future__ import annotations

from loopty import Arr, Fin, kernel, let, reduce_sum, scratch

from volumential.fmm._adaptive_fmm_kernels import _common as _c


_F, _T, _sh = Fin, _c._T_af, Fin[_c._n_sh_af]
_AWh8, _AXor8 = Arr[_F[8], _F[8], _T], Arr[_F[8], _F[8], _F[8]]
_APar, _ASh2 = Arr[_sh, _F[8]], Arr[_sh, _sh, _T]


@kernel
def fmm3d_m2m_level_kernel(
    par_boxes: _c._AactBD,
    child_boxes: Arr[Fin[_c._n_act_af], Fin[8], Fin[_c._n_boxes_af]],
    child_mask: Arr[Fin[_c._n_act_af], Fin[8], _c._T_af],
    wh8: _AWh8, xor8: _AXor8, parities: _APar, t_m2m: _ASh2,
    mp_in: _c._AbSh, mp_out: _c._AbSh,
):
    """3D Walsh--Hadamard 8-child butterfly ``M2M`` for one tree level."""
    for bi in par_boxes.dom:
        b, sh_dom = let(par_boxes[bi]), parities.dom
        m_hat = scratch((Fin[8], sh_dom), dtype=_c._T_af)
        for s0 in Fin.loop(8):
            for nu0 in sh_dom:
                m_hat[s0, nu0] = 0.0
        for q in Fin.loop(8):
            cm_w, c_box = let(child_mask[bi, q]), let(child_boxes[bi, q])
            for s in Fin.loop(8):
                w = let(cm_w * wh8[s, q])
                for nu in sh_dom:
                    m_hat[s, nu] += w * mp_in[c_box, nu]
        for mu in sh_dom:
            p_mu = let(parities[mu])
            mp_out[b, mu] += reduce_sum(
                t_m2m[mu, nu1] * m_hat[xor8[p_mu, parities[nu1]], nu1]
                for nu1 in sh_dom
            )


@kernel
def fmm3d_l2l_level_kernel(
    par_boxes: Arr[Fin[_c._n_act_af], Fin[_c._n_boxes_af]],
    wh8: _AWh8, xor8: _AXor8, parities: _APar, t_m2m: _ASh2, loc_in: _c._AbSh,
    child_loc_out: Arr[Fin[_c._n_act_af], Fin[8], Fin[_c._n_sh_af], _c._T_af],
):
    """3D Walsh--Hadamard 8-child butterfly ``L2L`` transpose for one level."""
    for bi in par_boxes.dom:
        b, sh_dom = let(par_boxes[bi]), parities.dom
        l_hat = scratch((Fin[8], sh_dom), dtype=_c._T_af)
        for s0 in Fin.loop(8):
            for nu0 in sh_dom:
                l_hat[s0, nu0] = 0.0
        for mu in sh_dom:
            pv, p_mu = let(loc_in[b, mu]), let(parities[mu])
            for nu in sh_dom:
                l_hat[let(xor8[p_mu, parities[nu]]), nu] += pv * t_m2m[mu, nu]
        for q in Fin.loop(8):
            for nu1 in sh_dom:
                child_loc_out[bi, q, nu1] = reduce_sum(
                    wh8[s1, q] * l_hat[s1, nu1] for s1 in Fin.loop(8)
                )
