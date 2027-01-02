# SPDX-License-Identifier: MIT
# pyright: reportInvalidTypeForm=false, reportInvalidTypeArguments=false
"""Shared Loopty symbolic dimensions, ragged axes, and compact array aliases."""

from __future__ import annotations

from loopty import Arr, Distinct, DType, Fin, Ragged, dims


#: Register-resident FP64 SIMD tile width (4 x float64 = 1 AVX2 YMM register).
P2P_TILE_WIDTH: int = 4

(
    _nd_cl, _n_tt_cl, _n_st_cl, _n_src_cl, _n_tgt_cl, _n_bx_cl, _n_lv_cl,
    _n_sh_cl, _n_ord1_cl, _n_m_cl, _n_lam_cl, _n_ch_cl, _n_ch_re_cl,
    _n_ch_im_cl, _n_ch_ev_cl, _n_ch_od_cl, _n_ke_cl, _n_ko_cl, _n_act_s_cl,
    _n_act_t_cl, _n_bt_cl, _n_cpos_cl, _n_cneg_cl, _n_exp_cl, _n_c_cl, _n_slot_cl,
) = dims(
    "nd_cl n_tt_cl n_st_cl n_src_cl n_tgt_cl n_bx_cl n_lv_cl "
    "n_sh_cl n_ord1_cl n_m_cl n_lam_cl n_ch_cl n_ch_re_cl "
    "n_ch_im_cl n_ch_ev_cl n_ch_od_cl n_ke_cl n_ko_cl n_act_s_cl "
    "n_act_t_cl n_bt_cl n_cpos_cl n_cneg_cl n_exp_cl n_c_cl n_slot_cl"
)
_l1_nbr_cl = Ragged("l1_nbr_cl")
_l2_nbr_cl = Ragged("l2_nbr_cl")
_leaf_pts_cl = Ragged("leaf_pts_cl")
_pos_nbr_cl = Ragged("pos_nbr_cl")
_neg_nbr_cl = Ragged("neg_nbr_cl")
_ring_m_cl = Ragged("ring_m_cl")
_w_row_cl = Ragged("w_row_cl")

_T_cl = _T = DType("T_cl")
_W = P2P_TILE_WIDTH
_A, _F = Arr, Fin

# Compact reusable array type aliases (zero runtime cost; keeps signatures <=85ch)
_Ftt, _Fst, _Fsrc, _Ftgt = _F[_n_tt_cl], _F[_n_st_cl], _F[_n_src_cl], _F[_n_tgt_cl]
_F_nd, _Fbx, _Flv, _Fsh = _F[_nd_cl], _F[_n_bx_cl], _F[_n_lv_cl], _F[_n_sh_cl]
_F_o1, _Fm, _Flam, _Fexp = _F[_n_ord1_cl], _F[_n_m_cl], _F[_n_lam_cl], _F[_n_exp_cl]
_Fbt, _Fas, _Fat = _F[_n_bt_cl], _F[_n_act_s_cl], _F[_n_act_t_cl]
_Fcp, _Fcn, _Fsl = _F[_n_cpos_cl], _F[_n_cneg_cl], _F[_n_slot_cl]
_Fcr, _Fci = _F[_n_ch_re_cl], _F[_n_ch_im_cl]
_Fev, _Fod = _F[_n_ch_ev_cl], _F[_n_ch_od_cl]
_Fke, _Fko = _F[_n_ke_cl], _F[_n_ko_cl]
_Fw = _F[_W]

_Att, _Ast, _As1 = _A[_Ftt, _Fw, _T], _A[_Fst, _Fw, _T], _A[_Fsrc, _T]
_Anbr = _A[_Ftt, _l1_nbr_cl, _Fst]
_Ad3, _At3 = _A[_F_nd, _F[3], _Fsrc, _T], _A[_F_nd, _F[3], _Fst, _Fw, _T]
_Ad4, _At4 = _A[_F_nd, _F[4], _Fsrc, _T], _A[_F_nd, _F[4], _Fst, _Fw, _T]
_Ad5, _At5 = _A[_F_nd, _F[5], _Fsrc, _T], _A[_F_nd, _F[5], _Fst, _Fw, _T]
_Ad6, _At6 = _A[_F_nd, _F[6], _Fsrc, _T], _A[_F_nd, _F[6], _Fst, _Fw, _T]
_Ad8, _At8 = _A[_F_nd, _F[8], _Fsrc, _T], _A[_F_nd, _F[8], _Fst, _Fw, _T]
_Ad9, _At9 = _A[_F_nd, _F[9], _Fsrc, _T], _A[_F_nd, _F[9], _Fst, _Fw, _T]
_Ao6 = _A[_F_nd, _F[6], _Ftt, _Fw, _T]
_Ao7 = _A[_F_nd, _F[7], _Ftt, _Fw, _T]
_Ao10 = _A[_F_nd, _F[10], _Ftt, _Fw, _T]
_Ao13 = _A[_F_nd, _F[13], _Ftt, _Fw, _T]

_Alv, _Alvp = _A[_Flv, _T], _A[_Flv, _leaf_pts_cl, _T]
_Alvq = _A[_Flv, _leaf_pts_cl, _Fsrc]
_Abx, _Atgt = _A[_Fbx, _T], _A[_Ftgt, _T]
_Ao1, _Ao12 = _A[_F_o1, _T], _A[_F_o1, _F_o1, _T]
_AlvO1 = _A[_Flv, _F_nd, _F_o1, _T]
_AbxO1, _AbxO1s = _A[_Fbx, _F_nd, _F_o1, _T], _A[_Fbx, _F_o1, _T]
_AbxM, _AbxM2 = _A[_Fbx, _F_nd, _Fm, _T], _A[_Fbx, _Fm, _Fm, _T]
_AslM2 = _A[_Fsl, _Fm, _Fm, _T]
_AatD = _A[_Fat, Distinct[_Fbx]]
_AbtSh, _AbtE = _A[_Fbt, _Fsh, _Fw, _T], _A[_Fbt, _Fw, _Fexp, _T]
_AndSE, _AndTE = _A[_F_nd, _Fas, _Fexp, _T], _A[_F_nd, _Fat, _Fexp, _T]
_As2E, _At2E = _A[_Fas, _F[2], _Fexp, _T], _A[_Fat, _F[2], _Fexp, _T]
_AbxSh, _Abx8Sh = _A[_Fbx, _F_nd, _Fsh, _T], _A[_Fbx, _F[8], _F_nd, _Fsh, _T]
_ASh2 = _A[_Fsh, _Fsh, _T]
_Aeo = _F[_n_ch_ev_cl + _n_ch_od_cl]
