# SPDX-License-Identifier: MIT
"""Shared Loopty symbolic dimensions, ragged axes, and dtype tokens."""

from __future__ import annotations

from loopty import DType, Ragged, dims


#: Register-resident FP64 SIMD tile width (4 x float64 = 1 AVX2 YMM register).
P2P_TILE_WIDTH: int = 4

(
    _nd_cl,
    _n_tt_cl,
    _n_st_cl,
    _n_src_cl,
    _n_tgt_cl,
    _n_bx_cl,
    _n_lv_cl,
    _n_sh_cl,
    _n_ord1_cl,
    _n_bn_cl,
    _n_m_cl,
    _n_lam_cl,
    _n_ch_cl,
    _n_ch_re_cl,
    _n_ch_im_cl,
    _n_ke_cl,
    _n_ko_cl,
    _n_act_s_cl,
    _n_act_t_cl,
    _n_bt_cl,
    _n_cpos_cl,
    _n_cneg_cl,
    _n_bw_cl,
    _n_exp_cl,
    _n_pr_cl,
    _n_c_cl,
) = dims(
    "nd_cl n_tt_cl n_st_cl n_src_cl n_tgt_cl n_bx_cl n_lv_cl "
    "n_sh_cl n_ord1_cl n_bn_cl n_m_cl n_lam_cl n_ch_cl "
    "n_ch_re_cl n_ch_im_cl n_ke_cl n_ko_cl n_act_s_cl n_act_t_cl n_bt_cl "
    "n_cpos_cl n_cneg_cl n_bw_cl n_exp_cl n_pr_cl n_c_cl"
)
_l1_nbr_cl = Ragged("l1_nbr_cl")
_l2_nbr_cl = Ragged("l2_nbr_cl")
_leaf_pts_cl = Ragged("leaf_pts_cl")
_chunk_pts_cl = Ragged("chunk_pts_cl")
_chunk_nbrs_cl = Ragged("chunk_nbrs_cl")
_pos_nbr_cl = Ragged("pos_nbr_cl")
_neg_nbr_cl = Ragged("neg_nbr_cl")
_ring_m_cl = Ragged("ring_m_cl")
_w_row_cl = Ragged("w_row_cl")
_T_cl = DType("T_cl")

_W = P2P_TILE_WIDTH
