# SPDX-License-Identifier: MIT
# pyright: reportInvalidTypeForm=false, reportGeneralTypeIssues=false
"""Shared symbolic dimensions, polymorphic dtypes, and FP16 unpacking helper."""

from __future__ import annotations

from typing import Any

import numpy as np
from loopty import DType, Ragged, Real, dims, let
from loopty.math import bit_and, exp2, rshift, where


# Symbolic dimensions and polymorphic floating dtypes
(
    n_pts,
    n_boxes,
    n_src_boxes,
    n_tgt_boxes,
    n_out_boxes,
    n_parents,
    n_children,
    n_orth,
    n_slabs,
    n_merge_k,
    n_q,
    n_modes,
    n_f_slots,
    k_sparse,
    k_par_l2l,
    n_lam,
    n_m,
    n_ch_p,
    n_jm,
    n_p_even,
    n_p_odd,
    n_rad,
    n_rmax,
    n_exp,
    n_cids,
    n_quad,
    n_rank,
    n_cases,
    n_in_dim,
    n_out_dim,
    n_sec_ev,
    n_sec_od,
    n_ch_pm,
) = dims(
    "n_pts n_boxes n_src_boxes n_tgt_boxes n_out_boxes n_parents n_children "
    "n_orth n_slabs n_merge_k n_q n_modes n_f_slots k_sparse k_par_l2l n_lam "
    "n_m n_ch_p n_jm n_p_even n_p_odd n_rad n_rmax n_exp n_cids n_quad "
    "n_rank n_cases n_in_dim n_out_dim n_sec_ev n_sec_od n_ch_pm"
)

pairs = Ragged("pairs")

T_val = DType("T_val", default=Real, kind="floating")
T_mat = DType("T_mat", default=Real, kind="floating")
T_out = DType("T_out", default=Real, kind="floating")


def _unpack_fp16_expr(bits: Any, scale: Any) -> Any:
    """Pure Loopty tracing helper unpacking IEEE-754 binary16 ``uint16`` with
    scale."""
    sign = rshift(bits, np.uint16(15))
    exp_u = let(bit_and(rshift(bits, np.uint16(10)), np.uint16(31)))
    mant_u = bit_and(bits, np.uint16(1023))
    mag = where(
        exp_u > np.uint16(0),
        (np.float32(1.0) + mant_u * np.float32(1.0 / 1024.0))
        * exp2(exp_u - np.float32(15.0)),
        mant_u * np.float32(1.0 / 16777216.0),
    )
    signed_s = where(sign != np.uint16(0), np.float32(0.0) - scale, scale)
    return mag * signed_s
