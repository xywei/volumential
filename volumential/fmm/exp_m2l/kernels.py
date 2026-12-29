# SPDX-License-Identifier: MIT
"""Verified Loopty @kernels, schedules, and launch helpers for 3D ExpM2L."""

from __future__ import annotations

import sys
import weakref
from collections.abc import Callable, Sequence
from functools import lru_cache
from typing import TYPE_CHECKING, Any

import numpy as np
from loopty import (
    Arr,
    Const,
    Distinct,
    DType,
    Fin,
    Ragged,
    Real,
    Rows,
    Schedule,
    dims,
    kernel,
    let,
    reduce_sum,
    scratch,
)
from loopty.math import bit_and, exp2, rshift, where

from volumential._runtime.device import collect_events, inner_opencl_context
from volumential._runtime.schedule import (
    parallel_2d,
    select_2d_schedule,
    specialize_schedule,
)


if TYPE_CHECKING:
    import pyopencl as cl
    import pyopencl.array


def _is_cl_array(obj: Any) -> bool:
    """Return ``True`` if *obj* is a ``pyopencl`` array without importing it."""
    cla_mod = sys.modules.get("pyopencl.array")
    if cla_mod is None:
        return False
    arr_cls = getattr(cla_mod, "Array", None)
    return arr_cls is not None and isinstance(obj, arr_cls)


def _require_pyopencl() -> tuple[Any, Any]:
    """Lazily import ``pyopencl`` and ``pyopencl.array`` for ExpM2L OpenCL."""
    try:
        import pyopencl as cl_mod
        import pyopencl.array as cla_mod
    except ImportError as exc:
        raise ImportError(
            "Install volumential[gpu] for OpenCL ExpM2L support "
            "(optional dependency 'pyopencl' is not installed)."
        ) from exc
    return cl_mod, cla_mod


T_val = DType("T_val", default=Real, kind="inexact")
T_mat = DType("T_mat", default=Real, kind="inexact")
T_out = DType("T_out", default=Real, kind="inexact")

(
    n_boxes,
    n_src_boxes,
    n_tgt_boxes,
    n_out_boxes,
    n_parents,
    n_children,
    n_pts,
    n_q,
    n_sh,
    n_ch,
    n_ch_re,
    n_ch_im,
    n_lam,
    k_rad_e,
    k_rad_o,
    k_par_l2l,
    n_exp,
    n_cids,
    n_slabs,
    n_merge_k,
    n_in_dim,
    n_out_dim,
    n_cases,
) = dims(
    "n_boxes n_src_boxes n_tgt_boxes n_out_boxes n_parents n_children n_pts "
    "n_q n_sh n_ch n_ch_re n_ch_im n_lam k_rad_e k_rad_o k_par_l2l n_exp n_cids "
    "n_slabs n_merge_k n_in_dim n_out_dim n_cases"
)

pairs = Ragged("pairs")
ring_modes = Ragged("ring_modes")


def _unpack_fp16_expr(bits: Any, scale: Any) -> Any:
    """Pure Loopty helper unpacking IEEE-754 binary16 ``uint16`` with scale."""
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
                p2m_mat[sh, q] * src_weights[box_gidx[b, q]] for q in p2m_mat.dom[sh]
            )


@kernel
def exp_octant_wh_forward_kernel(
    mpole_child: Arr[Fin[n_src_boxes], Fin[n_sh], T_val],
    child_ids: Arr[Fin[n_parents], Fin[8], Fin[n_src_boxes]],
    child_valid: Arr[Fin[n_parents], Fin[8], T_mat],
    wh_signs: Arr[Fin[8], Fin[8], T_mat],
    wh_buf: Arr[Fin[n_parents], Fin[8], Fin[n_sh], T_out],
):
    """Apply 8-point 3D Walsh--Hadamard butterfly across child multipoles."""
    for p in wh_buf.dom:
        for k in wh_buf.dom[p]:
            for mu in wh_buf.dom[p, k]:
                wh_buf[p, k, mu] = reduce_sum(
                    (wh_signs[k, c] * child_valid[p, c])
                    * mpole_child[child_ids[p, c], mu]
                    for c in child_ids.dom[p]
                )


@kernel
def exp_m2m_apply_wh_kernel(
    wh_buf: Arr[Fin[n_parents], Fin[8], Fin[n_sh], T_val],
    t_m2m: Arr[Fin[n_sh], Fin[n_sh], T_mat],
    par_xor: Arr[Fin[n_sh], Fin[n_sh], Fin[8]],
    dst_parent: Arr[Fin[n_parents], Distinct[Fin[n_out_boxes]]],
    mpole_parent: Arr[Fin[n_out_boxes], Fin[n_sh], T_out],
    *,
    accumulate: Const[bool] = False,
):
    """Apply canonical ``(+,+,+)`` M2M matrix to Walsh--Hadamard child modes."""
    for p in wh_buf.dom:
        for nu in t_m2m.dom[0]:
            val = reduce_sum(
                t_m2m[mu, nu] * wh_buf[p, par_xor[mu, nu], mu] for mu in t_m2m.dom
            )
            if accumulate:
                mpole_parent[dst_parent[p], nu] += val
            else:
                mpole_parent[dst_parent[p], nu] = val


@kernel
def exp_l2l_apply_wh_kernel(
    loc_parent: Arr[Fin[n_src_boxes], Fin[n_sh], T_val],
    src_parent: Arr[Fin[n_parents], Fin[n_src_boxes]],
    t_l2l_val: Arr[Fin[8], Fin[k_par_l2l], Fin[n_sh], T_mat],
    t_l2l_row: Arr[Fin[8], Fin[k_par_l2l], Fin[n_sh], Fin[n_sh]],
    wh_loc: Arr[Fin[n_parents], Fin[8], Fin[n_sh], T_out],
):
    """Project parent local expansions into 8 octant Walsh--Hadamard sectors."""
    for p in wh_loc.dom:
        for k in wh_loc.dom[p]:
            for mu in wh_loc.dom[p, k]:
                wh_loc[p, k, mu] = reduce_sum(
                    t_l2l_val[k, r, mu]
                    * loc_parent[src_parent[p], t_l2l_row[k, r, mu]]
                    for r in t_l2l_val.dom[k]
                )


@kernel
def exp_octant_wh_backward_kernel(
    wh_loc: Arr[Fin[n_parents], Fin[8], Fin[n_sh], T_val],
    wh_signs: Arr[Fin[8], Fin[8], T_mat],
    child_parent_idx: Arr[Fin[n_children], Fin[n_parents]],
    child_oct: Arr[Fin[n_children], Fin[8]],
    child_dst: Arr[Fin[n_children], Distinct[Fin[n_out_boxes]]],
    loc_child: Arr[Fin[n_out_boxes], Fin[n_sh], T_out],
):
    """Reconstruct child local expansions via inverse 8-point Walsh--Hadamard
    transform.
    """
    for i in child_dst.dom:
        for mu in loc_child.dom[0]:
            p = child_parent_idx[i]
            c = child_oct[i]
            loc_child[child_dst[i], mu] += reduce_sum(
                wh_signs[k, c] * wh_loc[p, k, mu] for k in wh_signs.dom
            )


@kernel
def exp_wigner_rotate_kernel(
    inp: Arr[Fin[n_boxes], Fin[n_sh], T_val],
    w_val: Arr[Fin[n_ch], Fin[n_sh], T_mat],
    w_col: Arr[Fin[n_ch], Fin[n_sh], Fin[n_sh]],
    out: Arr[Fin[n_boxes], Fin[n_sh], T_out],
    *,
    accumulate: Const[bool] = False,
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
                c_pos[b, j, c] = ev + od
                c_neg[b, j, c] = ev - od


@kernel
def exp_m2e_azimuthal_kernel(
    c_ring: Arr[Fin[n_boxes], Fin[n_lam], Fin[n_ch], T_val],
    ring_of_mode: Arr[Fin[n_exp], Fin[n_lam]],
    ch_re_idx: Arr[Fin[n_ch_re], Fin[n_ch]],
    ch_im_idx: Arr[Fin[n_ch_im], Fin[n_ch]],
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
            acc[0] = 0.0
            acc[1] = 0.0
            for j in pair_sbox.dom[t]:
                s = pair_sbox[t, j]
                c = pair_cid[t, j]
                wr = w_re[s, mu]
                wi = w_im[s, mu]
                pr = phi_re[c, mu]
                pi = phi_im[c, mu]
                acc[0] += pr * wr - pi * wi
                acc[1] += pr * wi + pi * wr
            v_re[t, mu] = acc[0]
            v_im[t, mu] = acc[1]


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
            acc[0] = np.float32(0.0)
            acc[1] = np.float32(0.0)
            for j in pair_sbox.dom[t]:
                s = pair_sbox[t, j]
                c = pair_cid[t, j]
                wr = _unpack_fp16_expr(w_re_bits[s, mu], w_re_scales[s])
                wi = _unpack_fp16_expr(w_im_bits[s, mu], w_im_scales[s])
                pr = phi_re[c, mu]
                pi = phi_im[c, mu]
                acc[0] += pr * wr - pi * wi
                acc[1] += pr * wi + pi * wr
            v_re[t, mu] = acc[0]
            v_im[t, mu] = acc[1]


@kernel
def exp_e2e_merge_kernel(
    w_re: Arr[Fin[n_src_boxes], Fin[n_exp], T_val],
    w_im: Arr[Fin[n_src_boxes], Fin[n_exp], T_val],
    slab_children: Arr[Fin[n_slabs], Fin[n_merge_k], Fin[n_src_boxes]],
    slab_valid: Arr[Fin[n_slabs], Fin[n_merge_k], T_mat],
    sh_re: Arr[Fin[n_merge_k], Fin[n_exp], T_mat],
    sh_im: Arr[Fin[n_merge_k], Fin[n_exp], T_mat],
    u_re: Arr[Fin[n_slabs], Fin[n_exp], T_out],
    u_im: Arr[Fin[n_slabs], Fin[n_exp], T_out],
):
    """Merge 2 or 4 child exponential arrays into parent-slab representations."""
    for sl in u_re.dom:
        for mu in u_re.dom[sl]:
            acc = scratch(Fin[2], dtype=T_out)
            acc[0] = 0.0
            acc[1] = 0.0
            for c in slab_children.dom[sl]:
                sc = slab_children[sl, c]
                val = slab_valid[sl, c]
                wr = val * w_re[sc, mu]
                wi = val * w_im[sc, mu]
                pr = sh_re[c, mu]
                pi = sh_im[c, mu]
                acc[0] += pr * wr - pi * wi
                acc[1] += pr * wi + pi * wr
            u_re[sl, mu] = acc[0]
            u_im[sl, mu] = acc[1]


@kernel
def exp_e2e_split_z_kernel(
    q_re: Arr[Fin[n_slabs], Fin[n_exp], T_val],
    q_im: Arr[Fin[n_slabs], Fin[n_exp], T_val],
    tgt_slab0: Arr[Fin[n_tgt_boxes], Fin[n_slabs]],
    tgt_slab1: Arr[Fin[n_tgt_boxes], Fin[n_slabs]],
    tgt_has1: Arr[Fin[n_tgt_boxes], T_mat],
    tgt_use_decay0: Arr[Fin[n_tgt_boxes], np.int32],
    tgt_xy_id: Arr[Fin[n_tgt_boxes], Fin[4]],
    decay_one: Arr[Fin[n_exp], T_mat],
    xy_re: Arr[Fin[4], Fin[n_exp], T_mat],
    xy_im: Arr[Fin[4], Fin[n_exp], T_mat],
    v_re: Arr[Fin[n_tgt_boxes], Fin[n_exp], T_out],
    v_im: Arr[Fin[n_tgt_boxes], Fin[n_exp], T_out],
):
    """Distribute shifted ``±z`` parent slabs back to child target boxes."""
    for t in v_re.dom:
        for mu in v_re.dom[t]:
            s0 = tgt_slab0[t]
            s1 = tgt_slab1[t]
            h1 = tgt_has1[t]
            d0 = where(tgt_use_decay0[t] != 0, decay_one[mu], 1.0)
            ar = d0 * q_re[s0, mu] + h1 * q_re[s1, mu]
            ai = d0 * q_im[s0, mu] + h1 * q_im[s1, mu]
            xy = tgt_xy_id[t]
            pr = xy_re[xy, mu]
            pi = xy_im[xy, mu]
            v_re[t, mu] = pr * ar - pi * ai
            v_im[t, mu] = pr * ai + pi * ar


@kernel
def exp_e2e_split_y_kernel(
    q_re: Arr[Fin[n_slabs], Fin[n_exp], T_val],
    q_im: Arr[Fin[n_slabs], Fin[n_exp], T_val],
    tgt_slab: Arr[Fin[n_tgt_boxes], Fin[n_slabs]],
    tgt_x_id: Arr[Fin[n_tgt_boxes], Fin[2]],
    x_re: Arr[Fin[2], Fin[n_exp], T_mat],
    x_im: Arr[Fin[2], Fin[n_exp], T_mat],
    v_re: Arr[Fin[n_tgt_boxes], Fin[n_exp], T_out],
    v_im: Arr[Fin[n_tgt_boxes], Fin[n_exp], T_out],
):
    """Distribute shifted ``±y`` 1D-merged slabs back to child target boxes."""
    for t in v_re.dom:
        for mu in v_re.dom[t]:
            sl = tgt_slab[t]
            xi = tgt_x_id[t]
            ar = q_re[sl, mu]
            ai = q_im[sl, mu]
            pr = x_re[xi, mu]
            pi = x_im[xi, mu]
            v_re[t, mu] = pr * ar - pi * ai
            v_im[t, mu] = pr * ai + pi * ar


@kernel
def exp_e2l_azimuthal_kernel(
    v_re: Arr[Fin[n_boxes], Fin[n_exp], T_val],
    v_im: Arr[Fin[n_boxes], Fin[n_exp], T_val],
    ring_mode_idx: Arr[Fin[n_lam], ring_modes, Fin[n_exp]],
    az_adj: Arr[Fin[n_exp], Fin[n_ch], T_mat],
    ch_is_imag: Arr[Fin[n_ch], np.int32],
    d_ring: Arr[Fin[n_boxes], Fin[n_lam], Fin[n_ch], T_out],
):
    """Adjoint azimuthal projection from directional exponentials to radial rings."""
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
    sh_to_ch: Arr[Fin[n_sh], Fin[n_ch]],
    sh_z_par: Arr[Fin[n_sh], T_mat],
    inv_box_ext: T_mat,
    loc_out: Arr[Fin[n_boxes], Fin[n_sh], T_out],
    *,
    accumulate: Const[bool] = False,
):
    """Contract paired ``+d`` and ``-d`` radial rings into local expansions."""
    for b in loc_out.dom:
        for sh in loc_out.dom[b]:
            c = sh_to_ch[sh]
            sgn = sh_z_par[sh]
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
    pot: Arr[Fin[n_pts], T_out],
    *,
    accumulate: Const[bool] = False,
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


@kernel
def exp_list34_csr_kernel(
    x_src: Arr[Fin[n_src_boxes], Fin[n_in_dim], T_val],
    case_mats: Arr[Fin[n_cases], Fin[n_out_dim], Fin[n_in_dim], T_mat],
    pair_sbox: Arr[Fin[n_tgt_boxes], pairs, Fin[n_src_boxes]],
    pair_case: Arr[Fin[n_tgt_boxes], pairs, Fin[n_cases]],
    pair_scale: Arr[Fin[n_tgt_boxes], pairs, T_mat],
    dst_idx: Arr[Fin[n_tgt_boxes], Distinct[Fin[n_out_boxes]]],
    y_out: Arr[Fin[n_out_boxes], Fin[n_out_dim], T_out],
    *,
    accumulate: Const[bool] = False,
):
    """Apply canonical 2:1 adaptive List-3 M2P or List-4 P2L CSR operators."""
    for t in pair_sbox.dom:
        for r in y_out.dom[0]:
            val = reduce_sum(
                pair_scale[t, j]
                * case_mats[pair_case[t, j], r, c]
                * x_src[pair_sbox[t, j], c]
                for j in pair_sbox.dom[t]
                for c in x_src.dom[0]
            )
            if accumulate:
                y_out[dst_idx[t], r] += val
            else:
                y_out[dst_idx[t], r] = val


# }}}


# {{{ Checked Loopty CPU/GPU schedule builders


@lru_cache(maxsize=64)
def exp_p2m_volume_schedule(
    transform_kind: str = "auto", wg_size: int = 1, outer_wg_size: int = 1
) -> Schedule:
    """Return checked OpenCL schedule for ``exp_p2m_volume_kernel``."""
    return parallel_2d(
        exp_p2m_volume_kernel,
        exp_p2m_volume_kernel.loops.b,
        exp_p2m_volume_kernel.loops.sh,
        transform_kind,
        wg_size,
        outer_wg_size,
    )


@lru_cache(maxsize=64)
def exp_octant_wh_forward_schedule(
    transform_kind: str = "auto", wg_size: int = 1, outer_wg_size: int = 1
) -> Schedule:
    """Return checked OpenCL schedule for ``exp_octant_wh_forward_kernel``."""
    return parallel_2d(
        exp_octant_wh_forward_kernel,
        exp_octant_wh_forward_kernel.loops.p,
        exp_octant_wh_forward_kernel.loops.mu,
        transform_kind,
        wg_size,
        outer_wg_size,
        extra_group_loop=(
            exp_octant_wh_forward_kernel.loops.k if transform_kind == "gpu" else None
        ),
    )


@lru_cache(maxsize=64)
def exp_m2m_apply_wh_schedule(
    transform_kind: str = "auto",
    wg_size: int = 1,
    outer_wg_size: int = 1,
    *,
    accumulate: bool = False,
) -> Schedule:
    """Return checked OpenCL schedule for ``exp_m2m_apply_wh_kernel``."""
    sched = parallel_2d(
        exp_m2m_apply_wh_kernel,
        exp_m2m_apply_wh_kernel.loops.p,
        exp_m2m_apply_wh_kernel.loops.nu,
        transform_kind,
        wg_size,
        outer_wg_size,
    )
    return sched.specialize(accumulate=bool(accumulate))


@lru_cache(maxsize=64)
def exp_l2l_apply_wh_schedule(
    transform_kind: str = "auto", wg_size: int = 1, outer_wg_size: int = 1
) -> Schedule:
    """Return checked OpenCL schedule for ``exp_l2l_apply_wh_kernel``."""
    return parallel_2d(
        exp_l2l_apply_wh_kernel,
        exp_l2l_apply_wh_kernel.loops.p,
        exp_l2l_apply_wh_kernel.loops.mu,
        transform_kind,
        wg_size,
        outer_wg_size,
        extra_group_loop=(
            exp_l2l_apply_wh_kernel.loops.k if transform_kind == "gpu" else None
        ),
    )


@lru_cache(maxsize=64)
def exp_octant_wh_backward_schedule(
    transform_kind: str = "auto", wg_size: int = 1, outer_wg_size: int = 1
) -> Schedule:
    """Return checked OpenCL schedule for ``exp_octant_wh_backward_kernel``."""
    return parallel_2d(
        exp_octant_wh_backward_kernel,
        exp_octant_wh_backward_kernel.loops.i,
        exp_octant_wh_backward_kernel.loops.mu,
        transform_kind,
        wg_size,
        outer_wg_size,
    )


@lru_cache(maxsize=64)
def exp_wigner_rotate_schedule(
    transform_kind: str = "auto",
    wg_size: int = 1,
    outer_wg_size: int = 1,
    *,
    accumulate: bool = False,
) -> Schedule:
    """Return checked OpenCL schedule for ``exp_wigner_rotate_kernel``."""
    sched = parallel_2d(
        exp_wigner_rotate_kernel,
        exp_wigner_rotate_kernel.loops.b,
        exp_wigner_rotate_kernel.loops.r,
        transform_kind,
        wg_size,
        outer_wg_size,
    )
    return sched.specialize(accumulate=bool(accumulate))


@lru_cache(maxsize=64)
def exp_m2e_radial_schedule(
    transform_kind: str = "auto", wg_size: int = 1, outer_wg_size: int = 1
) -> Schedule:
    """Return checked OpenCL schedule for ``exp_m2e_radial_kernel``."""
    return parallel_2d(
        exp_m2e_radial_kernel,
        exp_m2e_radial_kernel.loops.b,
        exp_m2e_radial_kernel.loops.c,
        transform_kind,
        wg_size,
        outer_wg_size,
        extra_group_loop=(
            exp_m2e_radial_kernel.loops.j if transform_kind == "gpu" else None
        ),
    )


@lru_cache(maxsize=64)
def exp_m2e_azimuthal_schedule(
    transform_kind: str = "auto", wg_size: int = 1, outer_wg_size: int = 1
) -> Schedule:
    """Return checked OpenCL schedule for ``exp_m2e_azimuthal_kernel``."""
    return parallel_2d(
        exp_m2e_azimuthal_kernel,
        exp_m2e_azimuthal_kernel.loops.b,
        exp_m2e_azimuthal_kernel.loops.mu,
        transform_kind,
        wg_size,
        outer_wg_size,
    )


@lru_cache(maxsize=64)
def exp_e2e_csr_schedule(
    transform_kind: str = "auto", wg_size: int = 1, outer_wg_size: int = 1
) -> Schedule:
    """Return checked OpenCL schedule for ``exp_e2e_csr_kernel``."""
    return parallel_2d(
        exp_e2e_csr_kernel,
        exp_e2e_csr_kernel.loops.t,
        exp_e2e_csr_kernel.loops.mu,
        transform_kind,
        wg_size,
        outer_wg_size,
    )


@lru_cache(maxsize=64)
def exp_e2e_fp16_csr_schedule(
    transform_kind: str = "auto", wg_size: int = 1, outer_wg_size: int = 1
) -> Schedule:
    """Return checked OpenCL schedule for ``exp_e2e_fp16_csr_kernel``."""
    return parallel_2d(
        exp_e2e_fp16_csr_kernel,
        exp_e2e_fp16_csr_kernel.loops.t,
        exp_e2e_fp16_csr_kernel.loops.mu,
        transform_kind,
        wg_size,
        outer_wg_size,
    )


@lru_cache(maxsize=64)
def exp_e2e_merge_schedule(
    transform_kind: str = "auto", wg_size: int = 1, outer_wg_size: int = 1
) -> Schedule:
    """Return checked OpenCL schedule for ``exp_e2e_merge_kernel``."""
    return parallel_2d(
        exp_e2e_merge_kernel,
        exp_e2e_merge_kernel.loops.sl,
        exp_e2e_merge_kernel.loops.mu,
        transform_kind,
        wg_size,
        outer_wg_size,
    )


@lru_cache(maxsize=64)
def exp_e2e_split_z_schedule(
    transform_kind: str = "auto", wg_size: int = 1, outer_wg_size: int = 1
) -> Schedule:
    """Return checked OpenCL schedule for ``exp_e2e_split_z_kernel``."""
    return parallel_2d(
        exp_e2e_split_z_kernel,
        exp_e2e_split_z_kernel.loops.t,
        exp_e2e_split_z_kernel.loops.mu,
        transform_kind,
        wg_size,
        outer_wg_size,
    )


@lru_cache(maxsize=64)
def exp_e2e_split_y_schedule(
    transform_kind: str = "auto", wg_size: int = 1, outer_wg_size: int = 1
) -> Schedule:
    """Return checked OpenCL schedule for ``exp_e2e_split_y_kernel``."""
    return parallel_2d(
        exp_e2e_split_y_kernel,
        exp_e2e_split_y_kernel.loops.t,
        exp_e2e_split_y_kernel.loops.mu,
        transform_kind,
        wg_size,
        outer_wg_size,
    )


@lru_cache(maxsize=64)
def exp_e2l_azimuthal_schedule(
    transform_kind: str = "auto", wg_size: int = 1, outer_wg_size: int = 1
) -> Schedule:
    """Return checked OpenCL schedule for ``exp_e2l_azimuthal_kernel``."""
    return parallel_2d(
        exp_e2l_azimuthal_kernel,
        exp_e2l_azimuthal_kernel.loops.b,
        exp_e2l_azimuthal_kernel.loops.c,
        transform_kind,
        wg_size,
        outer_wg_size,
        extra_group_loop=(
            exp_e2l_azimuthal_kernel.loops.j if transform_kind == "gpu" else None
        ),
    )


@lru_cache(maxsize=64)
def exp_e2l_radial_schedule(
    transform_kind: str = "auto",
    wg_size: int = 1,
    outer_wg_size: int = 1,
    *,
    accumulate: bool = False,
) -> Schedule:
    """Return checked OpenCL schedule for ``exp_e2l_radial_kernel``."""
    sched = parallel_2d(
        exp_e2l_radial_kernel,
        exp_e2l_radial_kernel.loops.b,
        exp_e2l_radial_kernel.loops.sh,
        transform_kind,
        wg_size,
        outer_wg_size,
    )
    return sched.specialize(accumulate=bool(accumulate))


@lru_cache(maxsize=64)
def exp_l2p_volume_schedule(
    transform_kind: str = "auto",
    wg_size: int = 1,
    outer_wg_size: int = 1,
    *,
    accumulate: bool = False,
) -> Schedule:
    """Return checked OpenCL schedule for ``exp_l2p_volume_kernel``."""
    sched = parallel_2d(
        exp_l2p_volume_kernel,
        exp_l2p_volume_kernel.loops.b,
        exp_l2p_volume_kernel.loops.q,
        transform_kind,
        wg_size,
        outer_wg_size,
    )
    return sched.specialize(accumulate=bool(accumulate))


@lru_cache(maxsize=64)
def exp_list34_csr_schedule(
    transform_kind: str = "auto",
    wg_size: int = 1,
    outer_wg_size: int = 1,
    *,
    accumulate: bool = False,
) -> Schedule:
    """Return checked OpenCL schedule for ``exp_list34_csr_kernel``."""
    sched = parallel_2d(
        exp_list34_csr_kernel,
        exp_list34_csr_kernel.loops.t,
        exp_list34_csr_kernel.loops.r,
        transform_kind,
        wg_size,
        outer_wg_size,
    )
    return sched.specialize(accumulate=bool(accumulate))


# }}}


# {{{ Loopty kernel dispatch helpers


_COMPILED_CACHE: weakref.WeakKeyDictionary[
    cl.Context, dict[tuple[Any, ...], Any]
] = weakref.WeakKeyDictionary()


@lru_cache(maxsize=64)
def _exp_m2m_apply_wh_acc_schedule(
    transform_kind: str = "auto", wg_size: int = 1, outer_wg_size: int = 1
) -> Schedule:
    """Cached accumulate=True schedule for ``exp_m2m_apply_wh_kernel``."""
    return exp_m2m_apply_wh_schedule(
        transform_kind, wg_size, outer_wg_size, accumulate=True
    )


@lru_cache(maxsize=64)
def _exp_wigner_rotate_overwrite_schedule(
    transform_kind: str = "auto", wg_size: int = 1, outer_wg_size: int = 1
) -> Schedule:
    """Cached accumulate=False schedule for ``exp_wigner_rotate_kernel``."""
    return exp_wigner_rotate_schedule(
        transform_kind, wg_size, outer_wg_size, accumulate=False
    )


@lru_cache(maxsize=64)
def _exp_wigner_rotate_acc_schedule(
    transform_kind: str = "auto", wg_size: int = 1, outer_wg_size: int = 1
) -> Schedule:
    """Cached accumulate=True schedule for ``exp_wigner_rotate_kernel``."""
    return exp_wigner_rotate_schedule(
        transform_kind, wg_size, outer_wg_size, accumulate=True
    )


@lru_cache(maxsize=64)
def _exp_e2l_radial_overwrite_schedule(
    transform_kind: str = "auto", wg_size: int = 1, outer_wg_size: int = 1
) -> Schedule:
    """Cached accumulate=False schedule for ``exp_e2l_radial_kernel``."""
    return exp_e2l_radial_schedule(
        transform_kind, wg_size, outer_wg_size, accumulate=False
    )


@lru_cache(maxsize=64)
def _exp_e2l_radial_acc_schedule(
    transform_kind: str = "auto", wg_size: int = 1, outer_wg_size: int = 1
) -> Schedule:
    """Cached accumulate=True schedule for ``exp_e2l_radial_kernel``."""
    return exp_e2l_radial_schedule(
        transform_kind, wg_size, outer_wg_size, accumulate=True
    )


@lru_cache(maxsize=64)
def _exp_l2p_volume_overwrite_schedule(
    transform_kind: str = "auto", wg_size: int = 1, outer_wg_size: int = 1
) -> Schedule:
    """Cached accumulate=False schedule for ``exp_l2p_volume_kernel``."""
    return exp_l2p_volume_schedule(
        transform_kind, wg_size, outer_wg_size, accumulate=False
    )


@lru_cache(maxsize=64)
def _exp_list34_csr_overwrite_schedule(
    transform_kind: str = "auto", wg_size: int = 1, outer_wg_size: int = 1
) -> Schedule:
    """Cached accumulate=False schedule for ``exp_list34_csr_kernel``."""
    return exp_list34_csr_schedule(
        transform_kind, wg_size, outer_wg_size, accumulate=False
    )


@lru_cache(maxsize=64)
def _exp_list34_csr_acc_schedule(
    transform_kind: str = "auto", wg_size: int = 1, outer_wg_size: int = 1
) -> Schedule:
    """Cached accumulate=True schedule for ``exp_list34_csr_kernel``."""
    return exp_list34_csr_schedule(
        transform_kind, wg_size, outer_wg_size, accumulate=True
    )


def _launch_2d(
    sched_fn: Callable[..., Schedule],
    queue: cl.CommandQueue,
    transform: str,
    inner_extent: int,
    outer_extent: int,
    spec_items: Sequence[tuple[str, Any]],
    args: dict[str, Any],
    *,
    wait_for: Sequence[cl.Event] | None = None,
) -> cl.Event:
    """Select, specialize, cache-compile, and launch a 2D Loopty kernel."""
    dev_arrays: list[Any] = []
    static_idx_names: list[str] = []
    for k, v in args.items():
        if _is_cl_array(v):
            dev_arrays.append(v)
            if v.dtype.kind in ("i", "u") and k not in (
                "w_re_bits",
                "w_im_bits",
                "tgt_use_decay0",
                "ch_is_imag",
            ):
                static_idx_names.append(k)
        elif isinstance(v, Rows):
            static_idx_names.append(k)
            if _is_cl_array(v.values):
                dev_arrays.append(v.values)
            if _is_cl_array(v.offsets):
                dev_arrays.append(v.offsets)

    once_key = tuple(static_idx_names)
    sched = select_2d_schedule(
        sched_fn, queue, transform, int(inner_extent), int(outer_extent)
    )
    if spec_items:
        sched = specialize_schedule(sched, *spec_items)

    ctx = queue.context
    ctx_cache = _COMPILED_CACHE.get(ctx)
    if ctx_cache is None:
        ctx_cache = {}
        _COMPILED_CACHE[ctx] = ctx_cache
    comp_key = (sched, once_key)
    compiled = ctx_cache.get(comp_key)
    if compiled is None:
        base_comp = sched.compiled(inner_opencl_context(ctx))
        compiled = base_comp.checking_once(*once_key) if once_key else base_comp
        ctx_cache[comp_key] = compiled

    evts = collect_events(wait_for, *dev_arrays)
    evt = compiled.launch(queue, wait_for=evts or None, auto_events=True, **args)
    return evt


def _run_e2e_csr(
    queue: cl.CommandQueue,
    w_re: pyopencl.array.Array,
    w_im: pyopencl.array.Array,
    phi_re: pyopencl.array.Array,
    phi_im: pyopencl.array.Array,
    starts_dev: pyopencl.array.Array,
    sbox_dev: pyopencl.array.Array,
    cid_dev: pyopencl.array.Array,
    v_re: pyopencl.array.Array,
    v_im: pyopencl.array.Array,
    *,
    use_fp16_storage: bool,
    transform: str,
    allocator: Any,
    wait_for: Sequence[cl.Event] | None = None,
) -> cl.Event:
    """Execute diagonal E2E CSR shift-and-accumulate in FP64, FP32, or FP16-mixed."""
    cl, _ = _require_pyopencl()
    n_tgt, n_exp_val = int(v_re.shape[0]), int(v_re.shape[1])
    if n_tgt == 0 or n_exp_val == 0:
        return cl.enqueue_marker(queue, wait_for=list(wait_for or ()))
    n_pairs_val = int(sbox_dev.size)
    if n_pairs_val == 0:
        v_re.fill(0, queue=queue)
        v_im.fill(0, queue=queue)
        return cl.enqueue_marker(
            queue,
            wait_for=collect_events(wait_for, v_re, v_im) or None,
        )

    if use_fp16_storage:
        from volumential._runtime.precision import per_box_rescale_device

        w_re_f32 = (
            w_re
            if w_re.dtype == np.dtype(np.float32)
            else w_re.astype(np.float32, queue=queue)
        )
        w_im_f32 = (
            w_im
            if w_im.dtype == np.dtype(np.float32)
            else w_im.astype(np.float32, queue=queue)
        )
        wr_bits, wr_sc, ev_r = per_box_rescale_device(
            queue,
            w_re_f32,
            transform=transform,
            wait_for=wait_for,
            allocator=allocator,
        )
        wi_bits, wi_sc, ev_i = per_box_rescale_device(
            queue,
            w_im_f32,
            transform=transform,
            wait_for=wait_for,
            allocator=allocator,
        )
        evt = _launch_2d(
            exp_e2e_fp16_csr_schedule,
            queue,
            transform,
            n_exp_val,
            n_tgt,
            (),
            {
                "w_re_bits": wr_bits,
                "w_im_bits": wi_bits,
                "w_re_scales": wr_sc,
                "w_im_scales": wi_sc,
                "phi_re": phi_re,
                "phi_im": phi_im,
                "pair_sbox": Rows(sbox_dev, offsets=starts_dev),
                "pair_cid": Rows(cid_dev, offsets=starts_dev),
                "v_re": v_re,
                "v_im": v_im,
            },
            wait_for=[ev_r, ev_i],
        )
        del wr_bits, wi_bits, wr_sc, wi_sc
        return evt

    dt = np.dtype(w_re.dtype)
    return _launch_2d(
        exp_e2e_csr_schedule,
        queue,
        transform,
        n_exp_val,
        n_tgt,
        (
            ("T_val", dt),
            ("T_mat", np.dtype(phi_re.dtype)),
            ("T_out", np.dtype(v_re.dtype)),
        ),
        {
            "w_re": w_re,
            "w_im": w_im,
            "phi_re": phi_re,
            "phi_im": phi_im,
            "pair_sbox": Rows(sbox_dev, offsets=starts_dev),
            "pair_cid": Rows(cid_dev, offsets=starts_dev),
            "v_re": v_re,
            "v_im": v_im,
        },
        wait_for=wait_for,
    )
