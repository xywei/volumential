# SPDX-License-Identifier: MIT
"""High-throughput Loopty kernels for symmetric plane-wave, octant, and FP16 DMK ops.

Provides mathematically exact, device-resident ``loopty`` kernels and OpenCL
wrappers that accelerate the dominant 3D DMK solver bottlenecks without
changing any numerical approximation:

- **Even/odd real-split symmetric 3D plane-wave transforms**
  (:func:`dmk_sym_proxy2pw_3d`, :func:`dmk_sym_pw2proxy_3d`): exploits exact
  antisymmetry of proxy nodes (``x[P - 1 - p] = -x[p]``) and symmetric
  Fourier grids (``k[-m] = -k[m]``) to cut FLOPs by **4x** using pure real
  arithmetic, fused L1-prefolded 2-kernel passes on CPU, and coalesced
  3-stage real kernels on GPU.
- **Fused indexed FP16 pack+scatter** (:func:`scatter_pack_fp16_boxes`):
  replaces multi-kernel copy + unpack + absmax + quantize + dual-scatter
  sequences with a single fused kernel and zero intermediate allocations.
- **Tree-factored 3D octant transfers** (:func:`dmk_real_contract_axis`,
  :func:`dmk_gather_octants_3d`, :func:`dmk_scatter_octants_3d`,
  :func:`dmk_gather_octant_leaves_3d`, :func:`dmk_scatter_octant_leaves_3d`):
  factors 8-octant 3D parent/child and leaf/parent tensor contractions into
  three 1D sweeps (1.71x fewer FLOPs for Proxy2Parent/Parent2Child and
  3.0--3.5x fewer FLOPs for Leaf2Parent/Parent2Leaf) with fused octant I/O.
"""

from __future__ import annotations

from collections.abc import Sequence
from functools import lru_cache
from typing import TYPE_CHECKING, Any

import numpy as np
from loopty import (
    Arr,
    Const,
    Distinct,
    DType,
    Fin,
    Int,
    Nat,
    Real,
    Schedule,
    dims,
    kernel,
    let,
    reduce_max,
    reduce_sum,
    scratch,
)
from loopty.math import (
    abs as l_abs,
    bit_and,
    exp2,
    floor,
    imag,
    log2,
    real,
    rint,
    rshift,
    where,
)

from volumential._runtime.device import (
    attach_event,
    choose_gpu_2d_wg,
    collect_events,
    ensure_contiguous_device,
    resolve_transform_kind,
)
from volumential._runtime.schedule import parallel_1d, parallel_2d
from volumential._runtime.tensor_ops import (
    _launch_with_wg_fallback,
    contract_axis,
)


if TYPE_CHECKING:
    import pyopencl as cl
    import pyopencl.array as cla


def _require_pyopencl() -> tuple[Any, Any]:
    """Lazily import ``pyopencl`` and ``pyopencl.array`` for OpenCL DMK ops."""
    try:
        import pyopencl as cl_mod
        import pyopencl.array as cla_mod
    except ImportError as exc:
        raise ImportError(
            "Install volumential[gpu] for OpenCL support "
            "(optional dependency 'pyopencl' is not installed)."
        ) from exc
    return cl_mod, cla_mod


T_val = DType("T_val", default=Real, kind="inexact")
T_cplx = DType("T_cplx", default=Real, kind="inexact")
T_idx = DType("T_idx", default=Int, kind="integer")

nb, n_outer, n_inner, n_in, n_out = dims("nb n_outer n_inner n_in n_out")
n_p, n_pe, n_po, n_nh, n_full = dims("n_p n_pe n_po n_nh n_full")
n_sel, n_dst, n_src, n_ch, n_q, n_pts = dims("n_sel n_dst n_src n_ch n_q n_pts")
n_m, q_ord = dims("n_m q_ord")

#: L1 scratchpad cap (bytes) for fused CPU symmetric PW passes.
_CPU_SYM_PW_SCRATCH_CAP = 128 * 1024


# {{{ Pure IEEE-754 binary16 tracing helpers


def _decode_fp16_bits(bits: Any, scale: Any) -> Any:
    """Decode IEEE-754 binary16 ``uint16`` bits with per-box ``float32`` *scale*."""
    sign = rshift(bits, np.uint16(15))
    exp_u = bit_and(rshift(bits, np.uint16(10)), np.uint16(31))
    mant_u = bit_and(bits, np.uint16(1023))
    mag = where(
        exp_u > np.uint16(0),
        (np.float32(1.0) + mant_u * np.float32(1.0 / 1024.0))
        * exp2(exp_u - np.float32(15.0)),
        mant_u * np.float32(1.0 / 16777216.0),
    )
    signed_s = where(sign != np.uint16(0), np.float32(0.0) - scale, scale)
    return mag * signed_s


def _encode_fp16_bits_from_scratch(e_tmp: Any) -> Any:
    """Encode normalized ``e_tmp[0]`` using clamped exponent ``e_tmp[2]``."""
    v = e_tmp[0]
    av = l_abs(v)
    sign_f = where(v < np.float32(0.0), np.float32(32768.0), np.float32(0.0))
    is_norm = av >= np.float32(6.103515625e-5)
    av_safe = where(is_norm, av, np.float32(1.0))
    e_c = e_tmp[2]
    m_f = floor(
        (av_safe * exp2(np.float32(0.0) - e_c) - np.float32(1.0))
        * np.float32(1024.0)
        + np.float32(0.5)
    )
    norm_code = (e_c + np.float32(15.0)) * np.float32(1024.0) + m_f
    sub_code = floor(av * np.float32(16777216.0) + np.float32(0.5))
    return rint(sign_f + where(is_norm, norm_code, sub_code))


# }}}


# {{{ Symmetric 3D real-split Proxy2PW and PW2Proxy kernels


def build_symmetric_pw_real_mats(
    k_pos: np.ndarray,
    b_ell: float,
    proxy_nodes: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Build exact real even/odd 1D cosine/sine factor matrices for symmetric PW.

    Assumes ``proxy_nodes[P - 1 - p] == -proxy_nodes[p]`` and
    ``k_pos = [0, h, 2h, ..., M*h]`` (length ``n_nh``). When ``P`` is odd, the
    center row ``n_po = P // 2`` of cosine matrices is scaled by ``0.5`` so
    ``x[pe] + x[P - 1 - pe]`` requires zero branches; similarly column ``0``
    (``k = 0``) of the inverse cosine matrix is scaled by ``0.5`` for
    branchless ``in[M + m] + in[M - m]`` folding.

    Returns ``(c_fwd, s_fwd, c_fwd_t, s_fwd_t, c_inv_t, s_inv_t)`` in float64:
    - ``c_fwd`` ``(n_nh, n_pe)``: ``cos(k_m * y_pe)`` (last col * 0.5 if P odd)
    - ``s_fwd`` ``(n_nh, n_po)``: ``-sin(k_m * y_po)``
    - ``c_fwd_t`` ``(n_pe, n_nh)``: ``c_fwd.T``
    - ``s_fwd_t`` ``(n_po, n_nh)``: ``s_fwd.T``
    - ``c_inv_t`` ``(n_pe, n_nh)``: ``cos(k_m * y_pe)`` (col 0 * 0.5)
    - ``s_inv_t`` ``(n_pe, n_nh)``: ``+sin(k_m * y_pe)`` (col 0 = 0; odd tail 0)
    """
    n_p_val = int(proxy_nodes.size)
    n_po_val = n_p_val // 2
    n_pe_val = (n_p_val + 1) // 2
    y_pe = 0.5 * float(b_ell) * proxy_nodes[:n_pe_val]
    y_po = 0.5 * float(b_ell) * proxy_nodes[:n_po_val]
    phase_pe = np.outer(k_pos, y_pe)
    phase_po = np.outer(k_pos, y_po)

    c_fwd = np.cos(phase_pe).astype(np.float64, copy=True)
    if n_p_val % 2 == 1:
        c_fwd[:, n_po_val] *= 0.5
    s_fwd = (-np.sin(phase_po)).astype(np.float64, copy=True)

    c_fwd_t = np.ascontiguousarray(c_fwd.T)
    s_fwd_t = np.ascontiguousarray(s_fwd.T)

    # Inverse transform (exp(+i k x)) needs un-halved center proxy row
    # (only written once) and halved k=0 column for branchless full-axis fold.
    c_inv_t = np.ascontiguousarray(np.cos(phase_pe).T, dtype=np.float64)
    c_inv_t[:, 0] *= 0.5
    s_inv_t = np.ascontiguousarray(np.sin(phase_pe).T, dtype=np.float64)
    s_inv_t[:, 0] = 0.0
    if n_p_val % 2 == 1:
        s_inv_t[n_po_val, :] = 0.0

    # Also build un-halved halfspace inverse matrices:
    # Re(exp(+i k x) * (re + i im)) = cos(k x)*re - sin(k x)*im
    # Uses c_half_inv (n_nh, n_pe) = cos(k x) and s_half_inv (n_nh, n_pe) = -sin(k x)
    return (
        np.ascontiguousarray(c_fwd),
        np.ascontiguousarray(s_fwd),
        c_fwd_t,
        s_fwd_t,
        c_inv_t,
        s_inv_t,
    )


def build_symmetric_pw_half_inv_mats(
    k_pos: np.ndarray,
    b_ell: float,
    proxy_nodes: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Build un-halved real ``(n_nh, n_pe)`` cos/(-sin) halfspace PW2Proxy mats."""
    n_p_val = int(proxy_nodes.size)
    n_po_val = n_p_val // 2
    n_pe_val = (n_p_val + 1) // 2
    y_pe = 0.5 * float(b_ell) * proxy_nodes[:n_pe_val]
    phase_pe = np.outer(k_pos, y_pe)
    c_half = np.ascontiguousarray(np.cos(phase_pe), dtype=np.float64)
    s_half = np.ascontiguousarray(-np.sin(phase_pe), dtype=np.float64)
    if n_p_val % 2 == 1:
        s_half[:, n_po_val] = 0.0
    return c_half, s_half


@kernel
def p2pw_sym_ax21_fused_cpu_kernel(
    x: Arr[Fin[nb], Fin[n_p], Fin[n_p], Fin[n_p], T_val],
    c_mat_t: Arr[Fin[n_pe], Fin[n_nh], T_val],
    s_mat_t: Arr[Fin[n_po], Fin[n_nh], T_val],
    c_mat: Arr[Fin[n_nh], Fin[n_pe], T_val],
    s_mat: Arr[Fin[n_nh], Fin[n_po], T_val],
    out_re: Arr[Fin[nb], Fin[n_p], Fin[n_full], Fin[n_nh], T_val],
    out_im: Arr[Fin[nb], Fin[n_p], Fin[n_full], Fin[n_nh], T_val],
    *,
    n_p: Const[int] = 12,
    n_pe: Const[int] = 6,
    n_po: Const[int] = 6,
    n_nh: Const[int] = 10,
    n_full: Const[int] = 19,
):
    """Fused L1-prefolded axis-2 + axis-1 real-split symmetric 3D Proxy2PW (CPU)."""
    for b in x.dom:
        for i0 in x.dom[b]:
            t_re = scratch((n_p, n_nh), like=x)
            t_im = scratch((n_p, n_nh), like=x)
            for i1 in x.dom[b, i0]:
                for k2_z in c_mat_t.dom[0]:
                    t_re[i1, k2_z] = 0.0
                    t_im[i1, k2_z] = 0.0
                for pe in c_mat_t.dom:
                    xe = x[b, i0, i1, pe] + x[b, i0, i1, n_p - 1 - pe]
                    for k2 in c_mat_t.dom[pe]:
                        t_re[i1, k2] += xe * c_mat_t[pe, k2]
                for po in s_mat_t.dom:
                    xo = x[b, i0, i1, po] - x[b, i0, i1, n_p - 1 - po]
                    for k2_i in s_mat_t.dom[po]:
                        t_im[i1, k2_i] += xo * s_mat_t[po, k2_i]
            ev_re = scratch((n_pe, n_nh), like=x)
            ev_im = scratch((n_pe, n_nh), like=x)
            od_re = scratch((n_po, n_nh), like=x)
            od_im = scratch((n_po, n_nh), like=x)
            for pe1 in c_mat_t.dom:
                for k2_e in c_mat_t.dom[pe1]:
                    ev_re[pe1, k2_e] = t_re[pe1, k2_e] + t_re[n_p - 1 - pe1, k2_e]
                    ev_im[pe1, k2_e] = t_im[pe1, k2_e] + t_im[n_p - 1 - pe1, k2_e]
            for po1 in s_mat_t.dom:
                for k2_o in s_mat_t.dom[po1]:
                    od_re[po1, k2_o] = t_re[po1, k2_o] - t_re[n_p - 1 - po1, k2_o]
                    od_im[po1, k2_o] = t_im[po1, k2_o] - t_im[n_p - 1 - po1, k2_o]
            for m in c_mat.dom:
                ce_r = scratch((n_nh,), like=x)
                ce_i = scratch((n_nh,), like=x)
                so_r = scratch((n_nh,), like=x)
                so_i = scratch((n_nh,), like=x)
                for k2_0 in c_mat_t.dom[0]:
                    ce_r[k2_0] = 0.0
                    ce_i[k2_0] = 0.0
                    so_r[k2_0] = 0.0
                    so_i[k2_0] = 0.0
                for pe2 in c_mat.dom[m]:
                    cm = c_mat[m, pe2]
                    for k2_1 in c_mat_t.dom[0]:
                        ce_r[k2_1] += cm * ev_re[pe2, k2_1]
                        ce_i[k2_1] += cm * ev_im[pe2, k2_1]
                for po2 in s_mat.dom[m]:
                    sm = s_mat[m, po2]
                    for k2_2 in c_mat_t.dom[0]:
                        so_r[k2_2] += sm * od_re[po2, k2_2]
                        so_i[k2_2] += sm * od_im[po2, k2_2]
                for k2_3 in c_mat_t.dom[0]:
                    out_re[b, i0, n_nh - 1 + m, k2_3] = ce_r[k2_3] - so_i[k2_3]
                    out_im[b, i0, n_nh - 1 + m, k2_3] = ce_i[k2_3] + so_r[k2_3]
                    if m > 0:
                        out_re[b, i0, n_nh - 1 - m, k2_3] = ce_r[k2_3] + so_i[k2_3]
                        out_im[b, i0, n_nh - 1 - m, k2_3] = ce_i[k2_3] - so_r[k2_3]


@kernel
def p2pw_sym_ax0_prefold_cpu_kernel(
    in_re: Arr[Fin[nb], Fin[n_p], Fin[n_full], Fin[n_nh], T_val],
    in_im: Arr[Fin[nb], Fin[n_p], Fin[n_full], Fin[n_nh], T_val],
    c_mat: Arr[Fin[n_nh], Fin[n_pe], T_val],
    s_mat: Arr[Fin[n_nh], Fin[n_po], T_val],
    out_cplx: Arr[Fin[nb], Fin[n_full], Fin[n_full], Fin[n_nh], T_cplx],
    *,
    n_p: Const[int] = 12,
    n_pe: Const[int] = 6,
    n_po: Const[int] = 6,
    n_nh: Const[int] = 10,
    n_full: Const[int] = 19,
):
    """L1-prefolded axis-0 planar -> complex symmetric 3D Proxy2PW (CPU)."""
    for b in in_re.dom:
        for k1 in in_re.dom[b, 0]:
            ev_re = scratch((n_pe, n_nh), like=in_re)
            ev_im = scratch((n_pe, n_nh), like=in_re)
            od_re = scratch((n_po, n_nh), like=in_re)
            od_im = scratch((n_po, n_nh), like=in_re)
            for pe1 in c_mat.dom[0]:
                for k2_e in in_re.dom[b, 0, k1]:
                    ev_re[pe1, k2_e] = (
                        in_re[b, pe1, k1, k2_e] + in_re[b, n_p - 1 - pe1, k1, k2_e]
                    )
                    ev_im[pe1, k2_e] = (
                        in_im[b, pe1, k1, k2_e] + in_im[b, n_p - 1 - pe1, k1, k2_e]
                    )
            for po1 in s_mat.dom[0]:
                for k2_o in in_re.dom[b, 0, k1]:
                    od_re[po1, k2_o] = (
                        in_re[b, po1, k1, k2_o] - in_re[b, n_p - 1 - po1, k1, k2_o]
                    )
                    od_im[po1, k2_o] = (
                        in_im[b, po1, k1, k2_o] - in_im[b, n_p - 1 - po1, k1, k2_o]
                    )
            for m in c_mat.dom:
                ce_r = scratch((n_nh,), like=in_re)
                ce_i = scratch((n_nh,), like=in_re)
                so_r = scratch((n_nh,), like=in_re)
                so_i = scratch((n_nh,), like=in_re)
                for k2_0 in in_re.dom[b, 0, k1]:
                    ce_r[k2_0] = 0.0
                    ce_i[k2_0] = 0.0
                    so_r[k2_0] = 0.0
                    so_i[k2_0] = 0.0
                for pe in c_mat.dom[m]:
                    cm = c_mat[m, pe]
                    for k2_1 in in_re.dom[b, 0, k1]:
                        ce_r[k2_1] += cm * ev_re[pe, k2_1]
                        ce_i[k2_1] += cm * ev_im[pe, k2_1]
                for po in s_mat.dom[m]:
                    sm = s_mat[m, po]
                    for k2_2 in in_re.dom[b, 0, k1]:
                        so_r[k2_2] += sm * od_re[po, k2_2]
                        so_i[k2_2] += sm * od_im[po, k2_2]
                for k2_3 in in_re.dom[b, 0, k1]:
                    out_cplx[b, n_nh - 1 + m, k1, k2_3] = (
                        ce_r[k2_3] - so_i[k2_3]
                    ) + 1j * (ce_i[k2_3] + so_r[k2_3])
                    if m > 0:
                        out_cplx[b, n_nh - 1 - m, k1, k2_3] = (
                            ce_r[k2_3] + so_i[k2_3]
                        ) + 1j * (ce_i[k2_3] - so_r[k2_3])


@kernel
def pw2p_sym_ax0_prefold_cpu_kernel(
    in_cplx: Arr[Fin[nb], Fin[n_full], Fin[n_full], Fin[n_nh], T_cplx],
    c_inv_t: Arr[Fin[n_pe], Fin[n_nh], T_val],
    s_inv_t: Arr[Fin[n_pe], Fin[n_nh], T_val],
    out_re: Arr[Fin[nb], Fin[n_p], Fin[n_full], Fin[n_nh], T_val],
    out_im: Arr[Fin[nb], Fin[n_p], Fin[n_full], Fin[n_nh], T_val],
    *,
    n_p: Const[int] = 12,
    n_pe: Const[int] = 6,
    n_po: Const[int] = 6,
    n_nh: Const[int] = 10,
    n_full: Const[int] = 19,
):
    """L1-prefolded axis-0 complex -> planar symmetric 3D PW2Proxy (CPU)."""
    for b in in_cplx.dom:
        for k1 in in_cplx.dom[b, 0]:
            ev_re = scratch((n_nh, n_nh), like=out_re)
            ev_im = scratch((n_nh, n_nh), like=out_re)
            od_re = scratch((n_nh, n_nh), like=out_re)
            od_im = scratch((n_nh, n_nh), like=out_re)
            for m1 in c_inv_t.dom[0]:
                for k2_f in in_cplx.dom[b, 0, k1]:
                    vp = in_cplx[b, n_nh - 1 + m1, k1, k2_f]
                    vm = in_cplx[b, n_nh - 1 - m1, k1, k2_f]
                    ev_re[m1, k2_f] = real(vp) + real(vm)
                    ev_im[m1, k2_f] = imag(vp) + imag(vm)
                    od_re[m1, k2_f] = real(vp) - real(vm)
                    od_im[m1, k2_f] = imag(vp) - imag(vm)
            for pe in c_inv_t.dom:
                ce_r = scratch((n_nh,), like=out_re)
                ce_i = scratch((n_nh,), like=out_re)
                so_r = scratch((n_nh,), like=out_re)
                so_i = scratch((n_nh,), like=out_re)
                for k2_0 in in_cplx.dom[b, 0, k1]:
                    ce_r[k2_0] = 0.0
                    ce_i[k2_0] = 0.0
                    so_r[k2_0] = 0.0
                    so_i[k2_0] = 0.0
                for m in c_inv_t.dom[pe]:
                    cm = c_inv_t[pe, m]
                    sm = s_inv_t[pe, m]
                    for k2_1 in in_cplx.dom[b, 0, k1]:
                        ce_r[k2_1] += cm * ev_re[m, k2_1]
                        ce_i[k2_1] += cm * ev_im[m, k2_1]
                        so_r[k2_1] += sm * od_re[m, k2_1]
                        so_i[k2_1] += sm * od_im[m, k2_1]
                for k2_2 in in_cplx.dom[b, 0, k1]:
                    out_re[b, pe, k1, k2_2] = ce_r[k2_2] - so_i[k2_2]
                    out_im[b, pe, k1, k2_2] = ce_i[k2_2] + so_r[k2_2]
                    if pe < n_po:
                        out_re[b, n_p - 1 - pe, k1, k2_2] = ce_r[k2_2] + so_i[k2_2]
                        out_im[b, n_p - 1 - pe, k1, k2_2] = ce_i[k2_2] - so_r[k2_2]


@kernel
def pw2p_sym_ax12_fused_cpu_kernel(
    in_re: Arr[Fin[nb], Fin[n_p], Fin[n_full], Fin[n_nh], T_val],
    in_im: Arr[Fin[nb], Fin[n_p], Fin[n_full], Fin[n_nh], T_val],
    c_inv_t: Arr[Fin[n_pe], Fin[n_nh], T_val],
    s_inv_t: Arr[Fin[n_pe], Fin[n_nh], T_val],
    c_half: Arr[Fin[n_nh], Fin[n_pe], T_val],
    s_half: Arr[Fin[n_nh], Fin[n_pe], T_val],
    out_real: Arr[Fin[nb], Fin[n_p], Fin[n_p], Fin[n_p], T_val],
    *,
    n_p: Const[int] = 12,
    n_pe: Const[int] = 6,
    n_po: Const[int] = 6,
    n_nh: Const[int] = 10,
    n_full: Const[int] = 19,
    accumulate: Const[bool] = False,
):
    """Fused L1-prefolded axis-1 + axis-2 planar -> real 3D PW2Proxy (CPU)."""
    for b in in_re.dom:
        for i0 in in_re.dom[b]:
            ev_re = scratch((n_nh, n_nh), like=in_re)
            ev_im = scratch((n_nh, n_nh), like=in_re)
            od_re = scratch((n_nh, n_nh), like=in_re)
            od_im = scratch((n_nh, n_nh), like=in_re)
            for m1 in c_inv_t.dom[0]:
                for k2_f in c_half.dom:
                    ev_re[m1, k2_f] = (
                        in_re[b, i0, n_nh - 1 + m1, k2_f]
                        + in_re[b, i0, n_nh - 1 - m1, k2_f]
                    )
                    ev_im[m1, k2_f] = (
                        in_im[b, i0, n_nh - 1 + m1, k2_f]
                        + in_im[b, i0, n_nh - 1 - m1, k2_f]
                    )
                    od_re[m1, k2_f] = (
                        in_re[b, i0, n_nh - 1 + m1, k2_f]
                        - in_re[b, i0, n_nh - 1 - m1, k2_f]
                    )
                    od_im[m1, k2_f] = (
                        in_im[b, i0, n_nh - 1 + m1, k2_f]
                        - in_im[b, i0, n_nh - 1 - m1, k2_f]
                    )
            t_re = scratch((n_p, n_nh), like=in_re)
            t_im = scratch((n_p, n_nh), like=in_re)
            for pe1 in c_inv_t.dom:
                ce_r = scratch((n_nh,), like=in_re)
                ce_i = scratch((n_nh,), like=in_re)
                so_r = scratch((n_nh,), like=in_re)
                so_i = scratch((n_nh,), like=in_re)
                for k2_0 in c_half.dom:
                    ce_r[k2_0] = 0.0
                    ce_i[k2_0] = 0.0
                    so_r[k2_0] = 0.0
                    so_i[k2_0] = 0.0
                for m in c_inv_t.dom[pe1]:
                    cm = c_inv_t[pe1, m]
                    sm = s_inv_t[pe1, m]
                    for k2_1 in c_half.dom:
                        ce_r[k2_1] += cm * ev_re[m, k2_1]
                        ce_i[k2_1] += cm * ev_im[m, k2_1]
                        so_r[k2_1] += sm * od_re[m, k2_1]
                        so_i[k2_1] += sm * od_im[m, k2_1]
                for k2_2 in c_half.dom:
                    t_re[pe1, k2_2] = ce_r[k2_2] - so_i[k2_2]
                    t_im[pe1, k2_2] = ce_i[k2_2] + so_r[k2_2]
                    if pe1 < n_po:
                        t_re[n_p - 1 - pe1, k2_2] = ce_r[k2_2] + so_i[k2_2]
                        t_im[n_p - 1 - pe1, k2_2] = ce_i[k2_2] - so_r[k2_2]
            for i1 in out_real.dom[b, i0]:
                ce_2 = scratch((n_pe,), like=in_re)
                so_2 = scratch((n_pe,), like=in_re)
                for pe_z in c_half.dom[0]:
                    ce_2[pe_z] = 0.0
                    so_2[pe_z] = 0.0
                for m2 in c_half.dom:
                    vr = t_re[i1, m2]
                    vi = t_im[i1, m2]
                    for pe2 in c_half.dom[m2]:
                        ce_2[pe2] += vr * c_half[m2, pe2]
                        so_2[pe2] += vi * s_half[m2, pe2]
                for pe_w in c_half.dom[0]:
                    if accumulate:
                        out_real[b, i0, i1, pe_w] += ce_2[pe_w] + so_2[pe_w]
                    else:
                        out_real[b, i0, i1, pe_w] = ce_2[pe_w] + so_2[pe_w]
                    if pe_w < n_po:
                        if accumulate:
                            out_real[b, i0, i1, n_p - 1 - pe_w] += (
                                ce_2[pe_w] - so_2[pe_w]
                            )
                        else:
                            out_real[b, i0, i1, n_p - 1 - pe_w] = (
                                ce_2[pe_w] - so_2[pe_w]
                            )


# --- GPU coalesced 3-stage symmetric real-split kernels ---


@kernel
def p2pw_sym_real_half_kernel(
    x: Arr[Fin[nb], Fin[n_outer], Fin[n_p], T_val],
    c_mat_t: Arr[Fin[n_pe], Fin[n_nh], T_val],
    s_mat_t: Arr[Fin[n_po], Fin[n_nh], T_val],
    out_re: Arr[Fin[nb], Fin[n_outer], Fin[n_nh], T_val],
    out_im: Arr[Fin[nb], Fin[n_outer], Fin[n_nh], T_val],
    *,
    n_p: Const[int] = 12,
    n_pe: Const[int] = 6,
    n_po: Const[int] = 6,
):
    """Coalesced real -> planar halfspace 1D transform (GPU & fallback CPU)."""
    for b in out_re.dom:
        for o in out_re.dom[b]:
            for m in out_re.dom[b, o]:
                out_re[b, o, m] = reduce_sum(
                    c_mat_t[pe, m] * (x[b, o, pe] + x[b, o, n_p - 1 - pe])
                    for pe in c_mat_t.dom
                )
                out_im[b, o, m] = reduce_sum(
                    s_mat_t[po, m] * (x[b, o, po] - x[b, o, n_p - 1 - po])
                    for po in s_mat_t.dom
                )


@kernel
def p2pw_sym_planar_full_gpu_kernel(
    in_re: Arr[Fin[nb], Fin[n_outer], Fin[n_p], Fin[n_inner], T_val],
    in_im: Arr[Fin[nb], Fin[n_outer], Fin[n_p], Fin[n_inner], T_val],
    c_mat: Arr[Fin[n_nh], Fin[n_pe], T_val],
    s_mat: Arr[Fin[n_nh], Fin[n_po], T_val],
    out_re: Arr[Fin[nb], Fin[n_outer], Fin[n_full], Fin[n_inner], T_val],
    out_im: Arr[Fin[nb], Fin[n_outer], Fin[n_full], Fin[n_inner], T_val],
    *,
    n_p: Const[int] = 12,
    n_pe: Const[int] = 6,
    n_po: Const[int] = 6,
    n_nh: Const[int] = 10,
    n_full: Const[int] = 19,
):
    """Coalesced planar full-spectrum 1D symmetric Proxy2PW (GPU)."""
    for b in in_re.dom:
        for o in in_re.dom[b]:
            for m in c_mat.dom:
                for r in in_re.dom[b, o, 0]:
                    ce_r = let(
                        reduce_sum(
                            c_mat[m, pe]
                            * (in_re[b, o, pe, r] + in_re[b, o, n_p - 1 - pe, r])
                            for pe in c_mat.dom[m]
                        )
                    )
                    ce_i = let(
                        reduce_sum(
                            c_mat[m, pe]
                            * (in_im[b, o, pe, r] + in_im[b, o, n_p - 1 - pe, r])
                            for pe in c_mat.dom[m]
                        )
                    )
                    so_r = let(
                        reduce_sum(
                            s_mat[m, po]
                            * (in_re[b, o, po, r] - in_re[b, o, n_p - 1 - po, r])
                            for po in s_mat.dom[m]
                        )
                    )
                    so_i = let(
                        reduce_sum(
                            s_mat[m, po]
                            * (in_im[b, o, po, r] - in_im[b, o, n_p - 1 - po, r])
                            for po in s_mat.dom[m]
                        )
                    )
                    out_re[b, o, n_nh - 1 + m, r] = ce_r - so_i
                    out_im[b, o, n_nh - 1 + m, r] = ce_i + so_r
                    if m > 0:
                        out_re[b, o, n_nh - 1 - m, r] = ce_r + so_i
                        out_im[b, o, n_nh - 1 - m, r] = ce_i - so_r


@kernel
def p2pw_sym_planar_to_cplx_gpu_kernel(
    in_re: Arr[Fin[nb], Fin[n_outer], Fin[n_p], Fin[n_inner], T_val],
    in_im: Arr[Fin[nb], Fin[n_outer], Fin[n_p], Fin[n_inner], T_val],
    c_mat: Arr[Fin[n_nh], Fin[n_pe], T_val],
    s_mat: Arr[Fin[n_nh], Fin[n_po], T_val],
    out_cplx: Arr[Fin[nb], Fin[n_outer], Fin[n_full], Fin[n_inner], T_cplx],
    *,
    n_p: Const[int] = 12,
    n_pe: Const[int] = 6,
    n_po: Const[int] = 6,
    n_nh: Const[int] = 10,
    n_full: Const[int] = 19,
):
    """Coalesced final-axis planar -> complex symmetric Proxy2PW (GPU)."""
    for b in in_re.dom:
        for o in in_re.dom[b]:
            for m in c_mat.dom:
                for r in in_re.dom[b, o, 0]:
                    ce_r = let(
                        reduce_sum(
                            c_mat[m, pe]
                            * (in_re[b, o, pe, r] + in_re[b, o, n_p - 1 - pe, r])
                            for pe in c_mat.dom[m]
                        )
                    )
                    ce_i = let(
                        reduce_sum(
                            c_mat[m, pe]
                            * (in_im[b, o, pe, r] + in_im[b, o, n_p - 1 - pe, r])
                            for pe in c_mat.dom[m]
                        )
                    )
                    so_r = let(
                        reduce_sum(
                            s_mat[m, po]
                            * (in_re[b, o, po, r] - in_re[b, o, n_p - 1 - po, r])
                            for po in s_mat.dom[m]
                        )
                    )
                    so_i = let(
                        reduce_sum(
                            s_mat[m, po]
                            * (in_im[b, o, po, r] - in_im[b, o, n_p - 1 - po, r])
                            for po in s_mat.dom[m]
                        )
                    )
                    out_cplx[b, o, n_nh - 1 + m, r] = (ce_r - so_i) + 1j * (
                        ce_i + so_r
                    )
                    if m > 0:
                        out_cplx[b, o, n_nh - 1 - m, r] = (ce_r + so_i) + 1j * (
                            ce_i - so_r
                        )


@kernel
def pw2p_sym_cplx_to_planar_gpu_kernel(
    in_cplx: Arr[Fin[nb], Fin[n_outer], Fin[n_full], Fin[n_inner], T_cplx],
    c_inv_t: Arr[Fin[n_pe], Fin[n_nh], T_val],
    s_inv_t: Arr[Fin[n_pe], Fin[n_nh], T_val],
    out_re: Arr[Fin[nb], Fin[n_outer], Fin[n_p], Fin[n_inner], T_val],
    out_im: Arr[Fin[nb], Fin[n_outer], Fin[n_p], Fin[n_inner], T_val],
    *,
    n_p: Const[int] = 12,
    n_pe: Const[int] = 6,
    n_po: Const[int] = 6,
    n_nh: Const[int] = 10,
    n_full: Const[int] = 19,
):
    """Coalesced first-axis complex -> planar symmetric PW2Proxy (GPU)."""
    for b in in_cplx.dom:
        for o in in_cplx.dom[b]:
            for pe in c_inv_t.dom:
                for r in in_cplx.dom[b, o, 0]:
                    ce_r = let(
                        reduce_sum(
                            c_inv_t[pe, m]
                            * (
                                real(in_cplx[b, o, n_nh - 1 + m, r])
                                + real(in_cplx[b, o, n_nh - 1 - m, r])
                            )
                            for m in c_inv_t.dom[pe]
                        )
                    )
                    ce_i = let(
                        reduce_sum(
                            c_inv_t[pe, m]
                            * (
                                imag(in_cplx[b, o, n_nh - 1 + m, r])
                                + imag(in_cplx[b, o, n_nh - 1 - m, r])
                            )
                            for m in c_inv_t.dom[pe]
                        )
                    )
                    so_r = let(
                        reduce_sum(
                            s_inv_t[pe, m]
                            * (
                                real(in_cplx[b, o, n_nh - 1 + m, r])
                                - real(in_cplx[b, o, n_nh - 1 - m, r])
                            )
                            for m in s_inv_t.dom[pe]
                        )
                    )
                    so_i = let(
                        reduce_sum(
                            s_inv_t[pe, m]
                            * (
                                imag(in_cplx[b, o, n_nh - 1 + m, r])
                                - imag(in_cplx[b, o, n_nh - 1 - m, r])
                            )
                            for m in s_inv_t.dom[pe]
                        )
                    )
                    out_re[b, o, pe, r] = ce_r - so_i
                    out_im[b, o, pe, r] = ce_i + so_r
                    if pe < n_po:
                        out_re[b, o, n_p - 1 - pe, r] = ce_r + so_i
                        out_im[b, o, n_p - 1 - pe, r] = ce_i - so_r


@kernel
def pw2p_sym_planar_full_gpu_kernel(
    in_re: Arr[Fin[nb], Fin[n_outer], Fin[n_full], Fin[n_inner], T_val],
    in_im: Arr[Fin[nb], Fin[n_outer], Fin[n_full], Fin[n_inner], T_val],
    c_inv_t: Arr[Fin[n_pe], Fin[n_nh], T_val],
    s_inv_t: Arr[Fin[n_pe], Fin[n_nh], T_val],
    out_re: Arr[Fin[nb], Fin[n_outer], Fin[n_p], Fin[n_inner], T_val],
    out_im: Arr[Fin[nb], Fin[n_outer], Fin[n_p], Fin[n_inner], T_val],
    *,
    n_p: Const[int] = 12,
    n_pe: Const[int] = 6,
    n_po: Const[int] = 6,
    n_nh: Const[int] = 10,
    n_full: Const[int] = 19,
):
    """Coalesced mid-axis planar full-spectrum symmetric PW2Proxy (GPU)."""
    for b in in_re.dom:
        for o in in_re.dom[b]:
            for pe in c_inv_t.dom:
                for r in in_re.dom[b, o, 0]:
                    ce_r = let(
                        reduce_sum(
                            c_inv_t[pe, m]
                            * (
                                in_re[b, o, n_nh - 1 + m, r]
                                + in_re[b, o, n_nh - 1 - m, r]
                            )
                            for m in c_inv_t.dom[pe]
                        )
                    )
                    ce_i = let(
                        reduce_sum(
                            c_inv_t[pe, m]
                            * (
                                in_im[b, o, n_nh - 1 + m, r]
                                + in_im[b, o, n_nh - 1 - m, r]
                            )
                            for m in c_inv_t.dom[pe]
                        )
                    )
                    so_r = let(
                        reduce_sum(
                            s_inv_t[pe, m]
                            * (
                                in_re[b, o, n_nh - 1 + m, r]
                                - in_re[b, o, n_nh - 1 - m, r]
                            )
                            for m in s_inv_t.dom[pe]
                        )
                    )
                    so_i = let(
                        reduce_sum(
                            s_inv_t[pe, m]
                            * (
                                in_im[b, o, n_nh - 1 + m, r]
                                - in_im[b, o, n_nh - 1 - m, r]
                            )
                            for m in s_inv_t.dom[pe]
                        )
                    )
                    out_re[b, o, pe, r] = ce_r - so_i
                    out_im[b, o, pe, r] = ce_i + so_r
                    if pe < n_po:
                        out_re[b, o, n_p - 1 - pe, r] = ce_r + so_i
                        out_im[b, o, n_p - 1 - pe, r] = ce_i - so_r


@kernel
def pw2p_sym_half_real_kernel(
    in_re: Arr[Fin[nb], Fin[n_outer], Fin[n_nh], T_val],
    in_im: Arr[Fin[nb], Fin[n_outer], Fin[n_nh], T_val],
    c_half: Arr[Fin[n_nh], Fin[n_pe], T_val],
    s_half: Arr[Fin[n_nh], Fin[n_pe], T_val],
    out_real: Arr[Fin[nb], Fin[n_outer], Fin[n_p], T_val],
    *,
    n_p: Const[int] = 12,
    n_pe: Const[int] = 6,
    n_po: Const[int] = 6,
    accumulate: Const[bool] = False,
):
    """Coalesced final-axis halfspace planar -> real PW2Proxy (GPU & fallback)."""
    for b in in_re.dom:
        for o in in_re.dom[b]:
            for pe in c_half.dom[0]:
                ce = let(
                    reduce_sum(c_half[m, pe] * in_re[b, o, m] for m in c_half.dom)
                )
                so = let(
                    reduce_sum(s_half[m, pe] * in_im[b, o, m] for m in s_half.dom)
                )
                if accumulate:
                    out_real[b, o, pe] += ce + so
                    if pe < n_po:
                        out_real[b, o, n_p - 1 - pe] += ce - so
                else:
                    out_real[b, o, pe] = ce + so
                    if pe < n_po:
                        out_real[b, o, n_p - 1 - pe] = ce - so


# }}}


# {{{ Fused FP16 scatter-pack, 3D transpose, real contractions & octant I/O kernels


@kernel
def scatter_pack_fp16_boxes_kernel(
    src: Arr[Fin[n_sel], Fin[n_ch], Fin[n_q], np.float32],
    indices: Arr[Fin[n_sel], Distinct[Fin[n_dst]]],
    out_bits: Arr[Fin[n_dst], Fin[n_ch], Fin[n_q], np.uint16],
    out_scales: Arr[Fin[n_dst], Fin[n_ch], np.float32],
    *,
    accumulate: Const[bool] = False,
):
    """Fused indexed box FP16 (optionally accumulating) rescale + scatter."""
    for i in src.dom:
        dst_b = indices[i]
        for c in src.dom[i]:
            if src.dom[i, c].size > 0:
                s_tmp = scratch((1,), np.float32)
                if accumulate:
                    s_tmp[0] = reduce_max(
                        l_abs(
                            src[i, c, j]
                            + _decode_fp16_bits(
                                out_bits[dst_b, c, j], out_scales[dst_b, c]
                            )
                        )
                        for j in src.dom[i, c]
                    )
                    inv_s = where(
                        s_tmp[0] > np.float32(0.0),
                        np.float32(1.0) / s_tmp[0],
                        np.float32(0.0),
                    )
                    for j_q in src.dom[i, c]:
                        e_tmp = scratch((3,), np.float32)
                        e_tmp[0] = (
                            src[i, c, j_q]
                            + _decode_fp16_bits(
                                out_bits[dst_b, c, j_q], out_scales[dst_b, c]
                            )
                        ) * inv_s
                        e_tmp[1] = floor(
                            log2(
                                where(
                                    l_abs(e_tmp[0]) >= np.float32(6.103515625e-5),
                                    l_abs(e_tmp[0]),
                                    np.float32(1.0),
                                )
                            )
                        )
                        e_tmp[2] = where(
                            e_tmp[1] < np.float32(-14.0),
                            np.float32(-14.0),
                            where(
                                e_tmp[1] > np.float32(0.0),
                                np.float32(0.0),
                                e_tmp[1],
                            ),
                        )
                        out_bits[dst_b, c, j_q] = _encode_fp16_bits_from_scratch(
                            e_tmp
                        )
                    out_scales[dst_b, c] = s_tmp[0]
                else:
                    s_tmp[0] = reduce_max(l_abs(src[i, c, j]) for j in src.dom[i, c])
                    inv_s = where(
                        s_tmp[0] > np.float32(0.0),
                        np.float32(1.0) / s_tmp[0],
                        np.float32(0.0),
                    )
                    for j_q in src.dom[i, c]:
                        e_tmp = scratch((3,), np.float32)
                        e_tmp[0] = src[i, c, j_q] * inv_s
                        e_tmp[1] = floor(
                            log2(
                                where(
                                    l_abs(e_tmp[0]) >= np.float32(6.103515625e-5),
                                    l_abs(e_tmp[0]),
                                    np.float32(1.0),
                                )
                            )
                        )
                        e_tmp[2] = where(
                            e_tmp[1] < np.float32(-14.0),
                            np.float32(-14.0),
                            where(
                                e_tmp[1] > np.float32(0.0),
                                np.float32(0.0),
                                e_tmp[1],
                            ),
                        )
                        out_bits[dst_b, c, j_q] = _encode_fp16_bits_from_scratch(
                            e_tmp
                        )
                    out_scales[dst_b, c] = s_tmp[0]


@kernel
def transpose_3d_batch_kernel(
    src: Arr[Fin[n_m], Fin[q_ord], Fin[q_ord], T_val],
    dst: Arr[Fin[n_m], Fin[q_ord], Fin[q_ord], T_val],
):
    """Transpose a batch of 2D matrices ``dst[m, j, i] = src[m, i, j]`` on device."""
    for m in dst.dom:
        for j in dst.dom[m]:
            for i in dst.dom[m, j]:
                dst[m, j, i] = src[m, i, j]


@kernel
def dmk_real_contract_mid_cpu_kernel(
    x: Arr[Fin[nb], Fin[n_outer], Fin[n_in], Fin[n_inner], T_val],
    mat: Arr[Fin[n_out], Fin[n_in], T_val],
    out: Arr[Fin[nb], Fin[n_outer], Fin[n_out], Fin[n_inner], T_val],
):
    """Vectorized CPU real batched contraction ``(nb, o, n_in, r)``."""
    for b in out.dom:
        for o in out.dom[b]:
            for m in out.dom[b, o]:
                for r in out.dom[b, o, m]:
                    out[b, o, m, r] = reduce_sum(
                        mat[m, k] * x[b, o, k, r] for k in mat.dom[m]
                    )


@kernel
def dmk_real_contract_last_cpu_kernel(
    x: Arr[Fin[nb], Fin[n_outer], Fin[n_in], T_val],
    mat_t: Arr[Fin[n_in], Fin[n_out], T_val],
    out: Arr[Fin[nb], Fin[n_outer], Fin[n_out], T_val],
):
    """Vectorized CPU real last-axis contraction ``(nb, o, n_in)``."""
    for b in out.dom:
        for o in out.dom[b]:
            for m in out.dom[b, o]:
                out[b, o, m] = reduce_sum(
                    x[b, o, k] * mat_t[k, m] for k in mat_t.dom
                )


@kernel
def dmk_gather_octants_3d_kernel(
    src_proxy: Arr[Fin[n_src], Fin[n_ch], Fin[n_p], Fin[n_p], Fin[n_p], T_val],
    oct_slots: Arr[Fin[nb], Fin[8], Fin[n_src]],
    out_oct: Arr[
        Fin[nb],
        Fin[n_ch],
        Fin[2],
        Fin[n_p],
        Fin[2],
        Fin[n_p],
        Fin[2],
        Fin[n_p],
        T_val,
    ],
):
    """Gather 8 octant children of *nb* parents into ``(nb, ch, 2,p,2,p,2,p)``."""
    for b in out_oct.dom:
        for c in out_oct.dom[b]:
            for s0 in out_oct.dom[b, c]:
                for i0 in out_oct.dom[b, c, s0]:
                    for s1 in out_oct.dom[b, c, s0, i0]:
                        for i1 in out_oct.dom[b, c, s0, i0, s1]:
                            for s2 in out_oct.dom[b, c, s0, i0, s1, i1]:
                                slot = s0 + 2 * s1 + 4 * s2
                                sb = oct_slots[b, slot]
                                for i2 in out_oct.dom[b, c, s0, i0, s1, i1, s2]:
                                    out_oct[b, c, s0, i0, s1, i1, s2, i2] = (
                                        src_proxy[sb, c, i0, i1, i2]
                                    )


@kernel
def dmk_gather_octants_3d_fp16_kernel(
    src_bits: Arr[Fin[n_src], Fin[n_ch], Fin[n_p], Fin[n_p], Fin[n_p], np.uint16],
    src_scales: Arr[Fin[n_src], Fin[n_ch], np.float32],
    oct_slots: Arr[Fin[nb], Fin[8], Fin[n_src]],
    out_oct: Arr[
        Fin[nb],
        Fin[n_ch],
        Fin[2],
        Fin[n_p],
        Fin[2],
        Fin[n_p],
        Fin[2],
        Fin[n_p],
        np.float32,
    ],
):
    """Gather and FP16-unpack 8 octant children into ``(nb, ch, 2,p,2,p,2,p)``."""
    for b in out_oct.dom:
        for c in out_oct.dom[b]:
            for s0 in out_oct.dom[b, c]:
                for i0 in out_oct.dom[b, c, s0]:
                    for s1 in out_oct.dom[b, c, s0, i0]:
                        for i1 in out_oct.dom[b, c, s0, i0, s1]:
                            for s2 in out_oct.dom[b, c, s0, i0, s1, i1]:
                                slot = s0 + 2 * s1 + 4 * s2
                                sb = oct_slots[b, slot]
                                sc = src_scales[sb, c]
                                for i2 in out_oct.dom[b, c, s0, i0, s1, i1, s2]:
                                    out_oct[b, c, s0, i0, s1, i1, s2, i2] = (
                                        _decode_fp16_bits(
                                            src_bits[sb, c, i0, i1, i2], sc
                                        )
                                    )


@kernel
def dmk_scatter_octants_3d_kernel(
    in_oct: Arr[
        Fin[nb],
        Fin[n_ch],
        Fin[2],
        Fin[n_p],
        Fin[2],
        Fin[n_p],
        Fin[2],
        Fin[n_p],
        T_val,
    ],
    oct_slots: Arr[Fin[n_sel], Distinct[Fin[n_dst]]],
    out_proxy: Arr[Fin[n_dst], Fin[n_ch], Fin[n_p], Fin[n_p], Fin[n_p], T_val],
    n_ch: Nat,
    n_p: Nat,
    *,
    accumulate: Const[bool] = True,
):
    """Scatter (or add) all 8 octant children from ``(nb, ch, 2, p, 2, p, 2, p)``."""
    for idx in oct_slots.dom:
        b = idx // 8
        s0 = idx % 2
        s1 = (idx // 2) % 2
        s2 = (idx // 4) % 2
        db = oct_slots[idx]
        for c in out_proxy.dom[db]:
            for i0 in out_proxy.dom[db, c]:
                for i1 in out_proxy.dom[db, c, i0]:
                    for i2 in out_proxy.dom[db, c, i0, i1]:
                        if accumulate:
                            out_proxy[db, c, i0, i1, i2] += in_oct[
                                b, c, s0, i0, s1, i1, s2, i2
                            ]
                        else:
                            out_proxy[db, c, i0, i1, i2] = in_oct[
                                b, c, s0, i0, s1, i1, s2, i2
                            ]


@kernel
def dmk_scatter_octants_3d_fp16_kernel(
    in_oct: Arr[
        Fin[nb],
        Fin[n_ch],
        Fin[2],
        Fin[n_p],
        Fin[2],
        Fin[n_p],
        Fin[2],
        Fin[n_p],
        np.float32,
    ],
    oct_slots: Arr[Fin[n_sel], Distinct[Fin[n_dst]]],
    out_bits: Arr[Fin[n_dst], Fin[n_ch], Fin[n_p], Fin[n_p], Fin[n_p], np.uint16],
    out_scales: Arr[Fin[n_dst], Fin[n_ch], np.float32],
    n_ch: Nat,
    n_p: Nat,
    *,
    accumulate: Const[bool] = True,
):
    """Fused 8-octant FP16 (optionally accumulating) rescale + scatter."""
    for idx in oct_slots.dom:
        b = idx // 8
        s0 = idx % 2
        s1 = (idx // 2) % 2
        s2 = (idx // 4) % 2
        db = oct_slots[idx]
        for c in out_bits.dom[db]:
            if n_p > 0:
                s_tmp = scratch((1,), np.float32)
                if accumulate:
                    s_tmp[0] = reduce_max(
                        l_abs(
                            in_oct[b, c, s0, i0, s1, i1, s2, i2]
                            + _decode_fp16_bits(
                                out_bits[db, c, i0, i1, i2], out_scales[db, c]
                            )
                        )
                        for i0 in out_bits.dom[db, c]
                        for i1 in out_bits.dom[db, c, i0]
                        for i2 in out_bits.dom[db, c, i0, i1]
                    )
                    inv_s = where(
                        s_tmp[0] > np.float32(0.0),
                        np.float32(1.0) / s_tmp[0],
                        np.float32(0.0),
                    )
                    for i0_w in out_bits.dom[db, c]:
                        for i1_w in out_bits.dom[db, c, i0_w]:
                            for i2_w in out_bits.dom[db, c, i0_w, i1_w]:
                                e_tmp = scratch((3,), np.float32)
                                e_tmp[0] = (
                                    in_oct[b, c, s0, i0_w, s1, i1_w, s2, i2_w]
                                    + _decode_fp16_bits(
                                        out_bits[db, c, i0_w, i1_w, i2_w],
                                        out_scales[db, c],
                                    )
                                ) * inv_s
                                e_tmp[1] = floor(
                                    log2(
                                        where(
                                            l_abs(e_tmp[0])
                                            >= np.float32(6.103515625e-5),
                                            l_abs(e_tmp[0]),
                                            np.float32(1.0),
                                        )
                                    )
                                )
                                e_tmp[2] = where(
                                    e_tmp[1] < np.float32(-14.0),
                                    np.float32(-14.0),
                                    where(
                                        e_tmp[1] > np.float32(0.0),
                                        np.float32(0.0),
                                        e_tmp[1],
                                    ),
                                )
                                out_bits[db, c, i0_w, i1_w, i2_w] = (
                                    _encode_fp16_bits_from_scratch(e_tmp)
                                )
                    out_scales[db, c] = s_tmp[0]
                else:
                    s_tmp[0] = reduce_max(
                        l_abs(in_oct[b, c, s0, i0, s1, i1, s2, i2])
                        for i0 in out_bits.dom[db, c]
                        for i1 in out_bits.dom[db, c, i0]
                        for i2 in out_bits.dom[db, c, i0, i1]
                    )
                    inv_s = where(
                        s_tmp[0] > np.float32(0.0),
                        np.float32(1.0) / s_tmp[0],
                        np.float32(0.0),
                    )
                    for i0_w in out_bits.dom[db, c]:
                        for i1_w in out_bits.dom[db, c, i0_w]:
                            for i2_w in out_bits.dom[db, c, i0_w, i1_w]:
                                e_tmp = scratch((3,), np.float32)
                                e_tmp[0] = (
                                    in_oct[b, c, s0, i0_w, s1, i1_w, s2, i2_w]
                                    * inv_s
                                )
                                e_tmp[1] = floor(
                                    log2(
                                        where(
                                            l_abs(e_tmp[0])
                                            >= np.float32(6.103515625e-5),
                                            l_abs(e_tmp[0]),
                                            np.float32(1.0),
                                        )
                                    )
                                )
                                e_tmp[2] = where(
                                    e_tmp[1] < np.float32(-14.0),
                                    np.float32(-14.0),
                                    where(
                                        e_tmp[1] > np.float32(0.0),
                                        np.float32(0.0),
                                        e_tmp[1],
                                    ),
                                )
                                out_bits[db, c, i0_w, i1_w, i2_w] = (
                                    _encode_fp16_bits_from_scratch(e_tmp)
                                )
                    out_scales[db, c] = s_tmp[0]


@kernel
def dmk_gather_octant_leaves_3d_kernel(
    values: Arr[Fin[n_ch], Fin[n_pts], T_val],
    weights: Arr[Fin[n_pts], T_val],
    oct_gidx: Arr[Fin[nb], Fin[8], Fin[q_ord], Fin[q_ord], Fin[q_ord], Fin[n_pts]],
    out_oct: Arr[
        Fin[nb],
        Fin[n_ch],
        Fin[2],
        Fin[q_ord],
        Fin[2],
        Fin[q_ord],
        Fin[2],
        Fin[q_ord],
        T_val,
    ],
):
    """Gather and weight 8 octant leaves into ``(nb, ch, 2,q,2,q,2,q)``."""
    for b in out_oct.dom:
        for c in out_oct.dom[b]:
            for s0 in out_oct.dom[b, c]:
                for i0 in out_oct.dom[b, c, s0]:
                    for s1 in out_oct.dom[b, c, s0, i0]:
                        for i1 in out_oct.dom[b, c, s0, i0, s1]:
                            for s2 in out_oct.dom[b, c, s0, i0, s1, i1]:
                                slot = s0 + 2 * s1 + 4 * s2
                                for i2 in out_oct.dom[b, c, s0, i0, s1, i1, s2]:
                                    pid = oct_gidx[b, slot, i0, i1, i2]
                                    out_oct[b, c, s0, i0, s1, i1, s2, i2] = (
                                        values[c, pid] * weights[pid]
                                    )


@kernel
def dmk_gather_octant_leaves_3d_unweighted_kernel(
    values: Arr[Fin[n_ch], Fin[n_pts], T_val],
    oct_gidx: Arr[Fin[nb], Fin[8], Fin[q_ord], Fin[q_ord], Fin[q_ord], Fin[n_pts]],
    out_oct: Arr[
        Fin[nb],
        Fin[n_ch],
        Fin[2],
        Fin[q_ord],
        Fin[2],
        Fin[q_ord],
        Fin[2],
        Fin[q_ord],
        T_val,
    ],
):
    """Gather 8 octant leaves into ``(nb, ch, 2,q,2,q,2,q)`` (unweighted)."""
    for b in out_oct.dom:
        for c in out_oct.dom[b]:
            for s0 in out_oct.dom[b, c]:
                for i0 in out_oct.dom[b, c, s0]:
                    for s1 in out_oct.dom[b, c, s0, i0]:
                        for i1 in out_oct.dom[b, c, s0, i0, s1]:
                            for s2 in out_oct.dom[b, c, s0, i0, s1, i1]:
                                slot = s0 + 2 * s1 + 4 * s2
                                for i2 in out_oct.dom[b, c, s0, i0, s1, i1, s2]:
                                    pid = oct_gidx[b, slot, i0, i1, i2]
                                    out_oct[b, c, s0, i0, s1, i1, s2, i2] = values[
                                        c, pid
                                    ]


@kernel
def dmk_gather_octant_leaves_3d_fp16_kernel(
    leaf_bits: Arr[
        Fin[n_src], Fin[n_ch], Fin[q_ord], Fin[q_ord], Fin[q_ord], np.uint16
    ],
    leaf_scales: Arr[Fin[n_src], Fin[n_ch], np.float32],
    oct_lpos: Arr[Fin[nb], Fin[8], Fin[n_src]],
    weights: Arr[Fin[n_pts], np.float32],
    oct_gidx: Arr[Fin[nb], Fin[8], Fin[q_ord], Fin[q_ord], Fin[q_ord], Fin[n_pts]],
    out_oct: Arr[
        Fin[nb],
        Fin[n_ch],
        Fin[2],
        Fin[q_ord],
        Fin[2],
        Fin[q_ord],
        Fin[2],
        Fin[q_ord],
        np.float32,
    ],
):
    """Gather, FP16-unpack, and weight 8 octant leaves into ``(nb,ch,2,q,...)``."""
    for b in out_oct.dom:
        for c in out_oct.dom[b]:
            for s0 in out_oct.dom[b, c]:
                for i0 in out_oct.dom[b, c, s0]:
                    for s1 in out_oct.dom[b, c, s0, i0]:
                        for i1 in out_oct.dom[b, c, s0, i0, s1]:
                            for s2 in out_oct.dom[b, c, s0, i0, s1, i1]:
                                slot = s0 + 2 * s1 + 4 * s2
                                lpos = oct_lpos[b, slot]
                                sc = leaf_scales[lpos, c]
                                for i2 in out_oct.dom[b, c, s0, i0, s1, i1, s2]:
                                    val = _decode_fp16_bits(
                                        leaf_bits[lpos, c, i0, i1, i2], sc
                                    )
                                    pid = oct_gidx[b, slot, i0, i1, i2]
                                    out_oct[b, c, s0, i0, s1, i1, s2, i2] = (
                                        val * weights[pid]
                                    )


@kernel
def dmk_gather_octant_leaves_3d_fp16_unweighted_kernel(
    leaf_bits: Arr[
        Fin[n_src], Fin[n_ch], Fin[q_ord], Fin[q_ord], Fin[q_ord], np.uint16
    ],
    leaf_scales: Arr[Fin[n_src], Fin[n_ch], np.float32],
    oct_lpos: Arr[Fin[nb], Fin[8], Fin[n_src]],
    out_oct: Arr[
        Fin[nb],
        Fin[n_ch],
        Fin[2],
        Fin[q_ord],
        Fin[2],
        Fin[q_ord],
        Fin[2],
        Fin[q_ord],
        np.float32,
    ],
):
    """Gather and FP16-unpack 8 octant leaves into ``(nb, ch, 2,q,2,q,2,q)``."""
    for b in out_oct.dom:
        for c in out_oct.dom[b]:
            for s0 in out_oct.dom[b, c]:
                for i0 in out_oct.dom[b, c, s0]:
                    for s1 in out_oct.dom[b, c, s0, i0]:
                        for i1 in out_oct.dom[b, c, s0, i0, s1]:
                            for s2 in out_oct.dom[b, c, s0, i0, s1, i1]:
                                slot = s0 + 2 * s1 + 4 * s2
                                lpos = oct_lpos[b, slot]
                                sc = leaf_scales[lpos, c]
                                for i2 in out_oct.dom[b, c, s0, i0, s1, i1, s2]:
                                    out_oct[b, c, s0, i0, s1, i1, s2, i2] = (
                                        _decode_fp16_bits(
                                            leaf_bits[lpos, c, i0, i1, i2], sc
                                        )
                                    )


@kernel
def dmk_scatter_octant_leaves_3d_kernel(
    in_oct: Arr[
        Fin[nb],
        Fin[n_ch],
        Fin[2],
        Fin[q_ord],
        Fin[2],
        Fin[q_ord],
        Fin[2],
        Fin[q_ord],
        T_val,
    ],
    oct_gidx: Arr[
        Fin[n_sel], Fin[q_ord], Fin[q_ord], Fin[q_ord], Distinct[Fin[n_pts]]
    ],
    out_pts: Arr[Fin[n_ch], Fin[n_pts], T_val],
    n_ch: Nat,
):
    """Scatter 8 octant leaf potentials from ``(nb, ch, 2,q,2,q,2,q)`` to tree."""
    for idx in oct_gidx.dom:
        b = idx // 8
        s0 = idx % 2
        s1 = (idx // 2) % 2
        s2 = (idx // 4) % 2
        for c in out_pts.dom:
            for i0 in oct_gidx.dom[idx]:
                for i1 in oct_gidx.dom[idx, i0]:
                    for i2 in oct_gidx.dom[idx, i0, i1]:
                        out_pts[c, oct_gidx[idx, i0, i1, i2]] = in_oct[
                            b, c, s0, i0, s1, i1, s2, i2
                        ]


# }}}


# {{{ Checked OpenCL schedules


def _gpu_3d_sym_sched(
    k: Any, outer: Any, g1: Any, g0: Any, inner: Any, wg: int, out_wg: int
) -> Schedule:
    """Build a 3-group-axis coalesced GPU schedule for symmetric PW kernels."""
    sched = Schedule(k, target="opencl")
    if wg == 1 and out_wg > 1:
        return (
            sched.split(outer, out_wg)
            .on_groups(outer.outer, axis=2)
            .on_items(outer.inner, axis=0)
            .on_groups(g1, axis=1)
            .on_groups(g0, axis=0)
        )
    if out_wg > 1:
        return (
            sched.split(outer, out_wg)
            .on_groups(outer.outer, axis=2)
            .on_items(outer.inner, axis=1)
            .on_groups(g1, axis=1)
            .on_groups(g0, axis=0)
            .split(inner, wg)
            .on_items(inner.inner, axis=0)
        )
    return (
        sched.on_groups(outer, axis=2)
        .on_groups(g1, axis=1)
        .on_groups(g0, axis=0)
        .split(inner, wg)
        .on_items(inner.inner, axis=0)
    )


@lru_cache(maxsize=64)
def p2pw_sym_ax21_fused_cpu_schedule(
    n_p_val: int, n_nh_val: int, n_full_val: int
) -> Schedule:
    """Build checked CPU schedule for ``p2pw_sym_ax21_fused_cpu_kernel``."""
    n_po_val = n_p_val // 2
    n_pe_val = (n_p_val + 1) // 2
    k = p2pw_sym_ax21_fused_cpu_kernel.specialize(
        n_p=n_p_val, n_pe=n_pe_val, n_po=n_po_val, n_nh=n_nh_val, n_full=n_full_val
    )
    return Schedule(k, target="opencl").on_groups(k.b)


@lru_cache(maxsize=64)
def p2pw_sym_ax0_prefold_cpu_schedule(
    n_p_val: int, n_nh_val: int, n_full_val: int
) -> Schedule:
    """Build checked CPU schedule for ``p2pw_sym_ax0_prefold_cpu_kernel``."""
    n_po_val = n_p_val // 2
    n_pe_val = (n_p_val + 1) // 2
    k = p2pw_sym_ax0_prefold_cpu_kernel.specialize(
        n_p=n_p_val, n_pe=n_pe_val, n_po=n_po_val, n_nh=n_nh_val, n_full=n_full_val
    )
    return Schedule(k, target="opencl").on_groups(k.b)


@lru_cache(maxsize=64)
def pw2p_sym_ax0_prefold_cpu_schedule(
    n_p_val: int, n_nh_val: int, n_full_val: int
) -> Schedule:
    """Build checked CPU schedule for ``pw2p_sym_ax0_prefold_cpu_kernel``."""
    n_po_val = n_p_val // 2
    n_pe_val = (n_p_val + 1) // 2
    k = pw2p_sym_ax0_prefold_cpu_kernel.specialize(
        n_p=n_p_val, n_pe=n_pe_val, n_po=n_po_val, n_nh=n_nh_val, n_full=n_full_val
    )
    return Schedule(k, target="opencl").on_groups(k.b)


@lru_cache(maxsize=64)
def pw2p_sym_ax12_fused_cpu_schedule(
    n_p_val: int, n_nh_val: int, n_full_val: int, *, accumulate: bool = False
) -> Schedule:
    """Build checked CPU schedule for ``pw2p_sym_ax12_fused_cpu_kernel``."""
    n_po_val = n_p_val // 2
    n_pe_val = (n_p_val + 1) // 2
    k = pw2p_sym_ax12_fused_cpu_kernel.specialize(
        n_p=n_p_val,
        n_pe=n_pe_val,
        n_po=n_po_val,
        n_nh=n_nh_val,
        n_full=n_full_val,
        accumulate=bool(accumulate),
    )
    return Schedule(k, target="opencl").on_groups(k.b)


@lru_cache(maxsize=64)
def p2pw_sym_real_half_schedule(
    n_p_val: int, transform_kind: str, wg_size: int = 1, outer_wg_size: int = 1
) -> Schedule:
    """Build checked OpenCL schedule for ``p2pw_sym_real_half_kernel``."""
    n_po_val = n_p_val // 2
    n_pe_val = (n_p_val + 1) // 2
    k = p2pw_sym_real_half_kernel.specialize(
        n_p=n_p_val, n_pe=n_pe_val, n_po=n_po_val
    )
    if transform_kind == "gpu":
        return parallel_2d(
            k,
            k.o,
            k.m,
            "gpu",
            wg_size,
            outer_wg_size,
            extra_group_loop=k.b,
            allow_auto=False,
        )
    return (
        Schedule(k, target="opencl")
        .expand_reduction(k.out_re, over=k.m)
        .expand_reduction(k.out_im, over=k.m)
        .on_groups(k.b)
    )


@lru_cache(maxsize=64)
def p2pw_sym_planar_full_gpu_schedule(
    n_p_val: int,
    n_nh_val: int,
    n_full_val: int,
    transform_kind: str,
    wg_size: int = 1,
    outer_wg_size: int = 1,
    *,
    to_cplx: bool = False,
) -> Schedule:
    """Build checked schedule for ``p2pw_sym_planar_{full,to_cplx}_gpu_kernel``."""
    n_po_val = n_p_val // 2
    n_pe_val = (n_p_val + 1) // 2
    base = (
        p2pw_sym_planar_to_cplx_gpu_kernel
        if to_cplx
        else p2pw_sym_planar_full_gpu_kernel
    )
    k = base.specialize(
        n_p=n_p_val, n_pe=n_pe_val, n_po=n_po_val, n_nh=n_nh_val, n_full=n_full_val
    )
    if transform_kind == "gpu":
        return _gpu_3d_sym_sched(k, k.b, k.o, k.m, k.r, wg_size, outer_wg_size)
    return Schedule(k, target="opencl").on_groups(k.b)


@lru_cache(maxsize=64)
def pw2p_sym_full_gpu_schedule(
    n_p_val: int,
    n_nh_val: int,
    n_full_val: int,
    transform_kind: str,
    wg_size: int = 1,
    outer_wg_size: int = 1,
    *,
    from_cplx: bool = False,
) -> Schedule:
    """Build checked GPU schedule for ``pw2p_sym_*_gpu_kernel``."""
    n_po_val = n_p_val // 2
    n_pe_val = (n_p_val + 1) // 2
    base = (
        pw2p_sym_cplx_to_planar_gpu_kernel
        if from_cplx
        else pw2p_sym_planar_full_gpu_kernel
    )
    k = base.specialize(
        n_p=n_p_val, n_pe=n_pe_val, n_po=n_po_val, n_nh=n_nh_val, n_full=n_full_val
    )
    if transform_kind == "gpu":
        return _gpu_3d_sym_sched(k, k.b, k.o, k.pe, k.r, wg_size, outer_wg_size)
    return Schedule(k, target="opencl").on_groups(k.b)


@lru_cache(maxsize=64)
def pw2p_sym_half_real_schedule(
    n_p_val: int,
    transform_kind: str,
    wg_size: int = 1,
    outer_wg_size: int = 1,
    *,
    accumulate: bool = False,
) -> Schedule:
    """Build checked OpenCL schedule for ``pw2p_sym_half_real_kernel``."""
    n_po_val = n_p_val // 2
    n_pe_val = (n_p_val + 1) // 2
    k = pw2p_sym_half_real_kernel.specialize(
        n_p=n_p_val, n_pe=n_pe_val, n_po=n_po_val, accumulate=bool(accumulate)
    )
    if transform_kind == "gpu":
        return parallel_2d(
            k,
            k.o,
            k.pe,
            "gpu",
            wg_size,
            outer_wg_size,
            extra_group_loop=k.b,
            allow_auto=False,
        )
    return Schedule(k, target="opencl").on_groups(k.b)


@lru_cache(maxsize=32)
def scatter_pack_fp16_boxes_schedule(
    transform_kind: str, wg_size: int = 1, *, accumulate: bool = False
) -> Schedule:
    """Build checked OpenCL schedule for ``scatter_pack_fp16_boxes_kernel``."""
    k = scatter_pack_fp16_boxes_kernel.specialize(accumulate=bool(accumulate))
    return parallel_1d(k, k.i, transform_kind, wg_size, allow_auto=False)


@lru_cache(maxsize=32)
def transpose_3d_batch_schedule(
    transform_kind: str, wg_size: int = 1, outer_wg_size: int = 1
) -> Schedule:
    """Build checked OpenCL schedule for ``transpose_3d_batch_kernel``."""
    k = transpose_3d_batch_kernel
    return parallel_2d(
        k,
        k.j,
        k.i,
        transform_kind,
        wg_size,
        outer_wg_size,
        extra_group_loop=k.m,
        allow_auto=False,
    )


@lru_cache(maxsize=16)
def dmk_real_contract_mid_cpu_schedule() -> Schedule:
    """Build checked vectorized CPU schedule for ``dmk_real_contract_mid_cpu``."""
    k = dmk_real_contract_mid_cpu_kernel
    return (
        Schedule(k, target="opencl")
        .expand_reduction(k.out, over=k.r)
        .on_groups(k.b, axis=2)
        .on_groups(k.o, axis=1)
        .on_groups(k.m, axis=0)
    )


@lru_cache(maxsize=16)
def dmk_real_contract_last_cpu_schedule() -> Schedule:
    """Build checked vectorized CPU schedule for ``dmk_real_contract_last_cpu``."""
    k = dmk_real_contract_last_cpu_kernel
    return (
        Schedule(k, target="opencl")
        .expand_reduction(k.out, over=k.m)
        .split(k.o, 8)
        .on_groups(k.b, axis=1)
        .on_groups(k.o.outer, axis=0)
    )


@lru_cache(maxsize=32)
def dmk_gather_octants_3d_schedule(
    transform_kind: str,
    wg_size: int = 1,
    outer_wg_size: int = 1,
    *,
    fp16: bool = False,
) -> Schedule:
    """Build checked OpenCL schedule for ``dmk_gather_octants_3d[_fp16]_kernel``."""
    k = dmk_gather_octants_3d_fp16_kernel if fp16 else dmk_gather_octants_3d_kernel
    if transform_kind == "gpu":
        return parallel_2d(
            k,
            k.b,
            k.i2,
            "gpu",
            wg_size,
            outer_wg_size,
            extra_group_loop=k.s0,
            allow_auto=False,
        )
    return Schedule(k, target="opencl").on_groups(k.b)


@lru_cache(maxsize=32)
def dmk_scatter_octants_3d_schedule(
    transform_kind: str,
    wg_size: int = 1,
    outer_wg_size: int = 1,
    *,
    accumulate: bool = True,
    fp16: bool = False,
) -> Schedule:
    """Build checked OpenCL schedule for ``dmk_scatter_octants_3d[_fp16]_kernel``."""
    if fp16:
        k = dmk_scatter_octants_3d_fp16_kernel.specialize(
            accumulate=bool(accumulate)
        )
        return parallel_1d(k, k.idx, transform_kind, wg_size, allow_auto=False)
    k = dmk_scatter_octants_3d_kernel.specialize(accumulate=bool(accumulate))
    if transform_kind == "gpu":
        return parallel_2d(
            k,
            k.idx,
            k.i2,
            "gpu",
            wg_size,
            outer_wg_size,
            extra_group_loop=k.i0,
            allow_auto=False,
        )
    return Schedule(k, target="opencl").on_groups(k.idx)


@lru_cache(maxsize=32)
def dmk_gather_octant_leaves_3d_schedule(
    transform_kind: str,
    wg_size: int = 1,
    outer_wg_size: int = 1,
    *,
    weighted: bool = True,
    fp16: bool = False,
) -> Schedule:
    """Build checked OpenCL schedule for ``dmk_gather_octant_leaves_3d*`` kernels."""
    if fp16:
        k = (
            dmk_gather_octant_leaves_3d_fp16_kernel
            if weighted
            else dmk_gather_octant_leaves_3d_fp16_unweighted_kernel
        )
    else:
        k = (
            dmk_gather_octant_leaves_3d_kernel
            if weighted
            else dmk_gather_octant_leaves_3d_unweighted_kernel
        )
    if transform_kind == "gpu":
        return parallel_2d(
            k,
            k.b,
            k.i2,
            "gpu",
            wg_size,
            outer_wg_size,
            extra_group_loop=k.s0,
            allow_auto=False,
        )
    return Schedule(k, target="opencl").on_groups(k.b)


@lru_cache(maxsize=32)
def dmk_scatter_octant_leaves_3d_schedule(
    transform_kind: str, wg_size: int = 1, outer_wg_size: int = 1
) -> Schedule:
    """Build checked OpenCL schedule for ``dmk_scatter_octant_leaves_3d_kernel``."""
    k = dmk_scatter_octant_leaves_3d_kernel
    if transform_kind == "gpu":
        return parallel_2d(
            k,
            k.idx,
            k.i2,
            "gpu",
            wg_size,
            outer_wg_size,
            extra_group_loop=k.i0,
            allow_auto=False,
        )
    return Schedule(k, target="opencl").on_groups(k.idx)


# }}}


# {{{ Public OpenCL device wrappers


def _launch_2d_fast(
    sched_fn: Any,
    queue: cl.CommandQueue,
    transform_kind: str,
    wg_size: int,
    inner_n: int,
    outer_n: int,
    *,
    wait_for: Sequence[cl.Event] | None,
    **kwargs: Any,
) -> cl.Event:
    """Choose 2D GPU work-group dimensions and launch with WG fallback."""
    in_wg, out_wg = (
        choose_gpu_2d_wg(queue, wg_size, inner_n, outer_n)
        if transform_kind == "gpu"
        else (1, 1)
    )
    return _launch_with_wg_fallback(
        sched_fn,
        queue,
        transform_kind,
        (in_wg, out_wg),
        (1, 1),
        wait_for=wait_for,
        **kwargs,
    )


def dmk_sym_proxy2pw_3d(
    queue: cl.CommandQueue,
    src_proxy_dev: cla.Array,
    c_fwd_dev: cla.Array,
    s_fwd_dev: cla.Array,
    c_fwd_t_dev: cla.Array,
    s_fwd_t_dev: cla.Array,
    *,
    pw_shape: tuple[int, int, int],
    out_pw_dev: cla.Array | None = None,
    transform: str = "auto",
    wait_for: Sequence[cl.Event] | None = None,
    allocator: Any | None = None,
) -> tuple[cla.Array, cl.Event]:
    """Evaluate 3D real -> complex symmetric Proxy2PW via even/odd real splitting."""
    cl, cla = _require_pyopencl()
    n_b, n_ch_val = int(src_proxy_dev.shape[0]), int(src_proxy_dev.shape[1])
    n_p_val = int(src_proxy_dev.shape[2])
    n_full_val, _, n_nh_val = pw_shape
    batch_total = n_b * n_ch_val
    real_dt = np.dtype(src_proxy_dev.dtype)
    cplx_dt = np.dtype(
        np.complex64 if real_dt == np.dtype(np.float32) else np.complex128
    )

    out_arr = (
        out_pw_dev
        if out_pw_dev is not None
        else cla.empty(
            queue,
            (n_b, n_ch_val, n_full_val, n_full_val, n_nh_val),
            dtype=cplx_dt,
            allocator=allocator,
        )
    )
    events = collect_events(
        wait_for,
        src_proxy_dev,
        c_fwd_dev,
        s_fwd_dev,
        c_fwd_t_dev,
        s_fwd_t_dev,
        out_arr,
    )
    if batch_total == 0:
        evt = cl.enqueue_marker(queue, wait_for=events or None)
        attach_event(out_arr, evt)
        return out_arr, evt

    transform_kind, wg_size = resolve_transform_kind(queue, transform)
    scratch_bytes = (4 * n_p_val * n_nh_val + 4 * n_nh_val) * real_dt.itemsize

    if transform_kind == "cpu" and scratch_bytes <= _CPU_SYM_PW_SCRATCH_CAP:
        t2_re = cla.empty(
            queue,
            (batch_total, n_p_val, n_full_val, n_nh_val),
            dtype=real_dt,
            allocator=allocator,
        )
        t2_im = cla.empty(
            queue,
            (batch_total, n_p_val, n_full_val, n_nh_val),
            dtype=real_dt,
            allocator=allocator,
        )
        e1 = p2pw_sym_ax21_fused_cpu_schedule(n_p_val, n_nh_val, n_full_val).launch(
            queue,
            wait_for=events or None,
            auto_events=True,
            x=src_proxy_dev.reshape(batch_total, n_p_val, n_p_val, n_p_val),
            c_mat_t=c_fwd_t_dev,
            s_mat_t=s_fwd_t_dev,
            c_mat=c_fwd_dev,
            s_mat=s_fwd_dev,
            out_re=t2_re,
            out_im=t2_im,
        )
        e2 = p2pw_sym_ax0_prefold_cpu_schedule(n_p_val, n_nh_val, n_full_val).launch(
            queue,
            wait_for=[e1],
            auto_events=True,
            in_re=t2_re,
            in_im=t2_im,
            c_mat=c_fwd_dev,
            s_mat=s_fwd_dev,
            out_cplx=out_arr.reshape(batch_total, n_full_val, n_full_val, n_nh_val),
        )
        del t2_re, t2_im
        attach_event(out_arr, e2)
        return out_arr, e2

    # Coalesced 3-stage GPU (or huge-P CPU fallback) path
    t1_re = cla.empty(
        queue,
        (batch_total, n_p_val * n_p_val, n_nh_val),
        dtype=real_dt,
        allocator=allocator,
    )
    t1_im = cla.empty(
        queue,
        (batch_total, n_p_val * n_p_val, n_nh_val),
        dtype=real_dt,
        allocator=allocator,
    )
    e1 = _launch_2d_fast(
        lambda kind, iw, ow: p2pw_sym_real_half_schedule(n_p_val, kind, iw, ow),
        queue,
        transform_kind,
        wg_size,
        n_nh_val,
        n_p_val * n_p_val,
        wait_for=events,
        x=src_proxy_dev.reshape(batch_total, n_p_val * n_p_val, n_p_val),
        c_mat_t=c_fwd_t_dev,
        s_mat_t=s_fwd_t_dev,
        out_re=t1_re,
        out_im=t1_im,
    )
    t2_re = cla.empty(
        queue,
        (batch_total, n_p_val, n_full_val, n_nh_val),
        dtype=real_dt,
        allocator=allocator,
    )
    t2_im = cla.empty(
        queue,
        (batch_total, n_p_val, n_full_val, n_nh_val),
        dtype=real_dt,
        allocator=allocator,
    )
    e2 = _launch_2d_fast(
        lambda kind, iw, ow: p2pw_sym_planar_full_gpu_schedule(
            n_p_val, n_nh_val, n_full_val, kind, iw, ow, to_cplx=False
        ),
        queue,
        transform_kind,
        wg_size,
        n_nh_val,
        batch_total,
        wait_for=[e1],
        in_re=t1_re.reshape(batch_total, n_p_val, n_p_val, n_nh_val),
        in_im=t1_im.reshape(batch_total, n_p_val, n_p_val, n_nh_val),
        c_mat=c_fwd_dev,
        s_mat=s_fwd_dev,
        out_re=t2_re,
        out_im=t2_im,
    )
    del t1_re, t1_im
    e3 = _launch_2d_fast(
        lambda kind, iw, ow: p2pw_sym_planar_full_gpu_schedule(
            n_p_val, n_nh_val, n_full_val, kind, iw, ow, to_cplx=True
        ),
        queue,
        transform_kind,
        wg_size,
        n_full_val * n_nh_val,
        batch_total,
        wait_for=[e2],
        in_re=t2_re.reshape(batch_total, 1, n_p_val, n_full_val * n_nh_val),
        in_im=t2_im.reshape(batch_total, 1, n_p_val, n_full_val * n_nh_val),
        c_mat=c_fwd_dev,
        s_mat=s_fwd_dev,
        out_cplx=out_arr.reshape(batch_total, 1, n_full_val, n_full_val * n_nh_val),
    )
    del t2_re, t2_im
    attach_event(out_arr, e3)
    return out_arr, e3


def dmk_sym_pw2proxy_3d(
    queue: cl.CommandQueue,
    loc_pw_dev: cla.Array,
    c_inv_t_dev: cla.Array,
    s_inv_t_dev: cla.Array,
    c_half_dev: cla.Array,
    s_half_dev: cla.Array,
    *,
    n_proxy: int,
    out_dev: cla.Array | None = None,
    accumulate: bool = False,
    transform: str = "auto",
    wait_for: Sequence[cl.Event] | None = None,
    allocator: Any | None = None,
) -> tuple[cla.Array, cl.Event]:
    """Evaluate 3D complex -> real symmetric PW2Proxy via even/odd real splitting."""
    cl, cla = _require_pyopencl()
    n_b, n_ch_val = int(loc_pw_dev.shape[0]), int(loc_pw_dev.shape[1])
    n_full_val = int(loc_pw_dev.shape[2])
    n_nh_val = int(loc_pw_dev.shape[4])
    n_p_val = int(n_proxy)
    batch_total = n_b * n_ch_val
    real_dt = np.dtype(c_inv_t_dev.dtype)

    if out_dev is None:
        if accumulate:
            raise ValueError("accumulate=True requires out_dev")
        out_arr = cla.empty(
            queue,
            (n_b, n_ch_val, n_p_val, n_p_val, n_p_val),
            dtype=real_dt,
            allocator=allocator,
        )
    else:
        out_arr = out_dev

    events = collect_events(
        wait_for,
        loc_pw_dev,
        c_inv_t_dev,
        s_inv_t_dev,
        c_half_dev,
        s_half_dev,
        out_arr,
    )
    if batch_total == 0:
        evt = cl.enqueue_marker(queue, wait_for=events or None)
        attach_event(out_arr, evt)
        return out_arr, evt

    transform_kind, wg_size = resolve_transform_kind(queue, transform)
    scratch_bytes = (
        4 * n_nh_val * n_nh_val + 2 * n_p_val * n_nh_val
    ) * real_dt.itemsize

    if transform_kind == "cpu" and scratch_bytes <= _CPU_SYM_PW_SCRATCH_CAP:
        t1_re = cla.empty(
            queue,
            (batch_total, n_p_val, n_full_val, n_nh_val),
            dtype=real_dt,
            allocator=allocator,
        )
        t1_im = cla.empty(
            queue,
            (batch_total, n_p_val, n_full_val, n_nh_val),
            dtype=real_dt,
            allocator=allocator,
        )
        e1 = pw2p_sym_ax0_prefold_cpu_schedule(n_p_val, n_nh_val, n_full_val).launch(
            queue,
            wait_for=events or None,
            auto_events=True,
            in_cplx=loc_pw_dev.reshape(
                batch_total, n_full_val, n_full_val, n_nh_val
            ),
            c_inv_t=c_inv_t_dev,
            s_inv_t=s_inv_t_dev,
            out_re=t1_re,
            out_im=t1_im,
        )
        e2 = pw2p_sym_ax12_fused_cpu_schedule(
            n_p_val, n_nh_val, n_full_val, accumulate=bool(accumulate)
        ).launch(
            queue,
            wait_for=[e1],
            auto_events=True,
            in_re=t1_re,
            in_im=t1_im,
            c_inv_t=c_inv_t_dev,
            s_inv_t=s_inv_t_dev,
            c_half=c_half_dev,
            s_half=s_half_dev,
            out_real=out_arr.reshape(batch_total, n_p_val, n_p_val, n_p_val),
        )
        del t1_re, t1_im
        attach_event(out_arr, e2)
        return out_arr, e2

    # Coalesced 3-stage GPU (or huge-P CPU fallback) path
    t1_re = cla.empty(
        queue,
        (batch_total, 1, n_p_val, n_full_val * n_nh_val),
        dtype=real_dt,
        allocator=allocator,
    )
    t1_im = cla.empty(
        queue,
        (batch_total, 1, n_p_val, n_full_val * n_nh_val),
        dtype=real_dt,
        allocator=allocator,
    )
    e1 = _launch_2d_fast(
        lambda kind, iw, ow: pw2p_sym_full_gpu_schedule(
            n_p_val, n_nh_val, n_full_val, kind, iw, ow, from_cplx=True
        ),
        queue,
        transform_kind,
        wg_size,
        n_full_val * n_nh_val,
        batch_total,
        wait_for=events,
        in_cplx=loc_pw_dev.reshape(
            batch_total, 1, n_full_val, n_full_val * n_nh_val
        ),
        c_inv_t=c_inv_t_dev,
        s_inv_t=s_inv_t_dev,
        out_re=t1_re,
        out_im=t1_im,
    )
    t2_re = cla.empty(
        queue,
        (batch_total, n_p_val, n_p_val, n_nh_val),
        dtype=real_dt,
        allocator=allocator,
    )
    t2_im = cla.empty(
        queue,
        (batch_total, n_p_val, n_p_val, n_nh_val),
        dtype=real_dt,
        allocator=allocator,
    )
    e2 = _launch_2d_fast(
        lambda kind, iw, ow: pw2p_sym_full_gpu_schedule(
            n_p_val, n_nh_val, n_full_val, kind, iw, ow, from_cplx=False
        ),
        queue,
        transform_kind,
        wg_size,
        n_nh_val,
        batch_total,
        wait_for=[e1],
        in_re=t1_re.reshape(batch_total, n_p_val, n_full_val, n_nh_val),
        in_im=t1_im.reshape(batch_total, n_p_val, n_full_val, n_nh_val),
        c_inv_t=c_inv_t_dev,
        s_inv_t=s_inv_t_dev,
        out_re=t2_re,
        out_im=t2_im,
    )
    del t1_re, t1_im
    n_pe_val = (n_p_val + 1) // 2
    e3 = _launch_2d_fast(
        lambda kind, iw, ow: pw2p_sym_half_real_schedule(
            n_p_val, kind, iw, ow, accumulate=bool(accumulate)
        ),
        queue,
        transform_kind,
        wg_size,
        n_pe_val,
        n_p_val * n_p_val,
        wait_for=[e2],
        in_re=t2_re.reshape(batch_total, n_p_val * n_p_val, n_nh_val),
        in_im=t2_im.reshape(batch_total, n_p_val * n_p_val, n_nh_val),
        c_half=c_half_dev,
        s_half=s_half_dev,
        out_real=out_arr.reshape(batch_total, n_p_val * n_p_val, n_p_val),
    )
    del t2_re, t2_im
    attach_event(out_arr, e3)
    return out_arr, e3


def scatter_pack_fp16_boxes(
    queue: cl.CommandQueue,
    src_dev: cla.Array,
    indices_dev: cla.Array,
    out_bits_dev: cla.Array,
    out_scales_dev: cla.Array,
    *,
    accumulate: bool = False,
    transform: str = "auto",
    wait_for: Sequence[cl.Event] | None = None,
) -> cl.Event:
    """Fused indexed box FP16 (optionally accumulating) rescale and scatter."""
    cl, _ = _require_pyopencl()
    src_arr = ensure_contiguous_device(queue, src_dev)
    idx_arr = ensure_contiguous_device(queue, indices_dev, wait_for=wait_for)
    n_sel_val, n_ch_val = int(src_arr.shape[0]), int(src_arr.shape[1])
    n_dst_val = int(out_bits_dev.shape[0])
    n_q_val = int(src_arr.size // max(1, n_sel_val * n_ch_val))
    events = collect_events(wait_for, src_arr, idx_arr, out_bits_dev, out_scales_dev)
    if n_sel_val == 0 or n_ch_val == 0 or n_q_val == 0:
        evt = cl.enqueue_marker(queue, wait_for=events or None)
        attach_event(out_bits_dev, evt)
        attach_event(out_scales_dev, evt)
        return evt
    transform_kind, wg_size = resolve_transform_kind(queue, transform)
    evt = _launch_with_wg_fallback(
        lambda kind, wg: scatter_pack_fp16_boxes_schedule(
            kind, wg, accumulate=bool(accumulate)
        ),
        queue,
        transform_kind,
        (wg_size,),
        (1,),
        wait_for=events,
        checking_once=("indices",),
        src=src_arr.reshape(n_sel_val, n_ch_val, n_q_val),
        indices=idx_arr,
        out_bits=out_bits_dev.reshape(n_dst_val, n_ch_val, n_q_val),
        out_scales=out_scales_dev.reshape(n_dst_val, n_ch_val),
    )
    attach_event(out_bits_dev, evt)
    attach_event(out_scales_dev, evt)
    return evt


def transpose_3d_batch(
    queue: cl.CommandQueue,
    src_dev: cla.Array,
    *,
    transform: str = "auto",
    wait_for: Sequence[cl.Event] | None = None,
    allocator: Any | None = None,
) -> tuple[cla.Array, cl.Event]:
    """Transpose a batch of ``(M, q, q)`` matrices on device without host sync."""
    cl, cla = _require_pyopencl()
    src_arr = ensure_contiguous_device(queue, src_dev, wait_for=wait_for)
    n_m_val, q0, q1 = (
        int(src_arr.shape[0]),
        int(src_arr.shape[1]),
        int(src_arr.shape[2]),
    )
    out_arr = cla.empty(
        queue, (n_m_val, q1, q0), dtype=src_arr.dtype, allocator=allocator
    )
    events = collect_events(wait_for, src_arr, out_arr)
    if n_m_val == 0 or q0 == 0 or q1 == 0:
        evt = cl.enqueue_marker(queue, wait_for=events or None)
        attach_event(out_arr, evt)
        return out_arr, evt
    transform_kind, wg_size = resolve_transform_kind(queue, transform)
    evt = _launch_2d_fast(
        transpose_3d_batch_schedule,
        queue,
        transform_kind,
        wg_size,
        q0,
        q1,
        wait_for=events,
        src=src_arr,
        dst=out_arr,
    )
    attach_event(out_arr, evt)
    return out_arr, evt


def dmk_real_contract_axis(
    queue: cl.CommandQueue,
    x_dev: cla.Array,
    mat_dev: cla.Array,
    mat_t_dev: cla.Array | None,
    n_batch: int,
    outer_per_batch: int,
    n_in_val: int,
    n_out_val: int,
    inner_val: int,
    *,
    out_dev: cla.Array | None = None,
    transform: str = "auto",
    wait_for: Sequence[cl.Event] | None = None,
    allocator: Any | None = None,
) -> tuple[cla.Array, cl.Event]:
    """Batched real 1D contraction (vectorized CPU or GPU ``contract_axis``)."""
    _, cla = _require_pyopencl()
    transform_kind, _ = resolve_transform_kind(queue, transform)
    if transform_kind == "gpu":
        return contract_axis(
            queue,
            x_dev,
            mat_dev,
            n_batch * outer_per_batch,
            n_in_val,
            n_out_val,
            inner_val,
            out_dev=out_dev,
            transform="gpu",
            wait_for=wait_for,
            allocator=allocator,
        )
    out_arr = (
        out_dev
        if out_dev is not None
        else cla.empty(
            queue,
            (n_batch, outer_per_batch, n_out_val, inner_val)
            if inner_val > 1
            else (n_batch, outer_per_batch, n_out_val),
            dtype=x_dev.dtype,
            allocator=allocator,
        )
    )
    events = collect_events(wait_for, x_dev, mat_dev, mat_t_dev, out_arr)
    if inner_val == 1 and mat_t_dev is not None:
        evt = dmk_real_contract_last_cpu_schedule().launch(
            queue,
            wait_for=events or None,
            auto_events=True,
            x=x_dev.reshape(n_batch, outer_per_batch, n_in_val),
            mat_t=mat_t_dev,
            out=out_arr.reshape(n_batch, outer_per_batch, n_out_val),
        )
    else:
        evt = dmk_real_contract_mid_cpu_schedule().launch(
            queue,
            wait_for=events or None,
            auto_events=True,
            x=x_dev.reshape(n_batch, outer_per_batch, n_in_val, inner_val),
            mat=mat_dev,
            out=out_arr.reshape(n_batch, outer_per_batch, n_out_val, inner_val),
        )
    attach_event(out_arr, evt)
    return out_arr, evt


def dmk_gather_octants_3d(
    queue: cl.CommandQueue,
    src_proxy_dev: cla.Array,
    oct_slots_dev: cla.Array,
    *,
    src_scales_dev: cla.Array | None = None,
    transform: str = "auto",
    wait_for: Sequence[cl.Event] | None = None,
    allocator: Any | None = None,
) -> tuple[cla.Array, cl.Event]:
    """Gather 8 octant children for a parent batch into ``(nb, ch, 2,p,2,p,2,p)``."""
    _, cla = _require_pyopencl()
    n_b = int(oct_slots_dev.shape[0])
    n_ch_val = int(src_proxy_dev.shape[1])
    n_p_val = int(src_proxy_dev.shape[2])
    is_fp16 = src_scales_dev is not None
    out_dt = np.dtype(np.float32) if is_fp16 else np.dtype(src_proxy_dev.dtype)
    out_arr = cla.empty(
        queue,
        (n_b, n_ch_val, 2, n_p_val, 2, n_p_val, 2, n_p_val),
        dtype=out_dt,
        allocator=allocator,
    )
    events = collect_events(
        wait_for, src_proxy_dev, src_scales_dev, oct_slots_dev, out_arr
    )
    transform_kind, wg_size = resolve_transform_kind(queue, transform)
    kw: dict[str, Any] = {
        "oct_slots": oct_slots_dev,
        "out_oct": out_arr,
        "checking_once": ("oct_slots",),
    }
    if is_fp16:
        assert src_scales_dev is not None
        kw["src_bits"] = src_proxy_dev
        kw["src_scales"] = src_scales_dev
    else:
        kw["src_proxy"] = src_proxy_dev
    evt = _launch_2d_fast(
        lambda kind, iw, ow: dmk_gather_octants_3d_schedule(
            kind, iw, ow, fp16=is_fp16
        ),
        queue,
        transform_kind,
        wg_size,
        n_p_val,
        n_b,
        wait_for=events,
        **kw,
    )
    attach_event(out_arr, evt)
    return out_arr, evt


def dmk_scatter_octants_3d(
    queue: cl.CommandQueue,
    in_oct_dev: cla.Array,
    oct_slots_dev: cla.Array,
    out_proxy_dev: cla.Array,
    *,
    out_scales_dev: cla.Array | None = None,
    accumulate: bool = True,
    transform: str = "auto",
    wait_for: Sequence[cl.Event] | None = None,
) -> cl.Event:
    """Scatter (or add) all 8 octant children from ``(nb, ch, 2, p, 2, p, 2, p)``."""
    n_sel_val = int(oct_slots_dev.size)
    n_ch_val = int(out_proxy_dev.shape[1])
    n_p_val = int(out_proxy_dev.shape[2])
    oct_flat = oct_slots_dev.reshape(n_sel_val)
    is_fp16 = out_scales_dev is not None
    events = collect_events(
        wait_for, in_oct_dev, oct_slots_dev, out_proxy_dev, out_scales_dev
    )
    transform_kind, wg_size = resolve_transform_kind(queue, transform)
    if is_fp16:
        assert out_scales_dev is not None
        evt = _launch_with_wg_fallback(
            lambda kind, wg: dmk_scatter_octants_3d_schedule(
                kind, wg, accumulate=bool(accumulate), fp16=True
            ),
            queue,
            transform_kind,
            (wg_size,),
            (1,),
            wait_for=events,
            checking_once=("oct_slots",),
            in_oct=in_oct_dev,
            oct_slots=oct_flat,
            out_bits=out_proxy_dev,
            out_scales=out_scales_dev,
            n_ch=n_ch_val,
            n_p=n_p_val,
        )
        attach_event(out_proxy_dev, evt)
        attach_event(out_scales_dev, evt)
        return evt
    evt = _launch_2d_fast(
        lambda kind, iw, ow: dmk_scatter_octants_3d_schedule(
            kind, iw, ow, accumulate=bool(accumulate), fp16=False
        ),
        queue,
        transform_kind,
        wg_size,
        n_p_val,
        n_sel_val,
        wait_for=events,
        checking_once=("oct_slots",),
        in_oct=in_oct_dev,
        oct_slots=oct_flat,
        out_proxy=out_proxy_dev,
        n_ch=n_ch_val,
        n_p=n_p_val,
    )
    attach_event(out_proxy_dev, evt)
    return evt


def dmk_gather_octant_leaves_3d(
    queue: cl.CommandQueue,
    charges_tree_dev: cla.Array,
    weights_tree_dev: cla.Array | None,
    oct_gidx_dev: cla.Array,
    *,
    q_order: int,
    leaf_f16: tuple[cla.Array, cla.Array] | None = None,
    oct_lpos_dev: cla.Array | None = None,
    transform: str = "auto",
    wait_for: Sequence[cl.Event] | None = None,
    allocator: Any | None = None,
) -> tuple[cla.Array, cl.Event]:
    """Gather 8 octant leaves for a parent chunk into ``(nb, ch, 2,q,2,q,2,q)``."""
    _, cla = _require_pyopencl()
    n_b = int(oct_gidx_dev.shape[0])
    n_ch_val = int(charges_tree_dev.shape[0])
    q = int(q_order)
    is_fp16 = leaf_f16 is not None and oct_lpos_dev is not None
    weighted = weights_tree_dev is not None
    out_dt = np.dtype(np.float32) if is_fp16 else np.dtype(charges_tree_dev.dtype)
    out_arr = cla.empty(
        queue, (n_b, n_ch_val, 2, q, 2, q, 2, q), dtype=out_dt, allocator=allocator
    )
    oct_gidx_5d = oct_gidx_dev.reshape(n_b, 8, q, q, q)
    transform_kind, wg_size = resolve_transform_kind(queue, transform)
    if is_fp16:
        assert leaf_f16 is not None and oct_lpos_dev is not None
        bits_dev, scales_dev = leaf_f16
        n_leaves = int(bits_dev.shape[0])
        if weighted:
            assert weights_tree_dev is not None
            events = collect_events(
                wait_for,
                bits_dev,
                scales_dev,
                oct_lpos_dev,
                weights_tree_dev,
                oct_gidx_dev,
                out_arr,
            )
            evt = _launch_2d_fast(
                lambda kind, iw, ow: dmk_gather_octant_leaves_3d_schedule(
                    kind, iw, ow, weighted=True, fp16=True
                ),
                queue,
                transform_kind,
                wg_size,
                q,
                n_b,
                wait_for=events,
                checking_once=("oct_lpos", "oct_gidx"),
                leaf_bits=bits_dev.reshape(n_leaves, n_ch_val, q, q, q),
                leaf_scales=scales_dev,
                oct_lpos=oct_lpos_dev,
                weights=weights_tree_dev,
                oct_gidx=oct_gidx_5d,
                out_oct=out_arr,
            )
        else:
            events = collect_events(
                wait_for, bits_dev, scales_dev, oct_lpos_dev, out_arr
            )
            evt = _launch_2d_fast(
                lambda kind, iw, ow: dmk_gather_octant_leaves_3d_schedule(
                    kind, iw, ow, weighted=False, fp16=True
                ),
                queue,
                transform_kind,
                wg_size,
                q,
                n_b,
                wait_for=events,
                checking_once=("oct_lpos",),
                leaf_bits=bits_dev.reshape(n_leaves, n_ch_val, q, q, q),
                leaf_scales=scales_dev,
                oct_lpos=oct_lpos_dev,
                out_oct=out_arr,
            )
    elif weighted:
        assert weights_tree_dev is not None
        events = collect_events(
            wait_for, charges_tree_dev, weights_tree_dev, oct_gidx_dev, out_arr
        )
        evt = _launch_2d_fast(
            lambda kind, iw, ow: dmk_gather_octant_leaves_3d_schedule(
                kind, iw, ow, weighted=True, fp16=False
            ),
            queue,
            transform_kind,
            wg_size,
            q,
            n_b,
            wait_for=events,
            checking_once=("oct_gidx",),
            values=charges_tree_dev,
            weights=weights_tree_dev,
            oct_gidx=oct_gidx_5d,
            out_oct=out_arr,
        )
    else:
        events = collect_events(wait_for, charges_tree_dev, oct_gidx_dev, out_arr)
        evt = _launch_2d_fast(
            lambda kind, iw, ow: dmk_gather_octant_leaves_3d_schedule(
                kind, iw, ow, weighted=False, fp16=False
            ),
            queue,
            transform_kind,
            wg_size,
            q,
            n_b,
            wait_for=events,
            checking_once=("oct_gidx",),
            values=charges_tree_dev,
            oct_gidx=oct_gidx_5d,
            out_oct=out_arr,
        )
    attach_event(out_arr, evt)
    return out_arr, evt


def dmk_scatter_octant_leaves_3d(
    queue: cl.CommandQueue,
    in_oct_dev: cla.Array,
    oct_gidx_dev: cla.Array,
    out_pot_tree_dev: cla.Array,
    *,
    q_order: int,
    transform: str = "auto",
    wait_for: Sequence[cl.Event] | None = None,
) -> cl.Event:
    """Scatter 8 octant leaf potentials from ``(nb, ch, 2,q,2,q,2,q)`` to tree."""
    n_b = int(oct_gidx_dev.shape[0])
    n_ch_val = int(out_pot_tree_dev.shape[0])
    n_sel_val = 8 * n_b
    q = int(q_order)
    events = collect_events(wait_for, in_oct_dev, oct_gidx_dev, out_pot_tree_dev)
    transform_kind, wg_size = resolve_transform_kind(queue, transform)
    evt = _launch_2d_fast(
        dmk_scatter_octant_leaves_3d_schedule,
        queue,
        transform_kind,
        wg_size,
        q,
        n_sel_val,
        wait_for=events,
        checking_once=("oct_gidx",),
        in_oct=in_oct_dev,
        oct_gidx=oct_gidx_dev.reshape(n_sel_val, q, q, q),
        out_pts=out_pot_tree_dev,
        n_ch=n_ch_val,
    )
    attach_event(out_pot_tree_dev, evt)
    return evt


# }}}


__all__ = [
    "build_symmetric_pw_half_inv_mats",
    "build_symmetric_pw_real_mats",
    "dmk_gather_octant_leaves_3d",
    "dmk_gather_octant_leaves_3d_fp16_kernel",
    "dmk_gather_octant_leaves_3d_fp16_unweighted_kernel",
    "dmk_gather_octant_leaves_3d_kernel",
    "dmk_gather_octant_leaves_3d_schedule",
    "dmk_gather_octant_leaves_3d_unweighted_kernel",
    "dmk_gather_octants_3d",
    "dmk_gather_octants_3d_fp16_kernel",
    "dmk_gather_octants_3d_kernel",
    "dmk_gather_octants_3d_schedule",
    "dmk_real_contract_axis",
    "dmk_real_contract_last_cpu_kernel",
    "dmk_real_contract_last_cpu_schedule",
    "dmk_real_contract_mid_cpu_kernel",
    "dmk_real_contract_mid_cpu_schedule",
    "dmk_scatter_octant_leaves_3d",
    "dmk_scatter_octant_leaves_3d_kernel",
    "dmk_scatter_octant_leaves_3d_schedule",
    "dmk_scatter_octants_3d",
    "dmk_scatter_octants_3d_fp16_kernel",
    "dmk_scatter_octants_3d_kernel",
    "dmk_scatter_octants_3d_schedule",
    "dmk_sym_proxy2pw_3d",
    "dmk_sym_pw2proxy_3d",
    "p2pw_sym_ax0_prefold_cpu_kernel",
    "p2pw_sym_ax0_prefold_cpu_schedule",
    "p2pw_sym_ax21_fused_cpu_kernel",
    "p2pw_sym_ax21_fused_cpu_schedule",
    "p2pw_sym_planar_full_gpu_kernel",
    "p2pw_sym_planar_full_gpu_schedule",
    "p2pw_sym_planar_to_cplx_gpu_kernel",
    "p2pw_sym_real_half_kernel",
    "p2pw_sym_real_half_schedule",
    "pw2p_sym_ax0_prefold_cpu_kernel",
    "pw2p_sym_ax0_prefold_cpu_schedule",
    "pw2p_sym_ax12_fused_cpu_kernel",
    "pw2p_sym_ax12_fused_cpu_schedule",
    "pw2p_sym_cplx_to_planar_gpu_kernel",
    "pw2p_sym_full_gpu_schedule",
    "pw2p_sym_half_real_kernel",
    "pw2p_sym_half_real_schedule",
    "pw2p_sym_planar_full_gpu_kernel",
    "scatter_pack_fp16_boxes",
    "scatter_pack_fp16_boxes_kernel",
    "scatter_pack_fp16_boxes_schedule",
    "transpose_3d_batch",
    "transpose_3d_batch_kernel",
    "transpose_3d_batch_schedule",
]
