# SPDX-License-Identifier: MIT
"""Shared Loopty symbolic dimensions, FP16 helpers, and symmetric PW matrices."""

from __future__ import annotations

from typing import Any

import numpy as np
from loopty import DType, Int, Real, dims
from loopty.math import (
    abs as l_abs,
    bit_and,
    exp2,
    floor,
    rint,
    rshift,
    where,
)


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
