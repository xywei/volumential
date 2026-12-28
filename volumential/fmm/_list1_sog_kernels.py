# SPDX-License-Identifier: MIT
"""Idiomatic symbolic Loopty kernels for Sum-of-Gaussians (SOG) List 1 apply.

Replaces the legacy hand-written C99 ``f64``/``c128`` routines in
:mod:`volumential.fmm.list1_sog_table` with compact, fully symbolic (arbitrary
order ``q >= 2`` and SVD rank ``r >= 1``), precision-generic
(``float32``/``float64``/``complex64``/``complex128`` via ``split_complex``),
dimension-generic (1D, 2D, and 3D via ``nqr_sog = q ** (dim - 1)``), and
multi-target (Native-C, OpenCL, WebAssembly) Loopty ``@kernel`` definitions
and checked :class:`~loopty.Schedule` builders.

Key performance and verification properties:

* Encoding ``q = 2 * nqo`` (even) and ``q = 2 * nqo + 1`` (odd) directly in
  array shapes proves every centrosymmetric parity access in-bounds at the
  type level with zero ``.assume(...)`` steps on CPU/WASM, so ``IslOracle``
  discharges every kernel cleanly with 0 ``REFUTED`` facts.
* :func:`sog_self_rot_write_even_kernel` / ``_accum`` apply single-term
  centrosymmetric parity sweeps with contiguous cyclic transpose into
  L2/L3-resident buffers (1D--3D generic, zero multi-term DRAM thrashing).
* :func:`sog_coupled_dense_write_even_kernel` / ``_accum`` and
  :func:`sog_coupled_lowrank_write_even_kernel` / ``_accum`` fuse self-box
  parity and ``+/-1`` neighbor contractions in a single pass with contiguous
  stride-1 writes into L2/L3-resident single-term buffers (1D--3D generic).
"""

from __future__ import annotations

from functools import lru_cache
from typing import Any

import numpy as np
from loopty import (
    Arr,
    DType,
    Fin,
    Schedule,
    dims,
    kernel,
    let,
    scratch,
)

from volumential._runtime.native_c_backend import (
    NativeCKernel,
    compile_native_c_kernel,
)


(
    _n_box_sog,
    _nqo_sog,
    _nqr_sog,
    _rank_sog,
) = dims("n_box_sog nqo_sog nqr_sog rank_sog")
_T_sog = DType("T_sog")


def _emit_parity_axis0(
    src: Any,
    e_blk: Any,
    o_blk: Any,
    ve: Any,
    vo: Any,
    ye_row: Any,
    yo_row: Any,
    ybuf: Any,
    *,
    is_odd: bool,
    p_dom: Any,
    src_prefix: tuple[Any, ...] = (),
) -> None:
    """Emit unit-stride ``p``-innermost parity-folded axis-0 matmul."""
    e_dom = e_blk.dom
    o_dom = o_blk.dom
    q_expr = 2 * _nqo_sog + 1 if is_odd else 2 * _nqo_sog

    for j in o_dom:
        for p in p_dom:
            a = let(src[(*src_prefix, j, p)])
            b_val = let(src[(*src_prefix, q_expr - 1 - j, p)])
            ve[j, p] = a + b_val
            vo[j, p] = a - b_val
    if is_odd:
        for p in p_dom:
            ve[_nqo_sog, p] = src[(*src_prefix, _nqo_sog, p)]

    for i in o_dom:
        for p in p_dom:
            ye_row[p] = 0.0
            yo_row[p] = 0.0
        for j in e_dom:
            ej = let(e_blk[i, j])
            for p in p_dom:
                ye_row[p] += ej * ve[j, p]
        for j in o_dom:
            oj = let(o_blk[i, j])
            for p in p_dom:
                yo_row[p] += oj * vo[j, p]
        for p in p_dom:
            ybuf[i, p] = ye_row[p] + yo_row[p]
            ybuf[q_expr - 1 - i, p] = ye_row[p] - yo_row[p]

    if is_odd:
        for p in p_dom:
            ybuf[_nqo_sog, p] = 0.0
        for j in e_dom:
            ejm = let(e_blk[_nqo_sog, j])
            for p in p_dom:
                ybuf[_nqo_sog, p] += ejm * ve[j, p]


def _emit_self_rot_body(
    src: Any,
    e_blk: Any,
    o_blk: Any,
    dst: Any,
    *,
    is_odd: bool,
    w_arr: Any | None = None,
) -> None:
    """Emit 1D--3D self-only parity sweep with contiguous cyclic write/accum."""
    for b in src.dom:
        q_dom = src.dom[0]
        p_dom = src.dom[0, 0]
        ve = scratch((e_blk.dom, p_dom), dtype=_T_sog)
        vo = scratch((o_blk.dom, p_dom), dtype=_T_sog)
        ye_row = scratch((p_dom,), dtype=_T_sog)
        yo_row = scratch((p_dom,), dtype=_T_sog)
        ybuf = scratch((q_dom, p_dom), dtype=_T_sog)
        _emit_parity_axis0(
            src,
            e_blk,
            o_blk,
            ve,
            vo,
            ye_row,
            yo_row,
            ybuf,
            is_odd=is_odd,
            p_dom=p_dom,
            src_prefix=(b,),
        )
        if w_arr is None:
            for p in p_dom:
                for i in q_dom:
                    dst[b, p, i] = ybuf[i, p]
        else:
            wm = let(w_arr[0])
            for p in p_dom:
                for i in q_dom:
                    dst[b, p, i] += wm * ybuf[i, p]


def _emit_coupled_dense_body(
    src: Any,
    prev_idx: Any,
    prev_scale: Any,
    next_idx: Any,
    next_scale: Any,
    e_blk: Any,
    o_blk: Any,
    g_pos: Any,
    g_neg: Any,
    dst: Any,
    *,
    is_odd: bool,
    w_arr: Any | None = None,
) -> None:
    """Emit fused self-parity + dense ``+/-1`` neighbor sweep with stride-1 write."""
    for b in src.dom:
        q_dom = src.dom[0]
        p_dom = src.dom[0, 0]
        ve = scratch((e_blk.dom, p_dom), dtype=_T_sog)
        vo = scratch((o_blk.dom, p_dom), dtype=_T_sog)
        ye_row = scratch((p_dom,), dtype=_T_sog)
        yo_row = scratch((p_dom,), dtype=_T_sog)
        ybuf = scratch((q_dom, p_dom), dtype=_T_sog)

        _emit_parity_axis0(
            src,
            e_blk,
            o_blk,
            ve,
            vo,
            ye_row,
            yo_row,
            ybuf,
            is_odd=is_odd,
            p_dom=p_dom,
            src_prefix=(b,),
        )

        bp = let(prev_idx[b])
        sp = let(prev_scale[b])
        for i in q_dom:
            for j in q_dom:
                gp = let(sp * g_pos[i, j])
                for p in p_dom:
                    ybuf[i, p] += gp * src[bp, j, p]

        bn = let(next_idx[b])
        sn = let(next_scale[b])
        for i in q_dom:
            for j in q_dom:
                gn = let(sn * g_neg[i, j])
                for p in p_dom:
                    ybuf[i, p] += gn * src[bn, j, p]

        if w_arr is None:
            for p in p_dom:
                for i in q_dom:
                    dst[b, p, i] = ybuf[i, p]
        else:
            wm = let(w_arr[0])
            for p in p_dom:
                for i in q_dom:
                    dst[b, p, i] += wm * ybuf[i, p]


def _emit_coupled_lowrank_body(
    src: Any,
    prev_idx: Any,
    prev_scale: Any,
    next_idx: Any,
    next_scale: Any,
    e_blk: Any,
    o_blk: Any,
    u_pos: Any,
    v_pos: Any,
    u_neg: Any,
    v_neg: Any,
    dst: Any,
    *,
    is_odd: bool,
    w_arr: Any | None = None,
) -> None:
    """Emit fused self-parity + low-rank ``+/-1`` sweep with stride-1 write."""
    for b in src.dom:
        q_dom = src.dom[0]
        p_dom = src.dom[0, 0]
        r_dom = v_pos.dom
        ve = scratch((e_blk.dom, p_dom), dtype=_T_sog)
        vo = scratch((o_blk.dom, p_dom), dtype=_T_sog)
        ye_row = scratch((p_dom,), dtype=_T_sog)
        yo_row = scratch((p_dom,), dtype=_T_sog)
        ybuf = scratch((q_dom, p_dom), dtype=_T_sog)
        tmp_r = scratch((r_dom, p_dom), dtype=_T_sog)

        _emit_parity_axis0(
            src,
            e_blk,
            o_blk,
            ve,
            vo,
            ye_row,
            yo_row,
            ybuf,
            is_odd=is_odd,
            p_dom=p_dom,
            src_prefix=(b,),
        )

        bp = let(prev_idx[b])
        sp = let(prev_scale[b])
        for k in r_dom:
            for p in p_dom:
                tmp_r[k, p] = 0.0
            for j in q_dom:
                vj = let(v_pos[k, j])
                for p in p_dom:
                    tmp_r[k, p] += vj * src[bp, j, p]
        for i in q_dom:
            for k in r_dom:
                uk = let(sp * u_pos[i, k])
                for p in p_dom:
                    ybuf[i, p] += uk * tmp_r[k, p]

        bn = let(next_idx[b])
        sn = let(next_scale[b])
        for k in r_dom:
            for p in p_dom:
                tmp_r[k, p] = 0.0
            for j in q_dom:
                vjn = let(v_neg[k, j])
                for p in p_dom:
                    tmp_r[k, p] += vjn * src[bn, j, p]
        for i in q_dom:
            for k in r_dom:
                ukn = let(sn * u_neg[i, k])
                for p in p_dom:
                    ybuf[i, p] += ukn * tmp_r[k, p]

        if w_arr is None:
            for p in p_dom:
                for i in q_dom:
                    dst[b, p, i] = ybuf[i, p]
        else:
            wm = let(w_arr[0])
            for p in p_dom:
                for i in q_dom:
                    dst[b, p, i] += wm * ybuf[i, p]


# ---------------------------------------------------------------------------
# 1. Generic 1D--3D parity axis operator (tail Laplacian & 1D/2D sweeps)
# ---------------------------------------------------------------------------


@kernel
def sog_parity_axis_even_kernel(
    src: Arr[Fin[_n_box_sog], Fin[2 * _nqo_sog], Fin[_nqr_sog], _T_sog],  # pyright: ignore
    e_blk: Arr[Fin[_nqo_sog], Fin[_nqo_sog], _T_sog],  # pyright: ignore
    o_blk: Arr[Fin[_nqo_sog], Fin[_nqo_sog], _T_sog],  # pyright: ignore
    dst: Arr[Fin[_n_box_sog], Fin[2 * _nqo_sog], Fin[_nqr_sog], _T_sog],  # pyright: ignore
):
    """Apply a centrosymmetric 1D parity operator along axis 0 (even ``q``)."""
    for b in dst.dom:
        p_dom = src.dom[0, 0]
        ve = scratch((e_blk.dom, p_dom), dtype=_T_sog)
        vo = scratch((o_blk.dom, p_dom), dtype=_T_sog)
        ye_row = scratch((p_dom,), dtype=_T_sog)
        yo_row = scratch((p_dom,), dtype=_T_sog)
        ybuf = scratch((src.dom[0], p_dom), dtype=_T_sog)
        _emit_parity_axis0(
            src,
            e_blk,
            o_blk,
            ve,
            vo,
            ye_row,
            yo_row,
            ybuf,
            is_odd=False,
            p_dom=p_dom,
            src_prefix=(b,),
        )
        for i in src.dom[0]:
            for p in p_dom:
                dst[b, i, p] = ybuf[i, p]


@kernel
def sog_parity_axis_odd_kernel(
    src: Arr[Fin[_n_box_sog], Fin[2 * _nqo_sog + 1], Fin[_nqr_sog], _T_sog],  # pyright: ignore
    e_blk: Arr[Fin[_nqo_sog + 1], Fin[_nqo_sog + 1], _T_sog],  # pyright: ignore
    o_blk: Arr[Fin[_nqo_sog], Fin[_nqo_sog], _T_sog],  # pyright: ignore
    dst: Arr[Fin[_n_box_sog], Fin[2 * _nqo_sog + 1], Fin[_nqr_sog], _T_sog],  # pyright: ignore
):
    """Apply a centrosymmetric 1D parity operator along axis 0 (odd ``q``)."""
    for b in dst.dom:
        p_dom = src.dom[0, 0]
        ve = scratch((e_blk.dom, p_dom), dtype=_T_sog)
        vo = scratch((o_blk.dom, p_dom), dtype=_T_sog)
        ye_row = scratch((p_dom,), dtype=_T_sog)
        yo_row = scratch((p_dom,), dtype=_T_sog)
        ybuf = scratch((src.dom[0], p_dom), dtype=_T_sog)
        _emit_parity_axis0(
            src,
            e_blk,
            o_blk,
            ve,
            vo,
            ye_row,
            yo_row,
            ybuf,
            is_odd=True,
            p_dom=p_dom,
            src_prefix=(b,),
        )
        for i in src.dom[0]:
            for p in p_dom:
                dst[b, i, p] = ybuf[i, p]


# ---------------------------------------------------------------------------
# 2. 1D--3D self-only parity sweep with contiguous cyclic transpose
# ---------------------------------------------------------------------------


@kernel
def sog_self_rot_write_even_kernel(
    src: Arr[Fin[_n_box_sog], Fin[2 * _nqo_sog], Fin[_nqr_sog], _T_sog],  # pyright: ignore
    e_blk: Arr[Fin[_nqo_sog], Fin[_nqo_sog], _T_sog],  # pyright: ignore
    o_blk: Arr[Fin[_nqo_sog], Fin[_nqo_sog], _T_sog],  # pyright: ignore
    dst: Arr[Fin[_n_box_sog], Fin[_nqr_sog], Fin[2 * _nqo_sog], _T_sog],  # pyright: ignore
):
    """Self-only parity sweep writing rotated ``dst[b, p, i]`` (even ``q``)."""
    _emit_self_rot_body(src, e_blk, o_blk, dst, is_odd=False)


@kernel
def sog_self_rot_write_odd_kernel(
    src: Arr[Fin[_n_box_sog], Fin[2 * _nqo_sog + 1], Fin[_nqr_sog], _T_sog],  # pyright: ignore
    e_blk: Arr[Fin[_nqo_sog + 1], Fin[_nqo_sog + 1], _T_sog],  # pyright: ignore
    o_blk: Arr[Fin[_nqo_sog], Fin[_nqo_sog], _T_sog],  # pyright: ignore
    dst: Arr[Fin[_n_box_sog], Fin[_nqr_sog], Fin[2 * _nqo_sog + 1], _T_sog],  # pyright: ignore
):
    """Self-only parity sweep writing rotated ``dst[b, p, i]`` (odd ``q``)."""
    _emit_self_rot_body(src, e_blk, o_blk, dst, is_odd=True)


@kernel
def sog_self_rot_accum_even_kernel(
    src: Arr[Fin[_n_box_sog], Fin[2 * _nqo_sog], Fin[_nqr_sog], _T_sog],  # pyright: ignore
    e_blk: Arr[Fin[_nqo_sog], Fin[_nqo_sog], _T_sog],  # pyright: ignore
    o_blk: Arr[Fin[_nqo_sog], Fin[_nqo_sog], _T_sog],  # pyright: ignore
    w_arr: Arr[Fin[1], _T_sog],  # pyright: ignore
    dst: Arr[Fin[_n_box_sog], Fin[_nqr_sog], Fin[2 * _nqo_sog], _T_sog],  # pyright: ignore
):
    """Self-only parity sweep accumulating weighted ``dst[b, p, i]`` (even)."""
    _emit_self_rot_body(src, e_blk, o_blk, dst, is_odd=False, w_arr=w_arr)


@kernel
def sog_self_rot_accum_odd_kernel(
    src: Arr[Fin[_n_box_sog], Fin[2 * _nqo_sog + 1], Fin[_nqr_sog], _T_sog],  # pyright: ignore
    e_blk: Arr[Fin[_nqo_sog + 1], Fin[_nqo_sog + 1], _T_sog],  # pyright: ignore
    o_blk: Arr[Fin[_nqo_sog], Fin[_nqo_sog], _T_sog],  # pyright: ignore
    w_arr: Arr[Fin[1], _T_sog],  # pyright: ignore
    dst: Arr[Fin[_n_box_sog], Fin[_nqr_sog], Fin[2 * _nqo_sog + 1], _T_sog],  # pyright: ignore
):
    """Self-only parity sweep accumulating weighted ``dst[b, p, i]`` (odd)."""
    _emit_self_rot_body(src, e_blk, o_blk, dst, is_odd=True, w_arr=w_arr)


# ---------------------------------------------------------------------------
# 3. Fused 1D--3D coupled dense axis sweep (write & weighted accum)
# ---------------------------------------------------------------------------


@kernel
def sog_coupled_dense_write_even_kernel(
    src: Arr[Fin[_n_box_sog], Fin[2 * _nqo_sog], Fin[_nqr_sog], _T_sog],  # pyright: ignore
    prev_idx: Arr[Fin[_n_box_sog], Fin[_n_box_sog]],  # pyright: ignore
    prev_scale: Arr[Fin[_n_box_sog], _T_sog],  # pyright: ignore
    next_idx: Arr[Fin[_n_box_sog], Fin[_n_box_sog]],  # pyright: ignore
    next_scale: Arr[Fin[_n_box_sog], _T_sog],  # pyright: ignore
    e_blk: Arr[Fin[_nqo_sog], Fin[_nqo_sog], _T_sog],  # pyright: ignore
    o_blk: Arr[Fin[_nqo_sog], Fin[_nqo_sog], _T_sog],  # pyright: ignore
    g_pos: Arr[Fin[2 * _nqo_sog], Fin[2 * _nqo_sog], _T_sog],  # pyright: ignore
    g_neg: Arr[Fin[2 * _nqo_sog], Fin[2 * _nqo_sog], _T_sog],  # pyright: ignore
    dst: Arr[Fin[_n_box_sog], Fin[_nqr_sog], Fin[2 * _nqo_sog], _T_sog],  # pyright: ignore
):
    """Fused self-parity + dense ``+/-1`` sweep writing ``dst`` (even ``q``)."""
    _emit_coupled_dense_body(
        src,
        prev_idx,
        prev_scale,
        next_idx,
        next_scale,
        e_blk,
        o_blk,
        g_pos,
        g_neg,
        dst,
        is_odd=False,
    )


@kernel
def sog_coupled_dense_write_odd_kernel(
    src: Arr[Fin[_n_box_sog], Fin[2 * _nqo_sog + 1], Fin[_nqr_sog], _T_sog],  # pyright: ignore
    prev_idx: Arr[Fin[_n_box_sog], Fin[_n_box_sog]],  # pyright: ignore
    prev_scale: Arr[Fin[_n_box_sog], _T_sog],  # pyright: ignore
    next_idx: Arr[Fin[_n_box_sog], Fin[_n_box_sog]],  # pyright: ignore
    next_scale: Arr[Fin[_n_box_sog], _T_sog],  # pyright: ignore
    e_blk: Arr[Fin[_nqo_sog + 1], Fin[_nqo_sog + 1], _T_sog],  # pyright: ignore
    o_blk: Arr[Fin[_nqo_sog], Fin[_nqo_sog], _T_sog],  # pyright: ignore
    g_pos: Arr[Fin[2 * _nqo_sog + 1], Fin[2 * _nqo_sog + 1], _T_sog],  # pyright: ignore
    g_neg: Arr[Fin[2 * _nqo_sog + 1], Fin[2 * _nqo_sog + 1], _T_sog],  # pyright: ignore
    dst: Arr[Fin[_n_box_sog], Fin[_nqr_sog], Fin[2 * _nqo_sog + 1], _T_sog],  # pyright: ignore
):
    """Fused self-parity + dense ``+/-1`` sweep writing ``dst`` (odd ``q``)."""
    _emit_coupled_dense_body(
        src,
        prev_idx,
        prev_scale,
        next_idx,
        next_scale,
        e_blk,
        o_blk,
        g_pos,
        g_neg,
        dst,
        is_odd=True,
    )


@kernel
def sog_coupled_dense_accum_even_kernel(
    src: Arr[Fin[_n_box_sog], Fin[2 * _nqo_sog], Fin[_nqr_sog], _T_sog],  # pyright: ignore
    prev_idx: Arr[Fin[_n_box_sog], Fin[_n_box_sog]],  # pyright: ignore
    prev_scale: Arr[Fin[_n_box_sog], _T_sog],  # pyright: ignore
    next_idx: Arr[Fin[_n_box_sog], Fin[_n_box_sog]],  # pyright: ignore
    next_scale: Arr[Fin[_n_box_sog], _T_sog],  # pyright: ignore
    e_blk: Arr[Fin[_nqo_sog], Fin[_nqo_sog], _T_sog],  # pyright: ignore
    o_blk: Arr[Fin[_nqo_sog], Fin[_nqo_sog], _T_sog],  # pyright: ignore
    g_pos: Arr[Fin[2 * _nqo_sog], Fin[2 * _nqo_sog], _T_sog],  # pyright: ignore
    g_neg: Arr[Fin[2 * _nqo_sog], Fin[2 * _nqo_sog], _T_sog],  # pyright: ignore
    w_arr: Arr[Fin[1], _T_sog],  # pyright: ignore
    dst: Arr[Fin[_n_box_sog], Fin[_nqr_sog], Fin[2 * _nqo_sog], _T_sog],  # pyright: ignore
):
    """Fused self-parity + dense ``+/-1`` sweep accumulating into ``dst``."""
    _emit_coupled_dense_body(
        src,
        prev_idx,
        prev_scale,
        next_idx,
        next_scale,
        e_blk,
        o_blk,
        g_pos,
        g_neg,
        dst,
        is_odd=False,
        w_arr=w_arr,
    )


@kernel
def sog_coupled_dense_accum_odd_kernel(
    src: Arr[Fin[_n_box_sog], Fin[2 * _nqo_sog + 1], Fin[_nqr_sog], _T_sog],  # pyright: ignore
    prev_idx: Arr[Fin[_n_box_sog], Fin[_n_box_sog]],  # pyright: ignore
    prev_scale: Arr[Fin[_n_box_sog], _T_sog],  # pyright: ignore
    next_idx: Arr[Fin[_n_box_sog], Fin[_n_box_sog]],  # pyright: ignore
    next_scale: Arr[Fin[_n_box_sog], _T_sog],  # pyright: ignore
    e_blk: Arr[Fin[_nqo_sog + 1], Fin[_nqo_sog + 1], _T_sog],  # pyright: ignore
    o_blk: Arr[Fin[_nqo_sog], Fin[_nqo_sog], _T_sog],  # pyright: ignore
    g_pos: Arr[Fin[2 * _nqo_sog + 1], Fin[2 * _nqo_sog + 1], _T_sog],  # pyright: ignore
    g_neg: Arr[Fin[2 * _nqo_sog + 1], Fin[2 * _nqo_sog + 1], _T_sog],  # pyright: ignore
    w_arr: Arr[Fin[1], _T_sog],  # pyright: ignore
    dst: Arr[Fin[_n_box_sog], Fin[_nqr_sog], Fin[2 * _nqo_sog + 1], _T_sog],  # pyright: ignore
):
    """Fused self-parity + dense ``+/-1`` sweep accumulating into ``dst`` (odd)."""
    _emit_coupled_dense_body(
        src,
        prev_idx,
        prev_scale,
        next_idx,
        next_scale,
        e_blk,
        o_blk,
        g_pos,
        g_neg,
        dst,
        is_odd=True,
        w_arr=w_arr,
    )


# ---------------------------------------------------------------------------
# 4. Fused 1D--3D coupled low-rank axis sweep (write & weighted accum)
# ---------------------------------------------------------------------------


@kernel
def sog_coupled_lowrank_write_even_kernel(
    src: Arr[Fin[_n_box_sog], Fin[2 * _nqo_sog], Fin[_nqr_sog], _T_sog],  # pyright: ignore
    prev_idx: Arr[Fin[_n_box_sog], Fin[_n_box_sog]],  # pyright: ignore
    prev_scale: Arr[Fin[_n_box_sog], _T_sog],  # pyright: ignore
    next_idx: Arr[Fin[_n_box_sog], Fin[_n_box_sog]],  # pyright: ignore
    next_scale: Arr[Fin[_n_box_sog], _T_sog],  # pyright: ignore
    e_blk: Arr[Fin[_nqo_sog], Fin[_nqo_sog], _T_sog],  # pyright: ignore
    o_blk: Arr[Fin[_nqo_sog], Fin[_nqo_sog], _T_sog],  # pyright: ignore
    u_pos: Arr[Fin[2 * _nqo_sog], Fin[_rank_sog], _T_sog],  # pyright: ignore
    v_pos: Arr[Fin[_rank_sog], Fin[2 * _nqo_sog], _T_sog],  # pyright: ignore
    u_neg: Arr[Fin[2 * _nqo_sog], Fin[_rank_sog], _T_sog],  # pyright: ignore
    v_neg: Arr[Fin[_rank_sog], Fin[2 * _nqo_sog], _T_sog],  # pyright: ignore
    dst: Arr[Fin[_n_box_sog], Fin[_nqr_sog], Fin[2 * _nqo_sog], _T_sog],  # pyright: ignore
):
    """Fused self-parity + low-rank ``+/-1`` sweep writing ``dst`` (even)."""
    _emit_coupled_lowrank_body(
        src,
        prev_idx,
        prev_scale,
        next_idx,
        next_scale,
        e_blk,
        o_blk,
        u_pos,
        v_pos,
        u_neg,
        v_neg,
        dst,
        is_odd=False,
    )


@kernel
def sog_coupled_lowrank_write_odd_kernel(
    src: Arr[Fin[_n_box_sog], Fin[2 * _nqo_sog + 1], Fin[_nqr_sog], _T_sog],  # pyright: ignore
    prev_idx: Arr[Fin[_n_box_sog], Fin[_n_box_sog]],  # pyright: ignore
    prev_scale: Arr[Fin[_n_box_sog], _T_sog],  # pyright: ignore
    next_idx: Arr[Fin[_n_box_sog], Fin[_n_box_sog]],  # pyright: ignore
    next_scale: Arr[Fin[_n_box_sog], _T_sog],  # pyright: ignore
    e_blk: Arr[Fin[_nqo_sog + 1], Fin[_nqo_sog + 1], _T_sog],  # pyright: ignore
    o_blk: Arr[Fin[_nqo_sog], Fin[_nqo_sog], _T_sog],  # pyright: ignore
    u_pos: Arr[Fin[2 * _nqo_sog + 1], Fin[_rank_sog], _T_sog],  # pyright: ignore
    v_pos: Arr[Fin[_rank_sog], Fin[2 * _nqo_sog + 1], _T_sog],  # pyright: ignore
    u_neg: Arr[Fin[2 * _nqo_sog + 1], Fin[_rank_sog], _T_sog],  # pyright: ignore
    v_neg: Arr[Fin[_rank_sog], Fin[2 * _nqo_sog + 1], _T_sog],  # pyright: ignore
    dst: Arr[Fin[_n_box_sog], Fin[_nqr_sog], Fin[2 * _nqo_sog + 1], _T_sog],  # pyright: ignore
):
    """Fused self-parity + low-rank ``+/-1`` sweep writing ``dst`` (odd)."""
    _emit_coupled_lowrank_body(
        src,
        prev_idx,
        prev_scale,
        next_idx,
        next_scale,
        e_blk,
        o_blk,
        u_pos,
        v_pos,
        u_neg,
        v_neg,
        dst,
        is_odd=True,
    )


@kernel
def sog_coupled_lowrank_accum_even_kernel(
    src: Arr[Fin[_n_box_sog], Fin[2 * _nqo_sog], Fin[_nqr_sog], _T_sog],  # pyright: ignore
    prev_idx: Arr[Fin[_n_box_sog], Fin[_n_box_sog]],  # pyright: ignore
    prev_scale: Arr[Fin[_n_box_sog], _T_sog],  # pyright: ignore
    next_idx: Arr[Fin[_n_box_sog], Fin[_n_box_sog]],  # pyright: ignore
    next_scale: Arr[Fin[_n_box_sog], _T_sog],  # pyright: ignore
    e_blk: Arr[Fin[_nqo_sog], Fin[_nqo_sog], _T_sog],  # pyright: ignore
    o_blk: Arr[Fin[_nqo_sog], Fin[_nqo_sog], _T_sog],  # pyright: ignore
    u_pos: Arr[Fin[2 * _nqo_sog], Fin[_rank_sog], _T_sog],  # pyright: ignore
    v_pos: Arr[Fin[_rank_sog], Fin[2 * _nqo_sog], _T_sog],  # pyright: ignore
    u_neg: Arr[Fin[2 * _nqo_sog], Fin[_rank_sog], _T_sog],  # pyright: ignore
    v_neg: Arr[Fin[_rank_sog], Fin[2 * _nqo_sog], _T_sog],  # pyright: ignore
    w_arr: Arr[Fin[1], _T_sog],  # pyright: ignore
    dst: Arr[Fin[_n_box_sog], Fin[_nqr_sog], Fin[2 * _nqo_sog], _T_sog],  # pyright: ignore
):
    """Fused self-parity + low-rank ``+/-1`` sweep accumulating into ``dst``."""
    _emit_coupled_lowrank_body(
        src,
        prev_idx,
        prev_scale,
        next_idx,
        next_scale,
        e_blk,
        o_blk,
        u_pos,
        v_pos,
        u_neg,
        v_neg,
        dst,
        is_odd=False,
        w_arr=w_arr,
    )


@kernel
def sog_coupled_lowrank_accum_odd_kernel(
    src: Arr[Fin[_n_box_sog], Fin[2 * _nqo_sog + 1], Fin[_nqr_sog], _T_sog],  # pyright: ignore
    prev_idx: Arr[Fin[_n_box_sog], Fin[_n_box_sog]],  # pyright: ignore
    prev_scale: Arr[Fin[_n_box_sog], _T_sog],  # pyright: ignore
    next_idx: Arr[Fin[_n_box_sog], Fin[_n_box_sog]],  # pyright: ignore
    next_scale: Arr[Fin[_n_box_sog], _T_sog],  # pyright: ignore
    e_blk: Arr[Fin[_nqo_sog + 1], Fin[_nqo_sog + 1], _T_sog],  # pyright: ignore
    o_blk: Arr[Fin[_nqo_sog], Fin[_nqo_sog], _T_sog],  # pyright: ignore
    u_pos: Arr[Fin[2 * _nqo_sog + 1], Fin[_rank_sog], _T_sog],  # pyright: ignore
    v_pos: Arr[Fin[_rank_sog], Fin[2 * _nqo_sog + 1], _T_sog],  # pyright: ignore
    u_neg: Arr[Fin[2 * _nqo_sog + 1], Fin[_rank_sog], _T_sog],  # pyright: ignore
    v_neg: Arr[Fin[_rank_sog], Fin[2 * _nqo_sog + 1], _T_sog],  # pyright: ignore
    w_arr: Arr[Fin[1], _T_sog],  # pyright: ignore
    dst: Arr[Fin[_n_box_sog], Fin[_nqr_sog], Fin[2 * _nqo_sog + 1], _T_sog],  # pyright: ignore
):
    """Fused self-parity + low-rank ``+/-1`` sweep accumulating into ``dst``."""
    _emit_coupled_lowrank_body(
        src,
        prev_idx,
        prev_scale,
        next_idx,
        next_scale,
        e_blk,
        o_blk,
        u_pos,
        v_pos,
        u_neg,
        v_neg,
        dst,
        is_odd=True,
        w_arr=w_arr,
    )


_SOG_KERNELS: dict[tuple[str, bool], Any] = {
    ("parity_axis", False): sog_parity_axis_even_kernel,
    ("parity_axis", True): sog_parity_axis_odd_kernel,
    ("self_rot_write", False): sog_self_rot_write_even_kernel,
    ("self_rot_write", True): sog_self_rot_write_odd_kernel,
    ("self_rot_accum", False): sog_self_rot_accum_even_kernel,
    ("self_rot_accum", True): sog_self_rot_accum_odd_kernel,
    ("coupled_dense_write", False): sog_coupled_dense_write_even_kernel,
    ("coupled_dense_write", True): sog_coupled_dense_write_odd_kernel,
    ("coupled_dense_accum", False): sog_coupled_dense_accum_even_kernel,
    ("coupled_dense_accum", True): sog_coupled_dense_accum_odd_kernel,
    ("coupled_lowrank_write", False): sog_coupled_lowrank_write_even_kernel,
    ("coupled_lowrank_write", True): sog_coupled_lowrank_write_odd_kernel,
    ("coupled_lowrank_accum", False): sog_coupled_lowrank_accum_even_kernel,
    ("coupled_lowrank_accum", True): sog_coupled_lowrank_accum_odd_kernel,
}


def _specialize_sog_kernel(kind: str, dtype_str: str, *, is_odd: bool) -> Any:
    """Specialize one symbolic SOG ``@kernel`` for dtype and parity."""
    key = (kind, bool(is_odd))
    if key not in _SOG_KERNELS:
        raise ValueError(f"Unknown SOG kernel kind: {kind!r}")
    return _SOG_KERNELS[key].specialize(T_sog=np.dtype(dtype_str))


def _apply_sog_c_schedule(
    sched: Schedule,
    kern: Any,
    dtype_str: str,
    *,
    parallel: bool,
    nqo_hint: int | None = None,
    nqr_hint: int | None = None,
) -> Schedule:
    """Apply checked CPU schedule (``split_complex`` + optional order hints)."""
    if np.dtype(dtype_str).kind == "c":
        sched = sched.split_complex()
    if nqo_hint is not None and nqr_hint is not None:
        sched = sched.assume(
            (kern.nqo_sog == int(nqo_hint)) & (kern.nqr_sog == int(nqr_hint))
        )
    if parallel:
        sched = sched.parallel(sched.loop("b"))
    return sched.with_host_isa()


@lru_cache(maxsize=64)
def sog_schedule(
    kind: str,
    dtype_str: str,
    *,
    target: str = "c",
    is_odd: bool = False,
    parallel: bool = True,
    nqo_hint: int | None = None,
    nqr_hint: int | None = None,
) -> Schedule:
    """Build a checked multi-target :class:`~loopty.Schedule` for one SOG kernel.

    Symbolic in ``q >= 2``, SVD rank ``r >= 1``, and dimension (via ``nqr_sog``).
    Supports ``target="c"``, ``"opencl"``, and ``"wasm"``.
    """
    kern = _specialize_sog_kernel(kind, dtype_str, is_odd=is_odd)
    sched = Schedule(kern, target=target)
    if target == "c":
        return _apply_sog_c_schedule(
            sched,
            kern,
            dtype_str,
            parallel=parallel,
            nqo_hint=nqo_hint,
            nqr_hint=nqr_hint,
        )
    if np.dtype(dtype_str).kind == "c":
        sched = sched.split_complex()
    if target == "opencl":
        if kind in (
            "parity_axis",
            "self_rot_write",
            "self_rot_accum",
            "coupled_dense_write",
            "coupled_dense_accum",
        ):
            sched = sched.assume((kern.nqo_sog <= 8) & (kern.nqr_sog <= 256))
        elif kind in ("coupled_lowrank_write", "coupled_lowrank_accum"):
            sched = sched.assume(
                (kern.nqo_sog <= 8)
                & (kern.nqr_sog <= 256)
                & (kern.rank_sog <= 16)
            )
        return sched.on_groups(sched.loop("b"), axis=0)
    return sched


@lru_cache(maxsize=128)
def native_c_sog_kernel(
    kind: str,
    dtype_str: str,
    *,
    is_odd: bool = False,
    parallel: bool = True,
    nqo_hint: int | None = None,
    nqr_hint: int | None = None,
) -> NativeCKernel:
    """Compile and cache one Native-C SOG kernel (symbolic or order-specialized)."""
    kern = _specialize_sog_kernel(kind, dtype_str, is_odd=is_odd)
    return compile_native_c_kernel(
        kern,
        lambda s: _apply_sog_c_schedule(
            s,
            kern,
            dtype_str,
            parallel=parallel,
            nqo_hint=nqo_hint,
            nqr_hint=nqr_hint,
        ),
    ).auto_checking_once()


@lru_cache(maxsize=64)
def grid_axis_neighbor_indices(
    grid_shape: tuple[int, ...],
    axis: int,
    *,
    periodic: bool = False,
    dtype_str: str = "<f8",
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Return read-only ``(prev_idx, prev_scale, next_idx, next_scale)`` (1D--3D)."""
    dt = np.dtype(dtype_str)
    n_boxes = int(np.prod(grid_shape))
    if n_boxes == 0:
        empty_i = np.empty(0, dtype=np.int32)
        empty_f = np.empty(0, dtype=dt)
        return empty_i, empty_f, empty_i, empty_f

    coords = np.indices(grid_shape, dtype=np.int64)
    strides = np.ones(len(grid_shape), dtype=np.int64)
    for d in range(len(grid_shape) - 2, -1, -1):
        strides[d] = strides[d + 1] * grid_shape[d + 1]

    ax_coord = coords[axis].reshape(-1)
    base_idx = np.arange(n_boxes, dtype=np.int64)
    n_ax = int(grid_shape[axis])
    ax_stride = int(strides[axis])

    has_prev = ax_coord > 0
    if periodic:
        prev_idx = np.where(
            has_prev,
            base_idx - ax_stride,
            base_idx + (n_ax - 1) * ax_stride,
        )
        prev_scale = np.ones(n_boxes, dtype=dt)
    else:
        prev_idx = np.where(has_prev, base_idx - ax_stride, base_idx)
        prev_scale = has_prev.astype(dt)

    has_next = ax_coord + 1 < n_ax
    if periodic:
        next_idx = np.where(
            has_next,
            base_idx + ax_stride,
            base_idx - (n_ax - 1) * ax_stride,
        )
        next_scale = np.ones(n_boxes, dtype=dt)
    else:
        next_idx = np.where(has_next, base_idx + ax_stride, base_idx)
        next_scale = has_next.astype(dt)

    prev_idx = np.ascontiguousarray(prev_idx, dtype=np.int32)
    next_idx = np.ascontiguousarray(next_idx, dtype=np.int32)
    prev_scale = np.ascontiguousarray(prev_scale, dtype=dt)
    next_scale = np.ascontiguousarray(next_scale, dtype=dt)
    for arr in (prev_idx, prev_scale, next_idx, next_scale):
        arr.setflags(write=False)
    return prev_idx, prev_scale, next_idx, next_scale


__all__ = [
    "grid_axis_neighbor_indices",
    "native_c_sog_kernel",
    "sog_coupled_dense_accum_even_kernel",
    "sog_coupled_dense_accum_odd_kernel",
    "sog_coupled_dense_write_even_kernel",
    "sog_coupled_dense_write_odd_kernel",
    "sog_coupled_lowrank_accum_even_kernel",
    "sog_coupled_lowrank_accum_odd_kernel",
    "sog_coupled_lowrank_write_even_kernel",
    "sog_coupled_lowrank_write_odd_kernel",
    "sog_parity_axis_even_kernel",
    "sog_parity_axis_odd_kernel",
    "sog_schedule",
    "sog_self_rot_accum_even_kernel",
    "sog_self_rot_accum_odd_kernel",
    "sog_self_rot_write_even_kernel",
    "sog_self_rot_write_odd_kernel",
]
