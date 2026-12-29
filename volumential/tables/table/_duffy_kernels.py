# SPDX-License-Identifier: MIT
"""Idiomatic Loopty Duffy quadrature accumulation ``@kernel`` definitions."""

from __future__ import annotations

import numpy as np
from loopty import (
    Arr as _LooptyArr,
    Const as _LooptyConst,
    DType as _LooptyDType,
    Fin as _LooptyFin,
    Ragged as _LooptyRagged,
    dims as _loopty_dims,
    kernel as _loopty_kernel,
    let as _loopty_let,
    reduce_sum as _loopty_reduce_sum,
    scratch as _loopty_scratch,
)
from loopty.math import abs as _loopty_abs, where as _loopty_where

from volumential.tables.table._helpers import (
    _DUFFY_KERNEL_LAMBDA_CACHE,
    _DUFFY_NATIVE_C_CACHE,
    _FUSED_DUFFY_SCHEDULE_CACHE,
    _kernel_repr_cached,
    _resolve_table_attr,
    sumpy_kernel_to_lambda,
)


_n_tgt_df, _n_orth_df, _n_node_df = _loopty_dims("n_tgt_df n_orth_df n_node_df")
_r_duffy_orth = _LooptyRagged("duffy_orth")
_r_duffy_mode = _LooptyRagged("duffy_mode")
_T_duffy_geom = _LooptyDType("T_duffy_geom")
_T_duffy_acc = _LooptyDType("T_duffy_acc")


@_loopty_kernel
def duffy_quad_accum_const_kernel(
    orth_ids: _LooptyArr[
        _LooptyFin[_n_tgt_df], _r_duffy_orth, _LooptyFin[_n_orth_df]
    ],  # pyright: ignore[reportInvalidTypeForm]
    kw: _LooptyArr[_LooptyFin[_n_orth_df], _LooptyFin[_n_node_df], _T_duffy_acc],  # pyright: ignore[reportInvalidTypeForm]
    result: _LooptyArr[_LooptyFin[_n_tgt_df], _r_duffy_mode, _T_duffy_acc],  # pyright: ignore[reportInvalidTypeForm]
):
    """Accumulate weighted Duffy quadrature values for ``quad_order == 1``."""
    for itgt in result.dom:
        for im in result.dom[itgt]:
            result[itgt, im] = 0.0
        for io in orth_ids.dom[itgt]:
            iorth = _loopty_let(orth_ids[itgt, io])
            for inode in kw.dom[0]:
                w = _loopty_let(kw[iorth, inode])
                for im in result.dom[itgt]:
                    result[itgt, im] += w


@_loopty_kernel
def duffy_quad_accum_1d_kernel(
    decomp_0: _LooptyArr[_LooptyFin[_n_tgt_df], _T_duffy_geom],  # pyright: ignore[reportInvalidTypeForm]
    orth_ids: _LooptyArr[
        _LooptyFin[_n_tgt_df], _r_duffy_orth, _LooptyFin[_n_orth_df]
    ],  # pyright: ignore[reportInvalidTypeForm]
    orth_s0: _LooptyArr[_LooptyFin[_n_orth_df], _T_duffy_geom],  # pyright: ignore[reportInvalidTypeForm]
    orth_l0: _LooptyArr[_LooptyFin[_n_orth_df], _T_duffy_geom],  # pyright: ignore[reportInvalidTypeForm]
    cone_u0: _LooptyArr[_LooptyFin[_n_node_df], _T_duffy_geom],  # pyright: ignore[reportInvalidTypeForm]
    kw: _LooptyArr[_LooptyFin[_n_orth_df], _LooptyFin[_n_node_df], _T_duffy_acc],  # pyright: ignore[reportInvalidTypeForm]
    interp_nodes: _LooptyArr[_LooptyFin[q_ord], _T_duffy_geom],  # noqa: F821  # pyright: ignore[reportInvalidTypeForm, reportUndefinedVariable]
    bary_w: _LooptyArr[_LooptyFin[q_ord], _T_duffy_geom],  # noqa: F821  # pyright: ignore[reportInvalidTypeForm, reportUndefinedVariable]
    interp_tol: _T_duffy_geom,  # pyright: ignore[reportInvalidTypeForm]
    mode_i0: _LooptyArr[_LooptyFin[_n_tgt_df], _r_duffy_mode, _LooptyFin[q_ord]],  # noqa: F821  # pyright: ignore[reportInvalidTypeForm, reportUndefinedVariable]
    result: _LooptyArr[_LooptyFin[_n_tgt_df], _r_duffy_mode, _T_duffy_acc],  # pyright: ignore[reportInvalidTypeForm]
    *,
    q_ord: _LooptyConst[int] = 4,  # pyright: ignore[reportInvalidTypeForm]
):
    """Accumulate 1D Duffy barycentric Lagrange integrals per target."""
    for itgt in result.dom:
        for im in result.dom[itgt]:
            result[itgt, im] = 0.0
        b0 = _loopty_scratch(_LooptyFin[q_ord], _T_duffy_geom)
        d0_t = _loopty_let(decomp_0[itgt])
        for io in orth_ids.dom[itgt]:
            iorth = _loopty_let(orth_ids[itgt, io])
            s0 = _loopty_let(orth_s0[iorth])
            l0 = _loopty_let(orth_l0[iorth])
            for inode in cone_u0.dom:
                w = _loopty_let(kw[iorth, inode])
                q0 = _loopty_let(d0_t + s0 * l0 * cone_u0[inode])
                hit0 = _loopty_let(
                    _loopty_reduce_sum(
                        _loopty_where(
                            _loopty_abs(q0 - interp_nodes[jq_r]) < interp_tol,
                            1.0,
                            0.0,
                        )
                        for jq_r in interp_nodes.dom
                    )
                )
                den0 = _loopty_let(
                    _loopty_reduce_sum(
                        _loopty_where(
                            _loopty_abs(q0 - interp_nodes[jq_r]) < interp_tol,
                            0.0,
                            bary_w[jq_r]
                            / _loopty_where(
                                _loopty_abs(q0 - interp_nodes[jq_r]) < interp_tol,
                                1.0,
                                q0 - interp_nodes[jq_r],
                            ),
                        )
                        for jq_r in interp_nodes.dom
                    )
                )
                for jq in interp_nodes.dom:
                    df0 = _loopty_let(q0 - interp_nodes[jq])
                    n0 = _loopty_let(_loopty_abs(df0) < interp_tol)
                    b0[jq] = _loopty_where(
                        hit0 > 0.0,
                        _loopty_where(n0, 1.0, 0.0),
                        (bary_w[jq] / _loopty_where(n0, 1.0, df0))
                        / _loopty_where(hit0 > 0.0, 1.0, den0),
                    )
                for im in result.dom[itgt]:
                    m0 = _loopty_let(mode_i0[itgt, im])
                    result[itgt, im] += w * b0[m0]


@_loopty_kernel
def duffy_quad_accum_2d_kernel(
    decomp_0: _LooptyArr[_LooptyFin[_n_tgt_df], _T_duffy_geom],  # pyright: ignore[reportInvalidTypeForm]
    decomp_1: _LooptyArr[_LooptyFin[_n_tgt_df], _T_duffy_geom],  # pyright: ignore[reportInvalidTypeForm]
    orth_ids: _LooptyArr[
        _LooptyFin[_n_tgt_df], _r_duffy_orth, _LooptyFin[_n_orth_df]
    ],  # pyright: ignore[reportInvalidTypeForm]
    orth_s0: _LooptyArr[_LooptyFin[_n_orth_df], _T_duffy_geom],  # pyright: ignore[reportInvalidTypeForm]
    orth_s1: _LooptyArr[_LooptyFin[_n_orth_df], _T_duffy_geom],  # pyright: ignore[reportInvalidTypeForm]
    orth_l0: _LooptyArr[_LooptyFin[_n_orth_df], _T_duffy_geom],  # pyright: ignore[reportInvalidTypeForm]
    orth_l1: _LooptyArr[_LooptyFin[_n_orth_df], _T_duffy_geom],  # pyright: ignore[reportInvalidTypeForm]
    cone_u0: _LooptyArr[_LooptyFin[_n_node_df], _T_duffy_geom],  # pyright: ignore[reportInvalidTypeForm]
    cone_u1: _LooptyArr[_LooptyFin[_n_node_df], _T_duffy_geom],  # pyright: ignore[reportInvalidTypeForm]
    kw: _LooptyArr[_LooptyFin[_n_orth_df], _LooptyFin[_n_node_df], _T_duffy_acc],  # pyright: ignore[reportInvalidTypeForm]
    interp_nodes: _LooptyArr[_LooptyFin[q_ord], _T_duffy_geom],  # noqa: F821  # pyright: ignore[reportInvalidTypeForm, reportUndefinedVariable]
    bary_w: _LooptyArr[_LooptyFin[q_ord], _T_duffy_geom],  # noqa: F821  # pyright: ignore[reportInvalidTypeForm, reportUndefinedVariable]
    interp_tol: _T_duffy_geom,  # pyright: ignore[reportInvalidTypeForm]
    mode_i0: _LooptyArr[_LooptyFin[_n_tgt_df], _r_duffy_mode, _LooptyFin[q_ord]],  # noqa: F821  # pyright: ignore[reportInvalidTypeForm, reportUndefinedVariable]
    mode_i1: _LooptyArr[_LooptyFin[_n_tgt_df], _r_duffy_mode, _LooptyFin[q_ord]],  # noqa: F821  # pyright: ignore[reportInvalidTypeForm, reportUndefinedVariable]
    result: _LooptyArr[_LooptyFin[_n_tgt_df], _r_duffy_mode, _T_duffy_acc],  # pyright: ignore[reportInvalidTypeForm]
    *,
    q_ord: _LooptyConst[int] = 4,  # pyright: ignore[reportInvalidTypeForm]
):
    """Accumulate 2D Duffy barycentric Lagrange integrals per target."""
    for itgt in result.dom:
        for im in result.dom[itgt]:
            result[itgt, im] = 0.0
        b0 = _loopty_scratch(_LooptyFin[q_ord], _T_duffy_geom)
        b1 = _loopty_scratch(_LooptyFin[q_ord], _T_duffy_geom)
        d0_t = _loopty_let(decomp_0[itgt])
        d1_t = _loopty_let(decomp_1[itgt])
        for io in orth_ids.dom[itgt]:
            iorth = _loopty_let(orth_ids[itgt, io])
            s0 = _loopty_let(orth_s0[iorth])
            s1 = _loopty_let(orth_s1[iorth])
            l0 = _loopty_let(orth_l0[iorth])
            l1 = _loopty_let(orth_l1[iorth])
            for inode in cone_u0.dom:
                w = _loopty_let(kw[iorth, inode])
                q0 = _loopty_let(d0_t + s0 * l0 * cone_u0[inode])
                q1 = _loopty_let(d1_t + s1 * l1 * cone_u1[inode])
                hit0 = _loopty_let(
                    _loopty_reduce_sum(
                        _loopty_where(
                            _loopty_abs(q0 - interp_nodes[jq_r]) < interp_tol,
                            1.0,
                            0.0,
                        )
                        for jq_r in interp_nodes.dom
                    )
                )
                den0 = _loopty_let(
                    _loopty_reduce_sum(
                        _loopty_where(
                            _loopty_abs(q0 - interp_nodes[jq_r]) < interp_tol,
                            0.0,
                            bary_w[jq_r]
                            / _loopty_where(
                                _loopty_abs(q0 - interp_nodes[jq_r]) < interp_tol,
                                1.0,
                                q0 - interp_nodes[jq_r],
                            ),
                        )
                        for jq_r in interp_nodes.dom
                    )
                )
                hit1 = _loopty_let(
                    _loopty_reduce_sum(
                        _loopty_where(
                            _loopty_abs(q1 - interp_nodes[jq_r]) < interp_tol,
                            1.0,
                            0.0,
                        )
                        for jq_r in interp_nodes.dom
                    )
                )
                den1 = _loopty_let(
                    _loopty_reduce_sum(
                        _loopty_where(
                            _loopty_abs(q1 - interp_nodes[jq_r]) < interp_tol,
                            0.0,
                            bary_w[jq_r]
                            / _loopty_where(
                                _loopty_abs(q1 - interp_nodes[jq_r]) < interp_tol,
                                1.0,
                                q1 - interp_nodes[jq_r],
                            ),
                        )
                        for jq_r in interp_nodes.dom
                    )
                )
                for jq in interp_nodes.dom:
                    df0 = _loopty_let(q0 - interp_nodes[jq])
                    n0 = _loopty_let(_loopty_abs(df0) < interp_tol)
                    b0[jq] = _loopty_where(
                        hit0 > 0.0,
                        _loopty_where(n0, 1.0, 0.0),
                        (bary_w[jq] / _loopty_where(n0, 1.0, df0))
                        / _loopty_where(hit0 > 0.0, 1.0, den0),
                    )
                    df1 = _loopty_let(q1 - interp_nodes[jq])
                    n1 = _loopty_let(_loopty_abs(df1) < interp_tol)
                    b1[jq] = _loopty_where(
                        hit1 > 0.0,
                        _loopty_where(n1, 1.0, 0.0),
                        (bary_w[jq] / _loopty_where(n1, 1.0, df1))
                        / _loopty_where(hit1 > 0.0, 1.0, den1),
                    )
                for im in result.dom[itgt]:
                    m0 = _loopty_let(mode_i0[itgt, im])
                    m1 = _loopty_let(mode_i1[itgt, im])
                    result[itgt, im] += w * (b0[m0] * b1[m1])


@_loopty_kernel
def duffy_quad_accum_3d_kernel(
    decomp_0: _LooptyArr[_LooptyFin[_n_tgt_df], _T_duffy_geom],  # pyright: ignore[reportInvalidTypeForm]
    decomp_1: _LooptyArr[_LooptyFin[_n_tgt_df], _T_duffy_geom],  # pyright: ignore[reportInvalidTypeForm]
    decomp_2: _LooptyArr[_LooptyFin[_n_tgt_df], _T_duffy_geom],  # pyright: ignore[reportInvalidTypeForm]
    orth_ids: _LooptyArr[
        _LooptyFin[_n_tgt_df], _r_duffy_orth, _LooptyFin[_n_orth_df]
    ],  # pyright: ignore[reportInvalidTypeForm]
    orth_s0: _LooptyArr[_LooptyFin[_n_orth_df], _T_duffy_geom],  # pyright: ignore[reportInvalidTypeForm]
    orth_s1: _LooptyArr[_LooptyFin[_n_orth_df], _T_duffy_geom],  # pyright: ignore[reportInvalidTypeForm]
    orth_s2: _LooptyArr[_LooptyFin[_n_orth_df], _T_duffy_geom],  # pyright: ignore[reportInvalidTypeForm]
    orth_l0: _LooptyArr[_LooptyFin[_n_orth_df], _T_duffy_geom],  # pyright: ignore[reportInvalidTypeForm]
    orth_l1: _LooptyArr[_LooptyFin[_n_orth_df], _T_duffy_geom],  # pyright: ignore[reportInvalidTypeForm]
    orth_l2: _LooptyArr[_LooptyFin[_n_orth_df], _T_duffy_geom],  # pyright: ignore[reportInvalidTypeForm]
    cone_u0: _LooptyArr[_LooptyFin[_n_node_df], _T_duffy_geom],  # pyright: ignore[reportInvalidTypeForm]
    cone_u1: _LooptyArr[_LooptyFin[_n_node_df], _T_duffy_geom],  # pyright: ignore[reportInvalidTypeForm]
    cone_u2: _LooptyArr[_LooptyFin[_n_node_df], _T_duffy_geom],  # pyright: ignore[reportInvalidTypeForm]
    kw: _LooptyArr[_LooptyFin[_n_orth_df], _LooptyFin[_n_node_df], _T_duffy_acc],  # pyright: ignore[reportInvalidTypeForm]
    interp_nodes: _LooptyArr[_LooptyFin[q_ord], _T_duffy_geom],  # noqa: F821  # pyright: ignore[reportInvalidTypeForm, reportUndefinedVariable]
    bary_w: _LooptyArr[_LooptyFin[q_ord], _T_duffy_geom],  # noqa: F821  # pyright: ignore[reportInvalidTypeForm, reportUndefinedVariable]
    interp_tol: _T_duffy_geom,  # pyright: ignore[reportInvalidTypeForm]
    mode_i0: _LooptyArr[_LooptyFin[_n_tgt_df], _r_duffy_mode, _LooptyFin[q_ord]],  # noqa: F821  # pyright: ignore[reportInvalidTypeForm, reportUndefinedVariable]
    mode_i1: _LooptyArr[_LooptyFin[_n_tgt_df], _r_duffy_mode, _LooptyFin[q_ord]],  # noqa: F821  # pyright: ignore[reportInvalidTypeForm, reportUndefinedVariable]
    mode_i2: _LooptyArr[_LooptyFin[_n_tgt_df], _r_duffy_mode, _LooptyFin[q_ord]],  # noqa: F821  # pyright: ignore[reportInvalidTypeForm, reportUndefinedVariable]
    result: _LooptyArr[_LooptyFin[_n_tgt_df], _r_duffy_mode, _T_duffy_acc],  # pyright: ignore[reportInvalidTypeForm]
    *,
    q_ord: _LooptyConst[int] = 4,  # pyright: ignore[reportInvalidTypeForm]
):
    """Accumulate 3D Duffy barycentric Lagrange integrals per target."""
    for itgt in result.dom:
        for im in result.dom[itgt]:
            result[itgt, im] = 0.0
        b0 = _loopty_scratch(_LooptyFin[q_ord], _T_duffy_geom)
        b1 = _loopty_scratch(_LooptyFin[q_ord], _T_duffy_geom)
        b2 = _loopty_scratch(_LooptyFin[q_ord], _T_duffy_geom)
        d0_t = _loopty_let(decomp_0[itgt])
        d1_t = _loopty_let(decomp_1[itgt])
        d2_t = _loopty_let(decomp_2[itgt])
        for io in orth_ids.dom[itgt]:
            iorth = _loopty_let(orth_ids[itgt, io])
            s0 = _loopty_let(orth_s0[iorth])
            s1 = _loopty_let(orth_s1[iorth])
            s2 = _loopty_let(orth_s2[iorth])
            l0 = _loopty_let(orth_l0[iorth])
            l1 = _loopty_let(orth_l1[iorth])
            l2 = _loopty_let(orth_l2[iorth])
            for inode in cone_u0.dom:
                w = _loopty_let(kw[iorth, inode])
                q0 = _loopty_let(d0_t + s0 * l0 * cone_u0[inode])
                q1 = _loopty_let(d1_t + s1 * l1 * cone_u1[inode])
                q2 = _loopty_let(d2_t + s2 * l2 * cone_u2[inode])
                hit0 = _loopty_let(
                    _loopty_reduce_sum(
                        _loopty_where(
                            _loopty_abs(q0 - interp_nodes[jq_r]) < interp_tol,
                            1.0,
                            0.0,
                        )
                        for jq_r in interp_nodes.dom
                    )
                )
                den0 = _loopty_let(
                    _loopty_reduce_sum(
                        _loopty_where(
                            _loopty_abs(q0 - interp_nodes[jq_r]) < interp_tol,
                            0.0,
                            bary_w[jq_r]
                            / _loopty_where(
                                _loopty_abs(q0 - interp_nodes[jq_r]) < interp_tol,
                                1.0,
                                q0 - interp_nodes[jq_r],
                            ),
                        )
                        for jq_r in interp_nodes.dom
                    )
                )
                hit1 = _loopty_let(
                    _loopty_reduce_sum(
                        _loopty_where(
                            _loopty_abs(q1 - interp_nodes[jq_r]) < interp_tol,
                            1.0,
                            0.0,
                        )
                        for jq_r in interp_nodes.dom
                    )
                )
                den1 = _loopty_let(
                    _loopty_reduce_sum(
                        _loopty_where(
                            _loopty_abs(q1 - interp_nodes[jq_r]) < interp_tol,
                            0.0,
                            bary_w[jq_r]
                            / _loopty_where(
                                _loopty_abs(q1 - interp_nodes[jq_r]) < interp_tol,
                                1.0,
                                q1 - interp_nodes[jq_r],
                            ),
                        )
                        for jq_r in interp_nodes.dom
                    )
                )
                hit2 = _loopty_let(
                    _loopty_reduce_sum(
                        _loopty_where(
                            _loopty_abs(q2 - interp_nodes[jq_r]) < interp_tol,
                            1.0,
                            0.0,
                        )
                        for jq_r in interp_nodes.dom
                    )
                )
                den2 = _loopty_let(
                    _loopty_reduce_sum(
                        _loopty_where(
                            _loopty_abs(q2 - interp_nodes[jq_r]) < interp_tol,
                            0.0,
                            bary_w[jq_r]
                            / _loopty_where(
                                _loopty_abs(q2 - interp_nodes[jq_r]) < interp_tol,
                                1.0,
                                q2 - interp_nodes[jq_r],
                            ),
                        )
                        for jq_r in interp_nodes.dom
                    )
                )
                for jq in interp_nodes.dom:
                    df0 = _loopty_let(q0 - interp_nodes[jq])
                    n0 = _loopty_let(_loopty_abs(df0) < interp_tol)
                    b0[jq] = _loopty_where(
                        hit0 > 0.0,
                        _loopty_where(n0, 1.0, 0.0),
                        (bary_w[jq] / _loopty_where(n0, 1.0, df0))
                        / _loopty_where(hit0 > 0.0, 1.0, den0),
                    )
                    df1 = _loopty_let(q1 - interp_nodes[jq])
                    n1 = _loopty_let(_loopty_abs(df1) < interp_tol)
                    b1[jq] = _loopty_where(
                        hit1 > 0.0,
                        _loopty_where(n1, 1.0, 0.0),
                        (bary_w[jq] / _loopty_where(n1, 1.0, df1))
                        / _loopty_where(hit1 > 0.0, 1.0, den1),
                    )
                    df2 = _loopty_let(q2 - interp_nodes[jq])
                    n2 = _loopty_let(_loopty_abs(df2) < interp_tol)
                    b2[jq] = _loopty_where(
                        hit2 > 0.0,
                        _loopty_where(n2, 1.0, 0.0),
                        (bary_w[jq] / _loopty_where(n2, 1.0, df2))
                        / _loopty_where(hit2 > 0.0, 1.0, den2),
                    )
                for im in result.dom[itgt]:
                    m0 = _loopty_let(mode_i0[itgt, im])
                    m1 = _loopty_let(mode_i1[itgt, im])
                    m2 = _loopty_let(mode_i2[itgt, im])
                    result[itgt, im] += w * (b0[m0] * b1[m1] * b2[m2])


_DUFFY_LOOPTY_KERNELS = {
    "const": duffy_quad_accum_const_kernel,
    1: duffy_quad_accum_1d_kernel,
    2: duffy_quad_accum_2d_kernel,
    3: duffy_quad_accum_3d_kernel,
}


def duffy_quad_accum_schedule(
    dim: int,
    quad_order: int,
    geom_dtype_str: str = "<f8",
    acc_dtype_str: str = "<f8",
    *,
    target: str = "c",
):
    """Build a multi-target Loopty :class:`~loopty.Schedule` for Duffy accum."""
    from loopty import Schedule

    key = (
        int(dim),
        int(quad_order),
        str(geom_dtype_str),
        str(acc_dtype_str),
        str(target),
    )
    cached = _FUSED_DUFFY_SCHEDULE_CACHE.get(key)
    if cached is not None:
        return cached
    g_dt = np.dtype(geom_dtype_str)
    a_dt = np.dtype(acc_dtype_str)
    if int(quad_order) == 1:
        kern = _DUFFY_LOOPTY_KERNELS["const"].specialize(T_duffy_acc=a_dt)
    else:
        kern = _DUFFY_LOOPTY_KERNELS[int(dim)].specialize(
            T_duffy_geom=g_dt, T_duffy_acc=a_dt, q_ord=int(quad_order)
        )
    sched = Schedule(kern, target=target)
    if a_dt.kind == "c":
        sched = sched.split_complex()
    if target == "c":
        sched = sched.parallel(sched.loop("itgt")).with_host_isa()
    elif target == "opencl":
        sched = sched.on_groups(sched.loop("itgt"), axis=0)
    _FUSED_DUFFY_SCHEDULE_CACHE[key] = sched
    return sched


def _compile_duffy_quad_accum_native_c(
    dim: int,
    quad_order: int,
    geom_dtype_str: str,
    acc_dtype_str: str,
):
    """Compile and cache the Native-C Duffy quadrature accumulation kernel."""
    from volumential._runtime.native_c_backend import compile_native_c_schedule

    key = (int(dim), int(quad_order), str(geom_dtype_str), str(acc_dtype_str))
    cached = _DUFFY_NATIVE_C_CACHE.get(key)
    if cached is not None:
        return cached
    sched = duffy_quad_accum_schedule(
        dim, quad_order, geom_dtype_str, acc_dtype_str, target="c"
    )
    compiled = compile_native_c_schedule(sched)
    _DUFFY_NATIVE_C_CACHE[key] = compiled
    return compiled


def _get_duffy_kernel_evaluator(integral_knl, dim: int, kernel_kwargs):
    """Return a cached vectorized callable evaluating *integral_knl*."""
    kw_items = tuple(sorted((str(k), v) for k, v in (kernel_kwargs or {}).items()))
    key = (_kernel_repr_cached(integral_knl), int(dim), kw_items)
    cached = _DUFFY_KERNEL_LAMBDA_CACHE.get(key)
    if cached is not None:
        return cached
    fn = _resolve_table_attr("sumpy_kernel_to_lambda", sumpy_kernel_to_lambda)(
        integral_knl,
        fallback_dim=dim,
        parameter_values=dict(kw_items) if kw_items else None,
    )
    _DUFFY_KERNEL_LAMBDA_CACHE[key] = fn
    return fn
