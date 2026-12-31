# SPDX-License-Identifier: MIT
# pyright: reportInvalidTypeForm=false, reportUndefinedVariable=false
# pyright: reportInvalidTypeArguments=false
"""Idiomatic Loopty Duffy quadrature accumulation ``@kernel`` definitions."""

from __future__ import annotations

import numpy as np
from loopty import (
    Arr,
    Const,
    DType,
    Fin,
    Ragged,
    dims,
    kernel,
    let,
    reduce_sum,
    scratch,
)
from loopty.math import abs as l_abs, where

from volumential.tables.table import _helpers as _h


_n_tgt_df, _n_orth_df, _n_node_df = dims("n_tgt_df n_orth_df n_node_df")
_r_duffy_orth, _r_duffy_mode = Ragged("duffy_orth"), Ragged("duffy_mode")
_T_duffy_geom, _T_duffy_acc = DType("T_duffy_geom"), DType("T_duffy_acc")


def _bl(d, s, el, u, xi, bw, tol, out_b):
    """Evaluate 1D barycentric Lagrange basis at ``d + s*el*u`` into *out_b*."""
    q = let(d + s * el * u)
    hit = let(reduce_sum(where(l_abs(q - xi[j]) < tol, 1.0, 0.0) for j in xi.dom))
    den = let(
        reduce_sum(
            where(
                l_abs(q - xi[j]) < tol, 0.0,
                bw[j] / where(l_abs(q - xi[j]) < tol, 1.0, q - xi[j]),
            )
            for j in xi.dom
        )
    )
    for jq in xi.dom:
        df = let(q - xi[jq])
        near = let(l_abs(df) < tol)
        out_b[jq] = where(
            hit > 0.0, where(near, 1.0, 0.0),
            (bw[jq] / where(near, 1.0, df)) / where(hit > 0.0, 1.0, den),
        )


@kernel
def duffy_quad_accum_const_kernel(
    orth_ids: Arr[Fin[_n_tgt_df], _r_duffy_orth, Fin[_n_orth_df]],
    kw: Arr[Fin[_n_orth_df], Fin[_n_node_df], _T_duffy_acc],
    result: Arr[Fin[_n_tgt_df], _r_duffy_mode, _T_duffy_acc],
):
    """Accumulate weighted Duffy quadrature values for ``quad_order == 1``."""
    for itgt in result.dom:
        for im in result.dom[itgt]:
            result[itgt, im] = 0.0
        for io in orth_ids.dom[itgt]:
            iorth = let(orth_ids[itgt, io])
            for inode in kw.dom[0]:
                w = let(kw[iorth, inode])
                for im in result.dom[itgt]:
                    result[itgt, im] += w


@kernel
def duffy_quad_accum_1d_kernel(
    decomp_0: Arr[Fin[_n_tgt_df], _T_duffy_geom],
    orth_ids: Arr[Fin[_n_tgt_df], _r_duffy_orth, Fin[_n_orth_df]],
    orth_s0: Arr[Fin[_n_orth_df], _T_duffy_geom],
    orth_l0: Arr[Fin[_n_orth_df], _T_duffy_geom],
    cone_u0: Arr[Fin[_n_node_df], _T_duffy_geom],
    kw: Arr[Fin[_n_orth_df], Fin[_n_node_df], _T_duffy_acc],
    interp_nodes: Arr[Fin[q_ord], _T_duffy_geom],  # noqa: F821
    bary_w: Arr[Fin[q_ord], _T_duffy_geom],  # noqa: F821
    interp_tol: _T_duffy_geom,
    mode_i0: Arr[Fin[_n_tgt_df], _r_duffy_mode, Fin[q_ord]],  # noqa: F821
    result: Arr[Fin[_n_tgt_df], _r_duffy_mode, _T_duffy_acc],
    *,
    q_ord: Const[int] = 4,
):
    """Accumulate 1D Duffy barycentric Lagrange integrals per target."""
    for itgt in result.dom:
        for im in result.dom[itgt]:
            result[itgt, im] = 0.0
        b0, d0 = scratch(Fin[q_ord], _T_duffy_geom), let(decomp_0[itgt])
        for io in orth_ids.dom[itgt]:
            iorth = let(orth_ids[itgt, io])
            s0, l0 = let(orth_s0[iorth]), let(orth_l0[iorth])
            for inode in cone_u0.dom:
                w = let(kw[iorth, inode])
                _bl(d0, s0, l0, cone_u0[inode], interp_nodes, bary_w, interp_tol, b0)
                for im in result.dom[itgt]:
                    result[itgt, im] += w * b0[let(mode_i0[itgt, im])]


@kernel
def duffy_quad_accum_2d_kernel(
    decomp_0: Arr[Fin[_n_tgt_df], _T_duffy_geom],
    decomp_1: Arr[Fin[_n_tgt_df], _T_duffy_geom],
    orth_ids: Arr[Fin[_n_tgt_df], _r_duffy_orth, Fin[_n_orth_df]],
    orth_s0: Arr[Fin[_n_orth_df], _T_duffy_geom],
    orth_s1: Arr[Fin[_n_orth_df], _T_duffy_geom],
    orth_l0: Arr[Fin[_n_orth_df], _T_duffy_geom],
    orth_l1: Arr[Fin[_n_orth_df], _T_duffy_geom],
    cone_u0: Arr[Fin[_n_node_df], _T_duffy_geom],
    cone_u1: Arr[Fin[_n_node_df], _T_duffy_geom],
    kw: Arr[Fin[_n_orth_df], Fin[_n_node_df], _T_duffy_acc],
    interp_nodes: Arr[Fin[q_ord], _T_duffy_geom],  # noqa: F821
    bary_w: Arr[Fin[q_ord], _T_duffy_geom],  # noqa: F821
    interp_tol: _T_duffy_geom,
    mode_i0: Arr[Fin[_n_tgt_df], _r_duffy_mode, Fin[q_ord]],  # noqa: F821
    mode_i1: Arr[Fin[_n_tgt_df], _r_duffy_mode, Fin[q_ord]],  # noqa: F821
    result: Arr[Fin[_n_tgt_df], _r_duffy_mode, _T_duffy_acc],
    *,
    q_ord: Const[int] = 4,
):
    """Accumulate 2D Duffy barycentric Lagrange integrals per target."""
    for itgt in result.dom:
        for im in result.dom[itgt]:
            result[itgt, im] = 0.0
        b0 = scratch(Fin[q_ord], _T_duffy_geom)
        b1 = scratch(Fin[q_ord], _T_duffy_geom)
        d0, d1 = let(decomp_0[itgt]), let(decomp_1[itgt])
        for io in orth_ids.dom[itgt]:
            iorth = let(orth_ids[itgt, io])
            s0, s1 = let(orth_s0[iorth]), let(orth_s1[iorth])
            l0, l1 = let(orth_l0[iorth]), let(orth_l1[iorth])
            for inode in cone_u0.dom:
                w = let(kw[iorth, inode])
                _bl(d0, s0, l0, cone_u0[inode], interp_nodes, bary_w, interp_tol, b0)
                _bl(d1, s1, l1, cone_u1[inode], interp_nodes, bary_w, interp_tol, b1)
                for im in result.dom[itgt]:
                    m0, m1 = let(mode_i0[itgt, im]), let(mode_i1[itgt, im])
                    result[itgt, im] += w * (b0[m0] * b1[m1])


@kernel
def duffy_quad_accum_3d_kernel(
    decomp_0: Arr[Fin[_n_tgt_df], _T_duffy_geom],
    decomp_1: Arr[Fin[_n_tgt_df], _T_duffy_geom],
    decomp_2: Arr[Fin[_n_tgt_df], _T_duffy_geom],
    orth_ids: Arr[Fin[_n_tgt_df], _r_duffy_orth, Fin[_n_orth_df]],
    orth_s0: Arr[Fin[_n_orth_df], _T_duffy_geom],
    orth_s1: Arr[Fin[_n_orth_df], _T_duffy_geom],
    orth_s2: Arr[Fin[_n_orth_df], _T_duffy_geom],
    orth_l0: Arr[Fin[_n_orth_df], _T_duffy_geom],
    orth_l1: Arr[Fin[_n_orth_df], _T_duffy_geom],
    orth_l2: Arr[Fin[_n_orth_df], _T_duffy_geom],
    cone_u0: Arr[Fin[_n_node_df], _T_duffy_geom],
    cone_u1: Arr[Fin[_n_node_df], _T_duffy_geom],
    cone_u2: Arr[Fin[_n_node_df], _T_duffy_geom],
    kw: Arr[Fin[_n_orth_df], Fin[_n_node_df], _T_duffy_acc],
    interp_nodes: Arr[Fin[q_ord], _T_duffy_geom],  # noqa: F821
    bary_w: Arr[Fin[q_ord], _T_duffy_geom],  # noqa: F821
    interp_tol: _T_duffy_geom,
    mode_i0: Arr[Fin[_n_tgt_df], _r_duffy_mode, Fin[q_ord]],  # noqa: F821
    mode_i1: Arr[Fin[_n_tgt_df], _r_duffy_mode, Fin[q_ord]],  # noqa: F821
    mode_i2: Arr[Fin[_n_tgt_df], _r_duffy_mode, Fin[q_ord]],  # noqa: F821
    result: Arr[Fin[_n_tgt_df], _r_duffy_mode, _T_duffy_acc],
    *,
    q_ord: Const[int] = 4,
):
    """Accumulate 3D Duffy barycentric Lagrange integrals per target."""
    for itgt in result.dom:
        for im in result.dom[itgt]:
            result[itgt, im] = 0.0
        b0 = scratch(Fin[q_ord], _T_duffy_geom)
        b1 = scratch(Fin[q_ord], _T_duffy_geom)
        b2 = scratch(Fin[q_ord], _T_duffy_geom)
        d0, d1, d2 = let(decomp_0[itgt]), let(decomp_1[itgt]), let(decomp_2[itgt])
        for io in orth_ids.dom[itgt]:
            iorth = let(orth_ids[itgt, io])
            s0, s1 = let(orth_s0[iorth]), let(orth_s1[iorth])
            s2, l0 = let(orth_s2[iorth]), let(orth_l0[iorth])
            l1, l2 = let(orth_l1[iorth]), let(orth_l2[iorth])
            for inode in cone_u0.dom:
                w = let(kw[iorth, inode])
                _bl(d0, s0, l0, cone_u0[inode], interp_nodes, bary_w, interp_tol, b0)
                _bl(d1, s1, l1, cone_u1[inode], interp_nodes, bary_w, interp_tol, b1)
                _bl(d2, s2, l2, cone_u2[inode], interp_nodes, bary_w, interp_tol, b2)
                for im in result.dom[itgt]:
                    m0 = let(mode_i0[itgt, im])
                    m1, m2 = let(mode_i1[itgt, im]), let(mode_i2[itgt, im])
                    result[itgt, im] += w * (b0[m0] * b1[m1] * b2[m2])


_DUFFY_LOOPTY_KERNELS = {
    "const": duffy_quad_accum_const_kernel,
    1: duffy_quad_accum_1d_kernel,
    2: duffy_quad_accum_2d_kernel,
    3: duffy_quad_accum_3d_kernel,
}


def _cached(store, key, fn):
    """Fetch *key* from *store* or populate via *fn()*."""
    if (hit := store.get(key)) is not None:
        return hit
    store[key] = (val := fn())
    return val


def duffy_quad_accum_schedule(
    dim: int, quad_order: int, geom_dtype_str: str = "<f8",
    acc_dtype_str: str = "<f8", *, target: str = "c",
):
    """Build a multi-target Loopty :class:`~loopty.Schedule` for Duffy accum."""
    from loopty import Schedule

    key = (int(dim), int(quad_order), geom_dtype_str, acc_dtype_str, target)

    def _make():
        g_dt, a_dt = np.dtype(geom_dtype_str), np.dtype(acc_dtype_str)
        kern = (
            _DUFFY_LOOPTY_KERNELS["const"].specialize(T_duffy_acc=a_dt)
            if int(quad_order) == 1
            else _DUFFY_LOOPTY_KERNELS[int(dim)].specialize(
                T_duffy_geom=g_dt, T_duffy_acc=a_dt, q_ord=int(quad_order)
            )
        )
        sched = Schedule(kern, target=target)
        sched = sched.split_complex() if a_dt.kind == "c" else sched
        if target == "c":
            return sched.parallel(sched.loop("itgt")).with_host_isa()
        if target == "opencl":
            return sched.on_groups(sched.loop("itgt"), axis=0)
        return sched

    return _cached(_h._FUSED_DUFFY_SCHEDULE_CACHE, key, _make)


def _compile_duffy_quad_accum_native_c(
    dim: int, quad_order: int, geom_dtype_str: str, acc_dtype_str: str
):
    """Compile and cache the Native-C Duffy quadrature accumulation kernel."""
    from volumential._runtime.native_c_backend import compile_native_c_schedule

    key = (int(dim), int(quad_order), str(geom_dtype_str), str(acc_dtype_str))
    return _cached(
        _h._DUFFY_NATIVE_C_CACHE, key,
        lambda: compile_native_c_schedule(
            duffy_quad_accum_schedule(
                dim, quad_order, geom_dtype_str, acc_dtype_str, target="c"
            )
        ),
    )


def _get_duffy_kernel_evaluator(integral_knl, dim: int, kernel_kwargs):
    """Return a cached vectorized callable evaluating *integral_knl*."""
    kw = tuple(sorted((str(k), v) for k, v in (kernel_kwargs or {}).items()))
    key = (_h._kernel_repr_cached(integral_knl), int(dim), kw)
    fn = _h._knl_to_lambda()
    return _cached(
        _h._DUFFY_KERNEL_LAMBDA_CACHE, key,
        lambda: fn(
            integral_knl, fallback_dim=dim, parameter_values=dict(kw) or None
        ),
    )
