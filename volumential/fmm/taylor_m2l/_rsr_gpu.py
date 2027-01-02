# SPDX-License-Identifier: MIT
# pyright: reportInvalidTypeArguments=false, reportInvalidTypeForm=false, reportGeneralTypeIssues=false, reportUndefinedVariable=false
# ruff: noqa: F821
"""GPU OpenCL/CUDA ``__local`` Fused Cyclic ``C · T_z`` RSR M2M & L2L kernels."""

from __future__ import annotations

from functools import lru_cache
from types import SimpleNamespace
from typing import TYPE_CHECKING, Any
from weakref import WeakKeyDictionary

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
    reduce_sum,
    scratch,
)
from loopty.math import where

from volumential._runtime.device import inner_opencl_context, to_host
from volumential.fmm.taylor_m2l.kernels._launch import _require_pyopencl
from volumential.fmm.taylor_m2l.rsr_m2m import RSROperators, SO3BasisSpec


if TYPE_CHECKING:
    import pyopencl as cl
    import pyopencl.array

MAX_GPU_CYCLIC_ORDER_MID: int = 48

_n_par_g, _n_ch_box_g, _n_par_box_g, _n_mc_g, _n_mp_g = dims(
    "n_par_g n_ch_box_g n_par_box_g n_mc_g n_mp_g"
)
_oct_ch_g = Ragged("oct_ch_g")
_T_g = DType("T_g", default=Real, kind="floating")


def _w_term(w0: Any, w1: Any, x: Any, a: Any, b: Any, k: Any, *pfx: Any) -> Any:
    return (
        w0[k, a, b] * where(a >= b, x[*pfx, a, k], x[*pfx, b, k])
        + w1[k, a, b] * where(a >= b, x[*pfx, k, a], x[*pfx, k, b])
    )


def _t_pair(
    tf: Any, x0: Any, x1: Any, s_o: Any, s_i: Any, a: Any, b: Any, k: Any,
    p0: tuple[Any, ...], p1: tuple[Any, ...],
) -> Any:
    return tf[k, a, b] * where(
        a >= b,
        x0[*p0, k, b] + (s_o[a, b] * s_i[k, b]) * x1[*p1, k, b],
        x0[*p0, a, k] + (s_o[a, b] * s_i[a, k]) * x1[*p1, a, k],
    )


def _s01(flag: Any, tbl: Any, i: Any, j: Any) -> Any:
    return where(flag == 0, 1.0, tbl[i, j])


@kernel
def taylor_rsr_cyclic_m2m_gpu_kernel(
    mpole_child: Arr[Fin[_n_ch_box_g], Fin[_n_mc_g], _T_g],
    child_ids: Arr[Fin[_n_par_g], Fin[2], Fin[4], Fin[_n_ch_box_g]],
    child_valid: Arr[Fin[_n_par_g], Fin[2], Fin[4], _T_g],
    ch_fold_idx: Arr[Fin[P_MID], Fin[P_MID], Fin[_n_mc_g]],
    ch_fold_sz: Arr[Fin[P_MID], Fin[P_MID], _T_g],
    mid_fold_sz: Arr[Fin[P_MID], Fin[P_MID], _T_g],
    par_fold_sz: Arr[Fin[P_PAR], Fin[P_PAR], _T_g],
    t1_fold: Arr[Fin[P_CH], Fin[P_MID], Fin[P_MID], _T_g],
    t2_fold: Arr[Fin[P_MID], Fin[P_MID], Fin[P_MID], _T_g],
    t3_fold: Arr[Fin[P_MID], Fin[P_PAR], Fin[P_PAR], _T_g],
    wm_t_c0: Arr[Fin[P_MID], Fin[P_MID], Fin[P_MID], _T_g],
    wm_t_c1: Arr[Fin[P_MID], Fin[P_MID], Fin[P_MID], _T_g],
    wp_t_c0: Arr[Fin[P_PAR], Fin[P_PAR], Fin[P_PAR], _T_g],
    wp_t_c1: Arr[Fin[P_PAR], Fin[P_PAR], Fin[P_PAR], _T_g],
    par_fold_idx: Arr[Fin[P_PAR], Fin[P_PAR], Distinct[Fin[_n_mp_g]]],
    dst_parent: Arr[Fin[_n_par_g], Distinct[Fin[_n_par_box_g]]],
    mpole_parent: Arr[Fin[_n_par_box_g], Fin[_n_mp_g], _T_g],
    *, P_CH: Const[int] = 19, P_MID: Const[int] = 19, P_PAR: Const[int] = 19,  # noqa: N803
):
    """Single-kernel ``__local`` Fused Cyclic ``8 -> 4 -> 2 -> 1`` RSR M2M."""
    u1 = scratch((child_ids.dom, 4, P_MID, P_MID), dtype=_T_g)
    w1 = scratch((child_ids.dom, 4, P_MID, P_MID), dtype=_T_g)
    t2 = scratch((child_ids.dom, 2, P_MID, P_MID), dtype=_T_g)
    ux = scratch((child_ids.dom, 2, P_MID, P_MID), dtype=_T_g)
    tx = scratch((child_ids.dom, P_PAR, P_PAR), dtype=_T_g)
    for p in child_ids.dom:
        for q0 in u1.dom[p]:
            cp, cn = child_ids[p, 0, q0], child_ids[p, 1, q0]
            vp, vn = child_valid[p, 0, q0], child_valid[p, 1, q0]
            for a0 in u1.dom[p, q0]:
                for b0 in u1.dom[p, q0, a0]:
                    u1[p, q0, a0, b0] = reduce_sum(
                        t1_fold[k0, a0, b0] * where(
                            a0 >= b0,
                            vp * mpole_child[cp, ch_fold_idx[k0, b0]]
                            + (mid_fold_sz[a0, b0] * ch_fold_sz[k0, b0])
                            * (vn * mpole_child[cn, ch_fold_idx[k0, b0]]),
                            vp * mpole_child[cp, ch_fold_idx[a0, k0]]
                            + (mid_fold_sz[a0, b0] * ch_fold_sz[a0, k0])
                            * (vn * mpole_child[cn, ch_fold_idx[a0, k0]]),
                        ) for k0 in t1_fold.dom
                    )
        for q1 in w1.dom[p]:
            for a1 in w1.dom[p, q1]:
                for b1 in w1.dom[p, q1, a1]:
                    w1[p, q1, a1, b1] = reduce_sum(
                        _w_term(wm_t_c0, wm_t_c1, u1, a1, b1, k1, p, q1)
                        for k1 in wm_t_c0.dom
                    )
        for sx2 in t2.dom[p]:
            for a2 in t2.dom[p, sx2]:
                for b2 in t2.dom[p, sx2, a2]:
                    t2[p, sx2, a2, b2] = reduce_sum(
                        _t_pair(
                            t2_fold, w1, w1, mid_fold_sz, mid_fold_sz,
                            a2, b2, k2, (p, sx2), (p, sx2 + 2),
                        ) for k2 in t2_fold.dom
                    )
        for sx3 in ux.dom[p]:
            for a3 in ux.dom[p, sx3]:
                for b3 in ux.dom[p, sx3, a3]:
                    ux[p, sx3, a3, b3] = reduce_sum(
                        _w_term(wm_t_c0, wm_t_c1, t2, a3, b3, k3, p, sx3)
                        for k3 in wm_t_c0.dom
                    )
        for a4 in tx.dom[p]:
            for b4 in tx.dom[p, a4]:
                tx[p, a4, b4] = reduce_sum(
                    _t_pair(
                        t3_fold, ux, ux, par_fold_sz, mid_fold_sz,
                        a4, b4, k4, (p, 0), (p, 1),
                    ) for k4 in t3_fold.dom
                )
        dp = dst_parent[p]
        for a5 in par_fold_idx.dom:
            for b5 in par_fold_idx.dom[a5]:
                mpole_parent[dp, par_fold_idx[a5, b5]] += reduce_sum(
                    _w_term(wp_t_c0, wp_t_c1, tx, a5, b5, k5, p)
                    for k5 in wp_t_c0.dom
                )


@kernel
def taylor_rsr_cyclic_l2l_gpu_kernel(
    loc_parent: Arr[Fin[_n_par_box_g], Fin[_n_mp_g], _T_g],
    src_parent: Arr[Fin[_n_par_g], Fin[_n_par_box_g]],
    par_fold_idx: Arr[Fin[P_PAR], Fin[P_PAR], Fin[_n_mp_g]],
    par_fold_idx_t: Arr[Fin[P_PAR], Fin[P_PAR], Fin[_n_mp_g]],
    par_fold_sz: Arr[Fin[P_PAR], Fin[P_PAR], _T_g],
    mid_fold_sz: Arr[Fin[P_MID], Fin[P_MID], _T_g],
    ch_fold_sz: Arr[Fin[P_CH], Fin[P_CH], _T_g],
    wp_c0: Arr[Fin[P_PAR], Fin[P_PAR], Fin[P_PAR], _T_g],
    wp_c1: Arr[Fin[P_PAR], Fin[P_PAR], Fin[P_PAR], _T_g],
    wm_c0: Arr[Fin[P_MID], Fin[P_MID], Fin[P_MID], _T_g],
    wm_c1: Arr[Fin[P_MID], Fin[P_MID], Fin[P_MID], _T_g],
    t3_tr_fold: Arr[Fin[P_PAR], Fin[P_MID], Fin[P_MID], _T_g],
    t2_tr_fold: Arr[Fin[P_MID], Fin[P_MID], Fin[P_MID], _T_g],
    t1_tr_fold: Arr[Fin[P_MID], Fin[P_CH], Fin[P_CH], _T_g],
    ch_fold_idx: Arr[Fin[P_CH], Fin[P_CH], Distinct[Fin[_n_mc_g]]],
    par_child_dst: Arr[Fin[_n_par_g], _oct_ch_g, Distinct[Fin[_n_ch_box_g]]],
    par_child_q: Arr[Fin[_n_par_g], _oct_ch_g, Fin[4]],
    par_child_sz: Arr[Fin[_n_par_g], _oct_ch_g, Fin[2]],
    loc_child: Arr[Fin[_n_ch_box_g], Fin[_n_mc_g], _T_g],
    *, P_CH: Const[int] = 19, P_MID: Const[int] = 19, P_PAR: Const[int] = 19,  # noqa: N803
):
    """Single-kernel ``__local`` Fused Cyclic ``1 -> 2 -> 4 -> 8`` RSR L2L."""
    v0 = scratch((src_parent.dom, P_PAR, P_PAR), dtype=_T_g)
    vx = scratch((src_parent.dom, 2, P_MID, P_MID), dtype=_T_g)
    vy_in = scratch((src_parent.dom, 2, P_MID, P_MID), dtype=_T_g)
    vy = scratch((src_parent.dom, 4, P_MID, P_MID), dtype=_T_g)
    vz_in = scratch((src_parent.dom, 4, P_MID, P_MID), dtype=_T_g)
    for p in src_parent.dom:
        sp = src_parent[p]
        for a0 in v0.dom[p]:
            for b0 in v0.dom[p, a0]:
                v0[p, a0, b0] = reduce_sum(
                    wp_c0[k0, a0, b0] * loc_parent[
                        sp, par_fold_idx[a0, k0] if a0 >= b0
                        else par_fold_idx_t[k0, b0],
                    ] + wp_c1[k0, a0, b0] * loc_parent[
                        sp, par_fold_idx[k0, a0] if a0 >= b0
                        else par_fold_idx[k0, b0],
                    ] for k0 in wp_c0.dom
                )
        for sx1 in vx.dom[p]:
            for a1 in vx.dom[p, sx1]:
                for b1 in vx.dom[p, sx1, a1]:
                    vx[p, sx1, a1, b1] = _s01(sx1, mid_fold_sz, a1, b1) * reduce_sum(
                        t3_tr_fold[k1, a1, b1] * (
                            _s01(sx1, par_fold_sz, k1, b1) * v0[p, k1, b1]
                            if (a1 >= b1 and b1 < P_PAR)
                            else (
                                _s01(sx1, par_fold_sz, a1, k1) * v0[p, a1, k1]
                                if (a1 < b1 and a1 < P_PAR) else 0.0
                            )
                        ) for k1 in t3_tr_fold.dom
                    )
        for sx2 in vy_in.dom[p]:
            for a2 in vy_in.dom[p, sx2]:
                for b2 in vy_in.dom[p, sx2, a2]:
                    vy_in[p, sx2, a2, b2] = reduce_sum(
                        _w_term(wm_c0, wm_c1, vx, a2, b2, k2, p, sx2)
                        for k2 in wm_c0.dom
                    )
        for sx3 in vy_in.dom[p]:
            for sy3 in vx.dom[p]:
                for a3 in vy.dom[p, 0]:
                    for b3 in vy.dom[p, 0, a3]:
                        vy[p, sx3 + 2 * sy3, a3, b3] = (
                            _s01(sy3, mid_fold_sz, a3, b3) * reduce_sum(
                                t2_tr_fold[k3, a3, b3] * where(
                                    a3 >= b3,
                                    _s01(sy3, mid_fold_sz, k3, b3)
                                    * vy_in[p, sx3, k3, b3],
                                    _s01(sy3, mid_fold_sz, a3, k3)
                                    * vy_in[p, sx3, a3, k3],
                                ) for k3 in t2_tr_fold.dom
                            )
                        )
        for q4 in vz_in.dom[p]:
            for a4 in vz_in.dom[p, q4]:
                for b4 in vz_in.dom[p, q4, a4]:
                    vz_in[p, q4, a4, b4] = reduce_sum(
                        _w_term(wm_c0, wm_c1, vy, a4, b4, k4, p, q4)
                        for k4 in wm_c0.dom
                    )
        for a5 in ch_fold_idx.dom:
            for b5 in ch_fold_idx.dom[a5]:
                for ic in par_child_dst.dom[p]:
                    dst_c = par_child_dst[p, ic]
                    q_c, sz_c = par_child_q[p, ic], par_child_sz[p, ic]
                    loc_child[dst_c, ch_fold_idx[a5, b5]] += (
                        _s01(sz_c, ch_fold_sz, a5, b5) * reduce_sum(
                            t1_tr_fold[k5, a5, b5] * where(
                                a5 >= b5,
                                _s01(sz_c, mid_fold_sz, k5, b5) * sum(
                                    where(q_c == qv, 1.0, 0.0)
                                    * vz_in[p, qv, k5, b5] for qv in range(4)
                                ),
                                _s01(sz_c, mid_fold_sz, a5, k5) * sum(
                                    where(q_c == qv, 1.0, 0.0)
                                    * vz_in[p, qv, a5, k5] for qv in range(4)
                                ),
                            ) for k5 in t1_tr_fold.dom
                        )
                    )


def _rsr_gpu_schedule(
    kind: str, order_ch: int, order_mid: int, order_par: int,
    dtype: Any, target: str, device_kind: str,
) -> Schedule:
    p_ch, p_mid, p_par = int(order_ch) + 1, int(order_mid) + 1, int(order_par) + 1
    is_m = kind == "m2m"
    kern = (
        taylor_rsr_cyclic_m2m_gpu_kernel if is_m
        else taylor_rsr_cyclic_l2l_gpu_kernel
    )
    k = kern.specialize(T_g=np.dtype(dtype), P_CH=p_ch, P_MID=p_mid, P_PAR=p_par)
    s = Schedule(k, target=target)
    for nm in (("u1", "w1", "t2", "ux") if is_m else ("vx", "vy_in", "vy", "vz_in")):
        s = s.contract(getattr(k, nm), lambda p, q, a, b: (q, a, b), memory="local")
    s = s.contract(
        getattr(k, "tx" if is_m else "v0"), lambda p, a, b: (a, b), memory="local"
    )
    if device_kind == "cpu":
        return s.on_groups(k.p, axis=0)
    p_dim = min(p_mid, p_par) if is_m else min(p_ch, p_mid, p_par)
    wg_b = min(32, max(1, p_dim))
    wg_a = min(p_dim, max(1, 256 // wg_b))
    bs, as_ = (
        tuple(getattr(k, f"b{i}") for i in range(6)),
        tuple(getattr(k, f"a{i}") for i in range(6)),
    )
    for lp in bs:
        s = s.split(lp, wg_b)
    for lp in as_:
        s = s.split(lp, wg_a)
    return (
        s.on_groups(k.p, axis=0)
        .on_items(*(lp.inner for lp in bs), axis=0)
        .on_items(*(lp.inner for lp in as_), axis=1)
    )


@lru_cache(maxsize=64)
def taylor_rsr_cyclic_m2m_gpu_schedule(
    order_ch: int, order_mid: int, order_par: int, *,
    dtype: Any = np.float64, target: str = "opencl", device_kind: str = "gpu",
) -> Schedule:
    """Return checked OpenCL/CUDA ``Schedule`` for fused cyclic RSR M2M."""
    return _rsr_gpu_schedule(
        "m2m", order_ch, order_mid, order_par, dtype, target, device_kind
    )


@lru_cache(maxsize=64)
def taylor_rsr_cyclic_l2l_gpu_schedule(
    order_ch: int, order_mid: int, order_par: int, *,
    dtype: Any = np.float64, target: str = "opencl", device_kind: str = "gpu",
) -> Schedule:
    """Return checked OpenCL/CUDA ``Schedule`` for fused cyclic RSR L2L."""
    return _rsr_gpu_schedule(
        "l2l", order_ch, order_mid, order_par, dtype, target, device_kind
    )


def _fold_basis_tables(
    basis: SO3BasisSpec, dtype: np.dtype[Any]
) -> tuple[np.ndarray, np.ndarray]:
    p1 = basis.order + 1
    a, b = np.meshgrid(np.arange(p1), np.arange(p1), indexing="ij")
    low = a >= b
    ell, m, cs = np.where(low, a, b), np.where(low, b, a + 1), np.where(low, 0, 1)
    idx = ell * ell + np.where(m == 0, 0, 2 * m - 1 + cs)
    sz = np.where(((ell - m) & 1) != 0, -1.0, 1.0)
    return np.ascontiguousarray(idx, np.int32), np.ascontiguousarray(sz, dtype)


def _fold_axial_t_tables(
    blocks_by_m: tuple[np.ndarray, ...], p_out: int, p_in: int, dtype: np.dtype[Any]
) -> tuple[np.ndarray, np.ndarray]:
    tm, tl = np.zeros((p_in + 1, p_out + 1, p_out + 1)), np.zeros(
        (p_out + 1, p_in + 1, p_in + 1)
    )
    for m in range(min(p_out, p_in) + 1):
        zm = blocks_by_m[m]
        tm[m:, m:, m], tl[m:, m:, m] = zm.T, zm
        if m >= 1:
            tm[m:, m - 1, m:], tl[m:, m - 1, m:] = zm.T, zm
    return np.ascontiguousarray(tm, dtype), np.ascontiguousarray(tl, dtype)


def _fold_cyclic_w_tables(
    w_blocks_by_l: tuple[np.ndarray, ...], order: int, dtype: np.dtype[Any]
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    p1 = order + 1
    out = [np.zeros((p1, p1, p1)) for _ in range(4)]
    for ell in range(p1):
        c0 = np.array([0 if k == 0 else 2 * k - 1 for k in range(ell + 1)])
        c1 = np.array([2 * (k + 1) for k in range(ell)], dtype=np.intp)
        for off, mat in ((0, w_blocks_by_l[ell]), (2, w_blocks_by_l[ell].T)):
            out[off][: ell + 1, ell, : ell + 1] = mat[np.ix_(c0, c0)].T
            if ell > 0:
                out[off + 1][:ell, ell, : ell + 1] = mat[np.ix_(c0, c1)].T
                out[off][: ell + 1, :ell, ell] = mat[np.ix_(c1, c0)].T
                out[off + 1][:ell, :ell, ell] = mat[np.ix_(c1, c1)].T
    return tuple(np.ascontiguousarray(a, dtype) for a in out)  # type: ignore[return-value]


class _RSRGPUDeviceTables(SimpleNamespace):
    """Cached device arrays for folded GPU cyclic RSR execution."""


_RSR_GPU_COMPILED_CACHE: WeakKeyDictionary[
    cl.Context, dict[tuple[str, int, int, int, str, str], Any]
] = WeakKeyDictionary()


def build_rsr_cyclic_gpu_device_tables(
    queue: cl.CommandQueue, ops: RSROperators, active_child_parent: np.ndarray,
    active_child_oct: np.ndarray, active_child_dst: np.ndarray,
    n_parents: int, work_dtype: Any,
) -> _RSRGPUDeviceTables:
    """Upload folded unit-stride GPU cyclic RSR tables to *queue*."""
    _, cla = _require_pyopencl()
    dt = np.dtype(work_dtype)
    p_c, p_m, p_p = (
        ops.basis_child.order, ops.basis_mid.order, ops.basis_parent.order
    )
    ch_i, ch_s = _fold_basis_tables(ops.basis_child, dt)
    _, mid_s = _fold_basis_tables(ops.basis_mid, dt)
    par_i, par_s = _fold_basis_tables(ops.basis_parent, dt)
    t1m, t1l = _fold_axial_t_tables(ops.t1_blocks_by_m, p_m, p_c, dt)
    t2m, t2l = _fold_axial_t_tables(ops.t2_blocks_by_m, p_m, p_m, dt)
    wm = _fold_cyclic_w_tables(ops.w_mid_blocks_by_l, p_m, dt)
    ord_p = np.argsort(active_child_parent, kind="stable")
    p_s, o_s, d_s = (
        active_child_parent[ord_p], active_child_oct[ord_p], active_child_dst[ord_p]
    )
    offs = np.zeros(int(n_parents) + 1, dtype=np.int32)
    np.cumsum(np.bincount(p_s, minlength=int(n_parents)), out=offs[1:])
    up = lambda a: cla.to_device(queue, np.ascontiguousarray(a))  # noqa: E731
    offs_d, t2m_d, t2l_d, wm_d = up(offs), up(t2m), up(t2l), tuple(up(a) for a in wm)
    if p_m == p_p:
        wp_d, t3m_d, t3l_d = wm_d, t2m_d, t2l_d
    else:
        wp_d = tuple(
            up(a) for a in _fold_cyclic_w_tables(
                ops.w_mid_blocks_by_l[: p_p + 1], p_p, dt
            )
        )
        t3m, t3l = _fold_axial_t_tables(ops.t3_blocks_by_m, p_p, p_m, dt)
        t3m_d, t3l_d = up(t3m), up(t3l)
    ch_id, ch_sd = up(ch_i), up(ch_s)
    if p_m == p_c:
        cim_d, csm_d = ch_id, ch_sd
    else:
        ci_p, cs_p = np.zeros((p_m + 1, p_m + 1), np.int32), np.zeros(
            (p_m + 1, p_m + 1), dt
        )
        ci_p[: p_c + 1, : p_c + 1], cs_p[: p_c + 1, : p_c + 1] = ch_i, ch_s
        cim_d, csm_d = up(ci_p), up(cs_p)
    return _RSRGPUDeviceTables(
        order_ch=p_c, order_mid=p_m, order_par=p_p, work_dtype=dt,
        ch_fold_idx=ch_id, ch_fold_sz=ch_sd, ch_fold_idx_m2m=cim_d,
        ch_fold_sz_m2m=csm_d, mid_fold_sz=up(mid_s), par_fold_idx=up(par_i),
        par_fold_idx_t=up(par_i.T), par_fold_sz=up(par_s), t1_fold=up(t1m),
        t2_fold=t2m_d, t3_fold=t3m_d, t1_tr_fold=up(t1l), t2_tr_fold=t2l_d,
        t3_tr_fold=t3l_d, wm_c0=wm_d[0], wm_c1=wm_d[1], wm_t_c0=wm_d[2],
        wm_t_c1=wm_d[3], wp_c0=wp_d[0], wp_c1=wp_d[1], wp_t_c0=wp_d[2],
        wp_t_c1=wp_d[3], child_ids_3d=None, child_valid_3d=None,
        par_child_dst_rows=Rows(up(d_s.astype(np.int32)), offsets=offs_d),
        par_child_q_rows=Rows(up((o_s & 3).astype(np.int32)), offsets=offs_d),
        par_child_sz_rows=Rows(
            up(((o_s >> 2) & 1).astype(np.int32)), offsets=offs_d
        ),
    )


def _get_or_build_gpu_tables(
    queue: cl.CommandQueue, hplan: Any, work_dtype: Any
) -> _RSRGPUDeviceTables:
    cached = getattr(hplan, "_rsr_gpu_tables", None)
    if cached is not None and cached.work_dtype == np.dtype(work_dtype):
        return cached
    tb = build_rsr_cyclic_gpu_device_tables(
        queue, hplan.rsr_ops,
        *(np.asarray(to_host(queue, getattr(hplan, k))) for k in (
            "active_child_parent_dev", "active_child_oct_dev", "active_child_dst_dev"
        )),
        int(hplan.n_parents), work_dtype,
    )
    if (n_par := int(hplan.n_parents)) > 0:
        tb.child_ids_3d = hplan.child_ids_dev.reshape((n_par, 2, 4))
        tb.child_valid_3d = hplan.child_valid_dev.reshape((n_par, 2, 4))
    hplan._rsr_gpu_tables = tb
    return tb


def can_run_rsr_cyclic_opencl(ops: RSROperators) -> bool:
    """Return ``True`` if *ops* can run on the OpenCL ``__local`` cyclic kernel."""
    return (
        ops.basis_parent.pde_order == 2 and ops.basis_child.pde_order == 2
        and ops.order_mid <= MAX_GPU_CYCLIC_ORDER_MID
    )


def _get_compiled_rsr_gpu_kernel(
    queue: Any, kind: str, order_ch: int, order_mid: int, order_par: int,
    work_dtype: Any, device_kind: str,
) -> Any:
    dt = np.dtype(work_dtype)
    ctx = queue.context
    key = (kind, int(order_ch), int(order_mid), int(order_par), dt.str, device_kind)
    per = _RSR_GPU_COMPILED_CACHE.setdefault(ctx, {})
    if (comp := per.get(key)) is None:
        fn = (
            taylor_rsr_cyclic_m2m_gpu_schedule if kind == "m2m"
            else taylor_rsr_cyclic_l2l_gpu_schedule
        )
        sc = fn(order_ch, order_mid, order_par, dtype=dt, device_kind=device_kind)
        comp = per[key] = sc.compiled(inner_opencl_context(ctx)).checking_once()
    return comp


def _launch_rsr_cyclic(
    kind: str, queue: cl.CommandQueue, dt: np.dtype[Any],
    tb: _RSRGPUDeviceTables, kw: dict[str, Any],
    wait_for: tuple[cl.Event, ...] | list[cl.Event],
) -> cl.Event:
    cl, _ = _require_pyopencl()
    dk = "gpu" if bool(queue.device.type & cl.device_type.GPU) else "cpu"
    comp = _get_compiled_rsr_gpu_kernel(
        queue, kind, tb.order_ch, tb.order_mid, tb.order_par, dt, dk
    )
    return comp.launch(queue, **kw, wait_for=list(wait_for))


def run_rsr_cyclic_m2m_opencl(
    queue: cl.CommandQueue, hplan: Any, mp_child: pyopencl.array.Array,
    mp_parent: pyopencl.array.Array,
    wait_for: tuple[cl.Event, ...] | list[cl.Event] = (),
) -> cl.Event:
    """Execute fused cyclic ``8 -> 4 -> 2 -> 1`` M2M on OpenCL device arrays."""
    cl, _ = _require_pyopencl()
    if (n_par := int(hplan.n_parents)) == 0:
        return cl.enqueue_marker(queue, wait_for=list(wait_for))
    dt = np.dtype(mp_parent.dtype)
    tb = _get_or_build_gpu_tables(queue, hplan, dt)
    kw = {
        "mpole_child": mp_child,
        "child_ids": tb.child_ids_3d if tb.child_ids_3d is not None
        else hplan.child_ids_dev.reshape((n_par, 2, 4)),
        "child_valid": tb.child_valid_3d if tb.child_valid_3d is not None
        else hplan.child_valid_dev.reshape((n_par, 2, 4)),
        "ch_fold_idx": tb.ch_fold_idx_m2m, "ch_fold_sz": tb.ch_fold_sz_m2m,
        "dst_parent": hplan.parent_local_ids_dev, "mpole_parent": mp_parent,
        **{k: getattr(tb, k) for k in (
            "mid_fold_sz", "par_fold_sz", "t1_fold", "t2_fold", "t3_fold",
            "wm_t_c0", "wm_t_c1", "wp_t_c0", "wp_t_c1", "par_fold_idx",
        )},
    }
    return _launch_rsr_cyclic("m2m", queue, dt, tb, kw, wait_for)


def run_rsr_cyclic_l2l_opencl(
    queue: cl.CommandQueue, hplan: Any, loc_parent: pyopencl.array.Array,
    loc_child: pyopencl.array.Array,
    wait_for: tuple[cl.Event, ...] | list[cl.Event] = (),
) -> cl.Event:
    """Execute fused cyclic ``1 -> 2 -> 4 -> 8`` L2L on OpenCL device arrays."""
    cl, _ = _require_pyopencl()
    if int(hplan.n_parents) == 0 or int(hplan.n_active_children) == 0:
        return cl.enqueue_marker(queue, wait_for=list(wait_for))
    dt = np.dtype(loc_child.dtype)
    tb = _get_or_build_gpu_tables(queue, hplan, dt)
    kw = {
        "loc_parent": loc_parent, "src_parent": hplan.parent_local_ids_dev,
        "par_child_dst": tb.par_child_dst_rows, "par_child_q": tb.par_child_q_rows,
        "par_child_sz": tb.par_child_sz_rows, "loc_child": loc_child,
        **{k: getattr(tb, k) for k in (
            "par_fold_idx", "par_fold_idx_t", "par_fold_sz", "mid_fold_sz",
            "ch_fold_sz", "wp_c0", "wp_c1", "wm_c0", "wm_c1", "t3_tr_fold",
            "t2_tr_fold", "t1_tr_fold", "ch_fold_idx",
        )},
    }
    return _launch_rsr_cyclic("l2l", queue, dt, tb, kw, wait_for)
