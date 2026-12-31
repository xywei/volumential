# SPDX-License-Identifier: MIT
# pyright: reportInvalidTypeArguments=false, reportInvalidTypeForm=false, reportGeneralTypeIssues=false, reportUndefinedVariable=false
"""GPU OpenCL/CUDA ``__local`` Fused Cyclic ``C · T_z`` RSR M2M & L2L kernels.

Uses the folded :math:`(P \\times P)` storage bijection of the :math:`(p + 1)^2`
:math:`(L^2, L_z)` spherical-Legendre modes (lower triangle ``a >= b`` ->
``(0, a, b)``, upper triangle ``a < b`` -> ``(1, b, a + 1)``) in a single
5-barrier GPU kernel per parent with zero global intermediate round-trips.
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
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

#: Maximum intermediate order supported by the ``__local``-resident GPU kernel.
MAX_GPU_CYCLIC_ORDER_MID: int = 48

_n_par_g, _n_ch_box_g, _n_par_box_g, _n_mc_g, _n_mp_g = dims(
    "n_par_g n_ch_box_g n_par_box_g n_mc_g n_mp_g"
)
_oct_ch_g = Ragged("oct_ch_g")
_T_g = DType("T_g", default=Real, kind="floating")


@kernel
def taylor_rsr_cyclic_m2m_gpu_kernel(
    mpole_child: Arr[Fin[_n_ch_box_g], Fin[_n_mc_g], _T_g],
    child_ids: Arr[Fin[_n_par_g], Fin[2], Fin[4], Fin[_n_ch_box_g]],
    child_valid: Arr[Fin[_n_par_g], Fin[2], Fin[4], _T_g],
    ch_fold_idx: Arr[Fin[P_MID], Fin[P_MID], Fin[_n_mc_g]],  # noqa: F821
    ch_fold_sz: Arr[Fin[P_MID], Fin[P_MID], _T_g],  # noqa: F821
    mid_fold_sz: Arr[Fin[P_MID], Fin[P_MID], _T_g],  # noqa: F821
    par_fold_sz: Arr[Fin[P_PAR], Fin[P_PAR], _T_g],  # noqa: F821
    t1_fold: Arr[Fin[P_CH], Fin[P_MID], Fin[P_MID], _T_g],  # noqa: F821
    t2_fold: Arr[Fin[P_MID], Fin[P_MID], Fin[P_MID], _T_g],  # noqa: F821
    t3_fold: Arr[Fin[P_MID], Fin[P_PAR], Fin[P_PAR], _T_g],  # noqa: F821
    wm_t_c0: Arr[Fin[P_MID], Fin[P_MID], Fin[P_MID], _T_g],  # noqa: F821
    wm_t_c1: Arr[Fin[P_MID], Fin[P_MID], Fin[P_MID], _T_g],  # noqa: F821
    wp_t_c0: Arr[Fin[P_PAR], Fin[P_PAR], Fin[P_PAR], _T_g],  # noqa: F821
    wp_t_c1: Arr[Fin[P_PAR], Fin[P_PAR], Fin[P_PAR], _T_g],  # noqa: F821
    par_fold_idx: Arr[Fin[P_PAR], Fin[P_PAR], Distinct[Fin[_n_mp_g]]],  # noqa: F821
    dst_parent: Arr[Fin[_n_par_g], Distinct[Fin[_n_par_box_g]]],
    mpole_parent: Arr[Fin[_n_par_box_g], Fin[_n_mp_g], _T_g],
    *,
    P_CH: Const[int] = 19,  # noqa: N803
    P_MID: Const[int] = 19,  # noqa: N803
    P_PAR: Const[int] = 19,  # noqa: N803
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
            for a0 in u1.dom[p, q0]:
                for b0 in u1.dom[p, q0, a0]:
                    u1[p, q0, a0, b0] = reduce_sum(
                        t1_fold[k0, a0, b0]
                        * where(
                            a0 >= b0,
                            child_valid[p, 0, q0]
                            * mpole_child[cp, ch_fold_idx[k0, b0]]
                            + (mid_fold_sz[a0, b0] * ch_fold_sz[k0, b0])
                            * (
                                child_valid[p, 1, q0]
                                * mpole_child[cn, ch_fold_idx[k0, b0]]
                            ),
                            child_valid[p, 0, q0]
                            * mpole_child[cp, ch_fold_idx[a0, k0]]
                            + (mid_fold_sz[a0, b0] * ch_fold_sz[a0, k0])
                            * (
                                child_valid[p, 1, q0]
                                * mpole_child[cn, ch_fold_idx[a0, k0]]
                            ),
                        )
                        for k0 in t1_fold.dom
                    )
        for q1 in w1.dom[p]:
            for a1 in w1.dom[p, q1]:
                for b1 in w1.dom[p, q1, a1]:
                    w1[p, q1, a1, b1] = reduce_sum(
                        wm_t_c0[k1, a1, b1]
                        * where(a1 >= b1, u1[p, q1, a1, k1], u1[p, q1, b1, k1])
                        + wm_t_c1[k1, a1, b1]
                        * where(a1 >= b1, u1[p, q1, k1, a1], u1[p, q1, k1, b1])
                        for k1 in wm_t_c0.dom
                    )
        for sx2 in t2.dom[p]:
            for a2 in t2.dom[p, sx2]:
                for b2 in t2.dom[p, sx2, a2]:
                    t2[p, sx2, a2, b2] = reduce_sum(
                        t2_fold[k2, a2, b2]
                        * where(
                            a2 >= b2,
                            w1[p, sx2, k2, b2]
                            + (mid_fold_sz[a2, b2] * mid_fold_sz[k2, b2])
                            * w1[p, sx2 + 2, k2, b2],
                            w1[p, sx2, a2, k2]
                            + (mid_fold_sz[a2, b2] * mid_fold_sz[a2, k2])
                            * w1[p, sx2 + 2, a2, k2],
                        )
                        for k2 in t2_fold.dom
                    )
        for sx3 in ux.dom[p]:
            for a3 in ux.dom[p, sx3]:
                for b3 in ux.dom[p, sx3, a3]:
                    ux[p, sx3, a3, b3] = reduce_sum(
                        wm_t_c0[k3, a3, b3]
                        * where(a3 >= b3, t2[p, sx3, a3, k3], t2[p, sx3, b3, k3])
                        + wm_t_c1[k3, a3, b3]
                        * where(a3 >= b3, t2[p, sx3, k3, a3], t2[p, sx3, k3, b3])
                        for k3 in wm_t_c0.dom
                    )
        for a4 in tx.dom[p]:
            for b4 in tx.dom[p, a4]:
                tx[p, a4, b4] = reduce_sum(
                    t3_fold[k4, a4, b4]
                    * where(
                        a4 >= b4,
                        ux[p, 0, k4, b4]
                        + (par_fold_sz[a4, b4] * mid_fold_sz[k4, b4])
                        * ux[p, 1, k4, b4],
                        ux[p, 0, a4, k4]
                        + (par_fold_sz[a4, b4] * mid_fold_sz[a4, k4])
                        * ux[p, 1, a4, k4],
                    )
                    for k4 in t3_fold.dom
                )
        dp = dst_parent[p]
        for a5 in par_fold_idx.dom:
            for b5 in par_fold_idx.dom[a5]:
                mpole_parent[dp, par_fold_idx[a5, b5]] += reduce_sum(
                    wp_t_c0[k5, a5, b5]
                    * where(a5 >= b5, tx[p, a5, k5], tx[p, b5, k5])
                    + wp_t_c1[k5, a5, b5]
                    * where(a5 >= b5, tx[p, k5, a5], tx[p, k5, b5])
                    for k5 in wp_t_c0.dom
                )


@kernel
def taylor_rsr_cyclic_l2l_gpu_kernel(
    loc_parent: Arr[Fin[_n_par_box_g], Fin[_n_mp_g], _T_g],
    src_parent: Arr[Fin[_n_par_g], Fin[_n_par_box_g]],
    par_fold_idx: Arr[Fin[P_PAR], Fin[P_PAR], Fin[_n_mp_g]],  # noqa: F821
    par_fold_idx_t: Arr[Fin[P_PAR], Fin[P_PAR], Fin[_n_mp_g]],  # noqa: F821
    par_fold_sz: Arr[Fin[P_PAR], Fin[P_PAR], _T_g],  # noqa: F821
    mid_fold_sz: Arr[Fin[P_MID], Fin[P_MID], _T_g],  # noqa: F821
    ch_fold_sz: Arr[Fin[P_CH], Fin[P_CH], _T_g],  # noqa: F821
    wp_c0: Arr[Fin[P_PAR], Fin[P_PAR], Fin[P_PAR], _T_g],  # noqa: F821
    wp_c1: Arr[Fin[P_PAR], Fin[P_PAR], Fin[P_PAR], _T_g],  # noqa: F821
    wm_c0: Arr[Fin[P_MID], Fin[P_MID], Fin[P_MID], _T_g],  # noqa: F821
    wm_c1: Arr[Fin[P_MID], Fin[P_MID], Fin[P_MID], _T_g],  # noqa: F821
    t3_tr_fold: Arr[Fin[P_PAR], Fin[P_MID], Fin[P_MID], _T_g],  # noqa: F821
    t2_tr_fold: Arr[Fin[P_MID], Fin[P_MID], Fin[P_MID], _T_g],  # noqa: F821
    t1_tr_fold: Arr[Fin[P_MID], Fin[P_CH], Fin[P_CH], _T_g],  # noqa: F821
    ch_fold_idx: Arr[Fin[P_CH], Fin[P_CH], Distinct[Fin[_n_mc_g]]],  # noqa: F821
    par_child_dst: Arr[Fin[_n_par_g], _oct_ch_g, Distinct[Fin[_n_ch_box_g]]],
    par_child_q: Arr[Fin[_n_par_g], _oct_ch_g, Fin[4]],
    par_child_sz: Arr[Fin[_n_par_g], _oct_ch_g, Fin[2]],
    loc_child: Arr[Fin[_n_ch_box_g], Fin[_n_mc_g], _T_g],
    *,
    P_CH: Const[int] = 19,  # noqa: N803
    P_MID: Const[int] = 19,  # noqa: N803
    P_PAR: Const[int] = 19,  # noqa: N803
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
                    wp_c0[k0, a0, b0]
                    * loc_parent[
                        sp,
                        par_fold_idx[a0, k0] if a0 >= b0 else par_fold_idx_t[k0, b0],
                    ]
                    + wp_c1[k0, a0, b0]
                    * loc_parent[
                        sp,
                        par_fold_idx[k0, a0] if a0 >= b0 else par_fold_idx[k0, b0],
                    ]
                    for k0 in wp_c0.dom
                )
        for sx1 in vx.dom[p]:
            for a1 in vx.dom[p, sx1]:
                for b1 in vx.dom[p, sx1, a1]:
                    vx[p, sx1, a1, b1] = where(
                        sx1 == 0, 1.0, mid_fold_sz[a1, b1]
                    ) * reduce_sum(
                        t3_tr_fold[k1, a1, b1]
                        * (
                            where(sx1 == 0, 1.0, par_fold_sz[k1, b1]) * v0[p, k1, b1]
                            if (a1 >= b1 and b1 < P_PAR)
                            else (
                                where(sx1 == 0, 1.0, par_fold_sz[a1, k1])
                                * v0[p, a1, k1]
                                if (a1 < b1 and a1 < P_PAR)
                                else 0.0
                            )
                        )
                        for k1 in t3_tr_fold.dom
                    )
        for sx2 in vy_in.dom[p]:
            for a2 in vy_in.dom[p, sx2]:
                for b2 in vy_in.dom[p, sx2, a2]:
                    vy_in[p, sx2, a2, b2] = reduce_sum(
                        wm_c0[k2, a2, b2]
                        * (vx[p, sx2, a2, k2] if a2 >= b2 else vx[p, sx2, b2, k2])
                        + wm_c1[k2, a2, b2]
                        * (vx[p, sx2, k2, a2] if a2 >= b2 else vx[p, sx2, k2, b2])
                        for k2 in wm_c0.dom
                    )
        for sx3 in vy_in.dom[p]:
            for sy3 in vx.dom[p]:
                for a3 in vy.dom[p, 0]:
                    for b3 in vy.dom[p, 0, a3]:
                        vy[p, sx3 + 2 * sy3, a3, b3] = where(
                            sy3 == 0, 1.0, mid_fold_sz[a3, b3]
                        ) * reduce_sum(
                            t2_tr_fold[k3, a3, b3]
                            * where(
                                a3 >= b3,
                                where(sy3 == 0, 1.0, mid_fold_sz[k3, b3])
                                * vy_in[p, sx3, k3, b3],
                                where(sy3 == 0, 1.0, mid_fold_sz[a3, k3])
                                * vy_in[p, sx3, a3, k3],
                            )
                            for k3 in t2_tr_fold.dom
                        )
        for q4 in vz_in.dom[p]:
            for a4 in vz_in.dom[p, q4]:
                for b4 in vz_in.dom[p, q4, a4]:
                    vz_in[p, q4, a4, b4] = reduce_sum(
                        wm_c0[k4, a4, b4]
                        * (vy[p, q4, a4, k4] if a4 >= b4 else vy[p, q4, b4, k4])
                        + wm_c1[k4, a4, b4]
                        * (vy[p, q4, k4, a4] if a4 >= b4 else vy[p, q4, k4, b4])
                        for k4 in wm_c0.dom
                    )
        for a5 in ch_fold_idx.dom:
            for b5 in ch_fold_idx.dom[a5]:
                for ic in par_child_dst.dom[p]:
                    dst_c = par_child_dst[p, ic]
                    q_c, sz_c = par_child_q[p, ic], par_child_sz[p, ic]
                    loc_child[dst_c, ch_fold_idx[a5, b5]] += where(
                        sz_c == 0, 1.0, ch_fold_sz[a5, b5]
                    ) * reduce_sum(
                        t1_tr_fold[k5, a5, b5]
                        * where(
                            a5 >= b5,
                            where(sz_c == 0, 1.0, mid_fold_sz[k5, b5])
                            * (
                                where(q_c == 0, 1.0, 0.0) * vz_in[p, 0, k5, b5]
                                + where(q_c == 1, 1.0, 0.0) * vz_in[p, 1, k5, b5]
                                + where(q_c == 2, 1.0, 0.0) * vz_in[p, 2, k5, b5]
                                + where(q_c == 3, 1.0, 0.0) * vz_in[p, 3, k5, b5]
                            ),
                            where(sz_c == 0, 1.0, mid_fold_sz[a5, k5])
                            * (
                                where(q_c == 0, 1.0, 0.0) * vz_in[p, 0, a5, k5]
                                + where(q_c == 1, 1.0, 0.0) * vz_in[p, 1, a5, k5]
                                + where(q_c == 2, 1.0, 0.0) * vz_in[p, 2, a5, k5]
                                + where(q_c == 3, 1.0, 0.0) * vz_in[p, 3, a5, k5]
                            ),
                        )
                        for k5 in t1_tr_fold.dom
                    )


def _choose_gpu_wg_2d(p_dim: int) -> tuple[int, int]:
    """Choose 2D work-group ``(wg_b, wg_a)`` with coalesced inner axis ``b``."""
    wg_b = min(32, max(1, int(p_dim)))
    return wg_b, min(int(p_dim), max(1, 256 // wg_b))


def _finish_rsr_gpu_schedule(
    sched: Schedule, k: Any, p_dim: int, device_kind: str
) -> Schedule:
    """Apply group/item mappings to a contracted cyclic RSR GPU schedule."""
    if device_kind == "cpu":
        return sched.on_groups(k.p, axis=0)
    wg_b, wg_a = _choose_gpu_wg_2d(p_dim)
    b_loops = (k.b0, k.b1, k.b2, k.b3, k.b4, k.b5)
    a_loops = (k.a0, k.a1, k.a2, k.a3, k.a4, k.a5)
    for lp_b in b_loops:
        sched = sched.split(lp_b, wg_b)
    for lp_a in a_loops:
        sched = sched.split(lp_a, wg_a)
    return (
        sched.on_groups(k.p, axis=0)
        .on_items(*(lp.inner for lp in b_loops), axis=0)
        .on_items(*(lp.inner for lp in a_loops), axis=1)
    )


@lru_cache(maxsize=64)
def taylor_rsr_cyclic_m2m_gpu_schedule(
    order_ch: int,
    order_mid: int,
    order_par: int,
    *,
    dtype: Any = np.float64,
    target: str = "opencl",
    device_kind: str = "gpu",
) -> Schedule:
    """Return checked OpenCL/CUDA ``Schedule`` for fused cyclic RSR M2M."""
    p_ch, p_mid, p_par = int(order_ch) + 1, int(order_mid) + 1, int(order_par) + 1
    k = taylor_rsr_cyclic_m2m_gpu_kernel.specialize(
        T_g=np.dtype(dtype), P_CH=p_ch, P_MID=p_mid, P_PAR=p_par
    )
    sched = (
        Schedule(k, target=target)
        .contract(k.u1, lambda p, q, a, b: (q, a, b), memory="local")
        .contract(k.w1, lambda p, q, a, b: (q, a, b), memory="local")
        .contract(k.t2, lambda p, sx, a, b: (sx, a, b), memory="local")
        .contract(k.ux, lambda p, sx, a, b: (sx, a, b), memory="local")
        .contract(k.tx, lambda p, a, b: (a, b), memory="local")
    )
    return _finish_rsr_gpu_schedule(sched, k, min(p_mid, p_par), device_kind)


@lru_cache(maxsize=64)
def taylor_rsr_cyclic_l2l_gpu_schedule(
    order_ch: int,
    order_mid: int,
    order_par: int,
    *,
    dtype: Any = np.float64,
    target: str = "opencl",
    device_kind: str = "gpu",
) -> Schedule:
    """Return checked OpenCL/CUDA ``Schedule`` for fused cyclic RSR L2L."""
    p_ch, p_mid, p_par = int(order_ch) + 1, int(order_mid) + 1, int(order_par) + 1
    k = taylor_rsr_cyclic_l2l_gpu_kernel.specialize(
        T_g=np.dtype(dtype), P_CH=p_ch, P_MID=p_mid, P_PAR=p_par
    )
    sched = (
        Schedule(k, target=target)
        .contract(k.v0, lambda p, a, b: (a, b), memory="local")
        .contract(k.vx, lambda p, sx, a, b: (sx, a, b), memory="local")
        .contract(k.vy_in, lambda p, sx, a, b: (sx, a, b), memory="local")
        .contract(k.vy, lambda p, q, a, b: (q, a, b), memory="local")
        .contract(k.vz_in, lambda p, q, a, b: (q, a, b), memory="local")
    )
    return _finish_rsr_gpu_schedule(sched, k, min(p_ch, p_mid, p_par), device_kind)


def _fold_basis_tables(
    basis: SO3BasisSpec, dtype: np.dtype[Any]
) -> tuple[np.ndarray, np.ndarray]:
    """Build folded ``(P, P)`` mode-index bijection and ``z``-parity signs."""
    p1 = basis.order + 1
    a, b = np.meshgrid(np.arange(p1), np.arange(p1), indexing="ij")
    low = a >= b
    ell, m, cs = np.where(low, a, b), np.where(low, b, a + 1), np.where(low, 0, 1)
    fold_idx = ell * ell + np.where(m == 0, 0, 2 * m - 1 + cs)
    fold_sz = np.where(((ell - m) & 1) != 0, -1.0, 1.0)
    return (
        np.ascontiguousarray(fold_idx, dtype=np.int32),
        np.ascontiguousarray(fold_sz, dtype=dtype),
    )


def _fold_axial_t_tables(
    blocks_by_m: tuple[np.ndarray, ...],
    p_out: int,
    p_in: int,
    dtype: np.dtype[Any],
) -> tuple[np.ndarray, np.ndarray]:
    """Pack axial ``z``-shift blocks into unit-stride M2M & L2L folded tables."""
    t_m2m = np.zeros((p_in + 1, p_out + 1, p_out + 1), dtype=np.float64)
    t_l2l = np.zeros((p_out + 1, p_in + 1, p_in + 1), dtype=np.float64)
    for m in range(min(p_out, p_in) + 1):
        zm = blocks_by_m[m]
        t_m2m[m:, m:, m] = zm.T
        t_l2l[m:, m:, m] = zm
        if m >= 1:
            t_m2m[m:, m - 1, m:] = zm.T
            t_l2l[m:, m - 1, m:] = zm
    return (
        np.ascontiguousarray(t_m2m, dtype=dtype),
        np.ascontiguousarray(t_l2l, dtype=dtype),
    )


def _fold_cyclic_w_tables(
    w_blocks_by_l: tuple[np.ndarray, ...],
    order: int,
    dtype: np.dtype[Any],
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Pack ``W_z2x`` and ``W_z2x^T`` into unit-stride ``(P, P, P)`` tables."""
    p1 = order + 1
    w_c0, w_c1 = np.zeros((p1, p1, p1)), np.zeros((p1, p1, p1))
    wt_c0, wt_c1 = np.zeros((p1, p1, p1)), np.zeros((p1, p1, p1))
    for ell in range(p1):
        w_blk, wt_blk = w_blocks_by_l[ell], w_blocks_by_l[ell].T
        c0 = np.array([0 if k == 0 else 2 * k - 1 for k in range(ell + 1)])
        c1 = np.array([2 * (k + 1) for k in range(ell)], dtype=np.intp)
        # cs = 0: a == ell, b = 0..ell
        r0 = np.array([0 if b == 0 else 2 * b - 1 for b in range(ell + 1)])
        w_c0[: ell + 1, ell, : ell + 1] = w_blk[np.ix_(r0, c0)].T
        wt_c0[: ell + 1, ell, : ell + 1] = wt_blk[np.ix_(r0, c0)].T
        if ell > 0:
            w_c1[:ell, ell, : ell + 1] = w_blk[np.ix_(r0, c1)].T
            wt_c1[:ell, ell, : ell + 1] = wt_blk[np.ix_(r0, c1)].T
            # cs = 1: b == ell, a = 0..ell - 1 (m_out = a + 1)
            r1 = np.array([2 * (a + 1) for a in range(ell)])
            w_c0[: ell + 1, :ell, ell] = w_blk[np.ix_(r1, c0)].T
            wt_c0[: ell + 1, :ell, ell] = wt_blk[np.ix_(r1, c0)].T
            w_c1[:ell, :ell, ell] = w_blk[np.ix_(r1, c1)].T
            wt_c1[:ell, :ell, ell] = wt_blk[np.ix_(r1, c1)].T
    return (
        np.ascontiguousarray(w_c0, dtype=dtype),
        np.ascontiguousarray(w_c1, dtype=dtype),
        np.ascontiguousarray(wt_c0, dtype=dtype),
        np.ascontiguousarray(wt_c1, dtype=dtype),
    )


@dataclass(frozen=True)
class _RSRGPUDeviceTables:
    """Cached device arrays for folded GPU cyclic RSR execution."""

    order_ch: int
    order_mid: int
    order_par: int
    work_dtype: np.dtype[Any]
    ch_fold_idx: pyopencl.array.Array
    ch_fold_sz: pyopencl.array.Array
    ch_fold_idx_m2m: pyopencl.array.Array
    ch_fold_sz_m2m: pyopencl.array.Array
    mid_fold_sz: pyopencl.array.Array
    par_fold_idx: pyopencl.array.Array
    par_fold_idx_t: pyopencl.array.Array
    par_fold_sz: pyopencl.array.Array
    t1_fold: pyopencl.array.Array
    t2_fold: pyopencl.array.Array
    t3_fold: pyopencl.array.Array
    t1_tr_fold: pyopencl.array.Array
    t2_tr_fold: pyopencl.array.Array
    t3_tr_fold: pyopencl.array.Array
    wm_c0: pyopencl.array.Array
    wm_c1: pyopencl.array.Array
    wm_t_c0: pyopencl.array.Array
    wm_t_c1: pyopencl.array.Array
    wp_c0: pyopencl.array.Array
    wp_c1: pyopencl.array.Array
    wp_t_c0: pyopencl.array.Array
    wp_t_c1: pyopencl.array.Array
    par_child_dst_rows: Rows
    par_child_q_rows: Rows
    par_child_sz_rows: Rows
    child_ids_3d: pyopencl.array.Array | None = None
    child_valid_3d: pyopencl.array.Array | None = None


_RSR_GPU_COMPILED_CACHE: WeakKeyDictionary[
    cl.Context, dict[tuple[str, int, int, int, str, str], Any]
] = WeakKeyDictionary()


def _get_compiled_rsr_gpu_kernel(
    queue: cl.CommandQueue,
    kind: str,
    order_ch: int,
    order_mid: int,
    order_par: int,
    dt: np.dtype[Any],
    dev_kind: str,
) -> Any:
    """Return a context-cached compiled RSR GPU kernel with ``checking_once``."""
    ctx = queue.context
    key = (kind, int(order_ch), int(order_mid), int(order_par), dt.str, dev_kind)
    per_ctx = _RSR_GPU_COMPILED_CACHE.setdefault(ctx, {})
    compiled = per_ctx.get(key)
    if compiled is None:
        sched_fn = (
            taylor_rsr_cyclic_m2m_gpu_schedule
            if kind == "m2m"
            else taylor_rsr_cyclic_l2l_gpu_schedule
        )
        sched = sched_fn(
            order_ch, order_mid, order_par, dtype=dt, device_kind=dev_kind
        )
        compiled = sched.compiled(inner_opencl_context(ctx)).checking_once()
        per_ctx[key] = compiled
    return compiled


def build_rsr_cyclic_gpu_device_tables(
    queue: cl.CommandQueue,
    ops: RSROperators,
    active_child_parent: np.ndarray,
    active_child_oct: np.ndarray,
    active_child_dst: np.ndarray,
    n_parents: int,
    work_dtype: Any,
) -> _RSRGPUDeviceTables:
    """Upload folded unit-stride GPU cyclic RSR tables to *queue*."""
    _, cla = _require_pyopencl()
    dt = np.dtype(work_dtype)
    p_ch, p_mid, p_par = (
        ops.basis_child.order,
        ops.basis_mid.order,
        ops.basis_parent.order,
    )
    ch_idx, ch_sz = _fold_basis_tables(ops.basis_child, dt)
    _, mid_sz = _fold_basis_tables(ops.basis_mid, dt)
    par_idx, par_sz = _fold_basis_tables(ops.basis_parent, dt)
    t1_m, t1_l = _fold_axial_t_tables(ops.t1_blocks_by_m, p_mid, p_ch, dt)
    t2_m, t2_l = _fold_axial_t_tables(ops.t2_blocks_by_m, p_mid, p_mid, dt)
    wm_c0, wm_c1, wm_t_c0, wm_t_c1 = _fold_cyclic_w_tables(
        ops.w_mid_blocks_by_l, p_mid, dt
    )

    order_p = np.argsort(active_child_parent, kind="stable")
    p_s = active_child_parent[order_p]
    o_s = active_child_oct[order_p]
    d_s = active_child_dst[order_p]
    offs = np.zeros(int(n_parents) + 1, dtype=np.int32)
    np.cumsum(
        np.bincount(p_s, minlength=int(n_parents)).astype(np.int32), out=offs[1:]
    )
    up = lambda arr: cla.to_device(queue, np.ascontiguousarray(arr))  # noqa: E731
    offs_d = up(offs)

    wm_c0_d, wm_c1_d, wm_t_c0_d, wm_t_c1_d = (
        up(wm_c0),
        up(wm_c1),
        up(wm_t_c0),
        up(wm_t_c1),
    )
    t2_m_d, t2_l_d = up(t2_m), up(t2_l)
    if p_mid == p_par:
        wp_c0_d, wp_c1_d, wp_t_c0_d, wp_t_c1_d = (
            wm_c0_d,
            wm_c1_d,
            wm_t_c0_d,
            wm_t_c1_d,
        )
        t3_m_d, t3_l_d = t2_m_d, t2_l_d
    else:
        wp_c0, wp_c1, wp_t_c0, wp_t_c1 = _fold_cyclic_w_tables(
            ops.w_mid_blocks_by_l[: p_par + 1], p_par, dt
        )
        t3_m, t3_l = _fold_axial_t_tables(ops.t3_blocks_by_m, p_par, p_mid, dt)
        wp_c0_d, wp_c1_d, wp_t_c0_d, wp_t_c1_d = (
            up(wp_c0),
            up(wp_c1),
            up(wp_t_c0),
            up(wp_t_c1),
        )
        t3_m_d, t3_l_d = up(t3_m), up(t3_l)

    ch_idx_d, ch_sz_d = up(ch_idx), up(ch_sz)
    if p_mid == p_ch:
        ch_idx_m2m_d, ch_sz_m2m_d = ch_idx_d, ch_sz_d
    else:
        ci_pad = np.zeros((p_mid + 1, p_mid + 1), dtype=np.int32)
        cs_pad = np.zeros((p_mid + 1, p_mid + 1), dtype=dt)
        ci_pad[: p_ch + 1, : p_ch + 1] = ch_idx
        cs_pad[: p_ch + 1, : p_ch + 1] = ch_sz
        ch_idx_m2m_d, ch_sz_m2m_d = up(ci_pad), up(cs_pad)

    return _RSRGPUDeviceTables(
        order_ch=p_ch,
        order_mid=p_mid,
        order_par=p_par,
        work_dtype=dt,
        ch_fold_idx=ch_idx_d,
        ch_fold_sz=ch_sz_d,
        ch_fold_idx_m2m=ch_idx_m2m_d,
        ch_fold_sz_m2m=ch_sz_m2m_d,
        mid_fold_sz=up(mid_sz),
        par_fold_idx=up(par_idx),
        par_fold_idx_t=up(par_idx.T),
        par_fold_sz=up(par_sz),
        t1_fold=up(t1_m),
        t2_fold=t2_m_d,
        t3_fold=t3_m_d,
        t1_tr_fold=up(t1_l),
        t2_tr_fold=t2_l_d,
        t3_tr_fold=t3_l_d,
        wm_c0=wm_c0_d,
        wm_c1=wm_c1_d,
        wm_t_c0=wm_t_c0_d,
        wm_t_c1=wm_t_c1_d,
        wp_c0=wp_c0_d,
        wp_c1=wp_c1_d,
        wp_t_c0=wp_t_c0_d,
        wp_t_c1=wp_t_c1_d,
        par_child_dst_rows=Rows(up(d_s.astype(np.int32)), offsets=offs_d),
        par_child_q_rows=Rows(up((o_s & 3).astype(np.int32)), offsets=offs_d),
        par_child_sz_rows=Rows(
            up(((o_s >> 2) & 1).astype(np.int32)), offsets=offs_d
        ),
    )


def _get_or_build_gpu_tables(
    queue: cl.CommandQueue, hplan: Any, work_dtype: Any
) -> _RSRGPUDeviceTables:
    """Return cached :class:`_RSRGPUDeviceTables` attached to *hplan*."""
    cached = getattr(hplan, "_rsr_gpu_tables", None)
    if cached is not None and cached.work_dtype == np.dtype(work_dtype):
        return cached
    tables = build_rsr_cyclic_gpu_device_tables(
        queue,
        hplan.rsr_ops,
        np.asarray(to_host(queue, hplan.active_child_parent_dev)),
        np.asarray(to_host(queue, hplan.active_child_oct_dev)),
        np.asarray(to_host(queue, hplan.active_child_dst_dev)),
        int(hplan.n_parents),
        work_dtype,
    )
    n_par = int(hplan.n_parents)
    if n_par > 0:
        object.__setattr__(
            tables, "child_ids_3d", hplan.child_ids_dev.reshape((n_par, 2, 4))
        )
        object.__setattr__(
            tables, "child_valid_3d", hplan.child_valid_dev.reshape((n_par, 2, 4))
        )
    hplan._rsr_gpu_tables = tables
    return tables


def can_run_rsr_cyclic_opencl(ops: RSROperators) -> bool:
    """Return ``True`` if *ops* can run on the OpenCL ``__local`` cyclic kernel."""
    return (
        ops.basis_parent.pde_order == 2
        and ops.basis_child.pde_order == 2
        and ops.order_mid <= MAX_GPU_CYCLIC_ORDER_MID
    )


def run_rsr_cyclic_m2m_opencl(
    queue: cl.CommandQueue,
    hplan: Any,
    mp_child: pyopencl.array.Array,
    mp_parent: pyopencl.array.Array,
    wait_for: tuple[cl.Event, ...] | list[cl.Event] = (),
) -> cl.Event:
    """Execute fused cyclic ``8 -> 4 -> 2 -> 1`` M2M on OpenCL device arrays."""
    cl, _ = _require_pyopencl()
    n_par = int(hplan.n_parents)
    if n_par == 0:
        return cl.enqueue_marker(queue, wait_for=list(wait_for))
    dt = np.dtype(mp_parent.dtype)
    tb = _get_or_build_gpu_tables(queue, hplan, dt)
    dev_kind = "gpu" if bool(queue.device.type & cl.device_type.GPU) else "cpu"
    compiled = _get_compiled_rsr_gpu_kernel(
        queue, "m2m", tb.order_ch, tb.order_mid, tb.order_par, dt, dev_kind
    )
    c_ids_3d = (
        tb.child_ids_3d
        if tb.child_ids_3d is not None
        else hplan.child_ids_dev.reshape((n_par, 2, 4))
    )
    c_val_3d = (
        tb.child_valid_3d
        if tb.child_valid_3d is not None
        else hplan.child_valid_dev.reshape((n_par, 2, 4))
    )
    return compiled.launch(
        queue,
        mpole_child=mp_child,
        child_ids=c_ids_3d,
        child_valid=c_val_3d,
        ch_fold_idx=tb.ch_fold_idx_m2m,
        ch_fold_sz=tb.ch_fold_sz_m2m,
        mid_fold_sz=tb.mid_fold_sz,
        par_fold_sz=tb.par_fold_sz,
        t1_fold=tb.t1_fold,
        t2_fold=tb.t2_fold,
        t3_fold=tb.t3_fold,
        wm_t_c0=tb.wm_t_c0,
        wm_t_c1=tb.wm_t_c1,
        wp_t_c0=tb.wp_t_c0,
        wp_t_c1=tb.wp_t_c1,
        par_fold_idx=tb.par_fold_idx,
        dst_parent=hplan.parent_local_ids_dev,
        mpole_parent=mp_parent,
        wait_for=list(wait_for),
    )


def run_rsr_cyclic_l2l_opencl(
    queue: cl.CommandQueue,
    hplan: Any,
    loc_parent: pyopencl.array.Array,
    loc_child: pyopencl.array.Array,
    wait_for: tuple[cl.Event, ...] | list[cl.Event] = (),
) -> cl.Event:
    """Execute fused cyclic ``1 -> 2 -> 4 -> 8`` L2L on OpenCL device arrays."""
    cl, _ = _require_pyopencl()
    if int(hplan.n_parents) == 0 or int(hplan.n_active_children) == 0:
        return cl.enqueue_marker(queue, wait_for=list(wait_for))
    dt = np.dtype(loc_child.dtype)
    tb = _get_or_build_gpu_tables(queue, hplan, dt)
    dev_kind = "gpu" if bool(queue.device.type & cl.device_type.GPU) else "cpu"
    compiled = _get_compiled_rsr_gpu_kernel(
        queue, "l2l", tb.order_ch, tb.order_mid, tb.order_par, dt, dev_kind
    )
    return compiled.launch(
        queue,
        loc_parent=loc_parent,
        src_parent=hplan.parent_local_ids_dev,
        par_fold_idx=tb.par_fold_idx,
        par_fold_idx_t=tb.par_fold_idx_t,
        par_fold_sz=tb.par_fold_sz,
        mid_fold_sz=tb.mid_fold_sz,
        ch_fold_sz=tb.ch_fold_sz,
        wp_c0=tb.wp_c0,
        wp_c1=tb.wp_c1,
        wm_c0=tb.wm_c0,
        wm_c1=tb.wm_c1,
        t3_tr_fold=tb.t3_tr_fold,
        t2_tr_fold=tb.t2_tr_fold,
        t1_tr_fold=tb.t1_tr_fold,
        ch_fold_idx=tb.ch_fold_idx,
        par_child_dst=tb.par_child_dst_rows,
        par_child_q=tb.par_child_q_rows,
        par_child_sz=tb.par_child_sz_rows,
        loc_child=loc_child,
        wait_for=list(wait_for),
    )
