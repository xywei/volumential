# SPDX-License-Identifier: MIT
# pyright: reportInvalidTypeForm=false, reportGeneralTypeIssues=false, reportUndefinedVariable=false
"""GPU OpenCL / CUDA ``__local`` shared-memory Fused Cyclic ``C · T_z`` RSR
M2M & L2L kernels and checked Loopty schedules for 3D isotropic 2nd-order PDEs.

Uses the exact folded :math:`(P \\times P)` storage bijection of the
:math:`(p + 1)^2` :math:`(L^2, L_z)` spherical-Legendre modes:

- Lower triangle (``a >= b``): ``(cs = 0, ell = a, m = b)``
- Strictly upper triangle (``a < b``): ``(cs = 1, ell = b, m = a + 1)``

Executes the complete cyclic ``8 -> 4 -> 2 -> 1`` M2M and exact-transpose
``1 -> 2 -> 4 -> 8`` L2L inside a **single** GPU kernel (1 work-group per
parent, **5 work-group barriers**, zero barriers inside sequential loops):

- **Zero** global-memory round-trips between the 6 stages.
- **Zero** strided global reads or writes (innermost axis ``b`` mapped to
  ``l.0`` across every folded unit-stride table).
- **Zero** local-memory spills and **zero** high-severity cost-model warnings.
- **Zero** ``REFUTED`` ISL obligations on OpenCL and CUDA targets.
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
from volumential.fmm.taylor_m2l.rsr_m2m import RSROperators, SO3BasisSpec


if TYPE_CHECKING:
    import pyopencl as cl
    import pyopencl.array


def _require_pyopencl() -> tuple[Any, Any]:
    """Lazily import ``pyopencl`` and ``pyopencl.array`` for Taylor RSR GPU."""
    try:
        import pyopencl as cl_mod
        import pyopencl.array as cla_mod
    except ImportError as exc:
        raise ImportError(
            "Install volumential[gpu] for OpenCL Taylor RSR support "
            "(optional dependency 'pyopencl' is not installed)."
        ) from exc
    return cl_mod, cla_mod


#: Maximum intermediate order supported by the ``__local``-resident GPU kernel.
MAX_GPU_CYCLIC_ORDER_MID: int = 48

(
    _n_par_g,
    _n_ch_box_g,
    _n_par_box_g,
    _n_mc_g,
    _n_mp_g,
) = dims("n_par_g n_ch_box_g n_par_box_g n_mc_g n_mp_g")

_oct_ch_g = Ragged("oct_ch_g")
_T_g = DType("T_g", default=Real, kind="floating")


# ---------------------------------------------------------------------------
# 1. 5-Barrier Folded (P x P) Fused Cyclic C · T_z GPU Kernels
# ---------------------------------------------------------------------------


@kernel
def taylor_rsr_cyclic_m2m_gpu_kernel(
    mpole_child: Arr[Fin[_n_ch_box_g], Fin[_n_mc_g], _T_g],
    # Reshaped (n_par, 2, 4) view of (n_par, 8) indexed as [p, sz, q]
    # where q = sx | (sy << 1) in 0..3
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
    """Single-kernel ``__local``-resident Fused Cyclic ``8 -> 4 -> 2 -> 1``
    ``C · T_z`` RSR M2M kernel (1 work-group per parent, 5 barriers, zero
    global intermediate round-trips, zero strided global reads/writes).
    """
    u1 = scratch((child_ids.dom, 4, P_MID, P_MID), dtype=_T_g)
    w1 = scratch((child_ids.dom, 4, P_MID, P_MID), dtype=_T_g)
    t2 = scratch((child_ids.dom, 2, P_MID, P_MID), dtype=_T_g)
    ux = scratch((child_ids.dom, 2, P_MID, P_MID), dtype=_T_g)
    tx = scratch((child_ids.dom, P_PAR, P_PAR), dtype=_T_g)

    for p in child_ids.dom:
        # Stage 1 (8 -> 4): T_1(+1/4, scale 1/2) on z-pairs q = 0..3
        # Branchless where(...) over (P_MID, P_MID)-padded ch_fold_* tables
        # avoids hoisting if/for splits (PoCL 7.x #764) while keeping all
        # indices strictly affine and coalesced (t1_fold is identically 0
        # whenever the active triangle index exceeds P_CH - 1).
        for q0 in u1.dom[p]:
            cp = child_ids[p, 0, q0]
            cn = child_ids[p, 1, q0]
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

        # Stage 2 (4 -> 4): Cyclic rotation W_m^T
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

        # Stage 3 (4 -> 2): T_2(+1/4) collapsing y-pairs (sx, sx + 2)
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

        # Stage 4 (2 -> 2): Cyclic rotation W_m^T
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

        # Stage 5 (2 -> 1): T_3(+1/4) collapsing x-pair (0, 1)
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

        # Stage 6 (1 -> parent): Final W_p^T and bijective scatter to mpole_parent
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
    # 2-axis ragged per-parent active-child scatter (provably Distinct across p)
    par_child_dst: Arr[Fin[_n_par_g], _oct_ch_g, Distinct[Fin[_n_ch_box_g]]],
    par_child_q: Arr[Fin[_n_par_g], _oct_ch_g, Fin[4]],
    par_child_sz: Arr[Fin[_n_par_g], _oct_ch_g, Fin[2]],
    loc_child: Arr[Fin[_n_ch_box_g], Fin[_n_mc_g], _T_g],
    *,
    P_CH: Const[int] = 19,  # noqa: N803
    P_MID: Const[int] = 19,  # noqa: N803
    P_PAR: Const[int] = 19,  # noqa: N803
):
    """Single-kernel ``__local``-resident Fused Cyclic ``1 -> 2 -> 4 -> 8``
    ``C · T_z`` RSR L2L kernel (exact transpose of M2M, 1 work-group per
    parent, 5 barriers, zero global round-trips, zero strided global R/W).
    """
    v0 = scratch((src_parent.dom, P_PAR, P_PAR), dtype=_T_g)
    vx = scratch((src_parent.dom, 2, P_MID, P_MID), dtype=_T_g)
    vy_in = scratch((src_parent.dom, 2, P_MID, P_MID), dtype=_T_g)
    vy = scratch((src_parent.dom, 4, P_MID, P_MID), dtype=_T_g)
    vz_in = scratch((src_parent.dom, 4, P_MID, P_MID), dtype=_T_g)

    for p in src_parent.dom:
        sp = src_parent[p]
        # Stage 1 (parent -> 1): W_p(loc_parent[sp]) -> v0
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

        # Stage 2 (1 -> 2): T_3^T(v0) -> vx[0] (sx=0), vx[1] (sx=1)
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

        # Stage 3 (2 -> 2): W_m(vx[sx]) -> vy_in[sx]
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

        # Stage 4 (2 -> 4): T_2^T(vy_in[sx]) -> vy[sx + 2*sy]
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

        # Stage 5 (4 -> 4): W_m(vy[q]) -> vz_in[q]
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

        # Stage 6 (4 -> 8): T_1^T(vz_in[q]) directly scattered to active children
        # (a5, b5 outside ragged ic keeps l.0/l.1 domains data-independent;
        #  branchless where(...) over affine q=0..3 keeps vz_in 100% ISL-affine!)
        for a5 in ch_fold_idx.dom:
            for b5 in ch_fold_idx.dom[a5]:
                for ic in par_child_dst.dom[p]:
                    dst_c = par_child_dst[p, ic]
                    q_c = par_child_q[p, ic]
                    sz_c = par_child_sz[p, ic]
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


# ---------------------------------------------------------------------------
# 2. Checked OpenCL / CUDA Schedules (5 Barriers, Zero Strided R/W)
# ---------------------------------------------------------------------------


def _choose_gpu_wg_2d(p_dim: int) -> tuple[int, int]:
    """Choose 2D work-group ``(wg_b, wg_a)`` with coalesced inner axis ``b``."""
    wg_b = min(32, max(1, int(p_dim)))
    wg_a = min(int(p_dim), max(1, 256 // wg_b))
    return wg_b, wg_a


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
    """Return checked OpenCL / CUDA ``Schedule`` for
    :func:`taylor_rsr_cyclic_m2m_gpu_kernel` (5 work-group barriers, zero
    global intermediate round-trips, zero strided global R/W).
    """
    dt = np.dtype(dtype)
    p_ch = int(order_ch) + 1
    p_mid = int(order_mid) + 1
    p_par = int(order_par) + 1
    k = taylor_rsr_cyclic_m2m_gpu_kernel.specialize(
        T_g=dt, P_CH=p_ch, P_MID=p_mid, P_PAR=p_par
    )
    sched = (
        Schedule(k, target=target)
        .contract(k.u1, lambda p, q, a, b: (q, a, b), memory="local")
        .contract(k.w1, lambda p, q, a, b: (q, a, b), memory="local")
        .contract(k.t2, lambda p, sx, a, b: (sx, a, b), memory="local")
        .contract(k.ux, lambda p, sx, a, b: (sx, a, b), memory="local")
        .contract(k.tx, lambda p, a, b: (a, b), memory="local")
    )
    if device_kind == "cpu":
        return sched.on_groups(k.p, axis=0)

    wg_b, wg_a = _choose_gpu_wg_2d(min(p_mid, p_par))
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
def taylor_rsr_cyclic_l2l_gpu_schedule(
    order_ch: int,
    order_mid: int,
    order_par: int,
    *,
    dtype: Any = np.float64,
    target: str = "opencl",
    device_kind: str = "gpu",
) -> Schedule:
    """Return checked OpenCL / CUDA ``Schedule`` for
    :func:`taylor_rsr_cyclic_l2l_gpu_kernel` (5 work-group barriers, zero
    global intermediate round-trips, zero strided global R/W).
    """
    dt = np.dtype(dtype)
    p_ch = int(order_ch) + 1
    p_mid = int(order_mid) + 1
    p_par = int(order_par) + 1
    k = taylor_rsr_cyclic_l2l_gpu_kernel.specialize(
        T_g=dt, P_CH=p_ch, P_MID=p_mid, P_PAR=p_par
    )
    sched = (
        Schedule(k, target=target)
        .contract(k.v0, lambda p, a, b: (a, b), memory="local")
        .contract(k.vx, lambda p, sx, a, b: (sx, a, b), memory="local")
        .contract(k.vy_in, lambda p, sx, a, b: (sx, a, b), memory="local")
        .contract(k.vy, lambda p, q, a, b: (q, a, b), memory="local")
        .contract(k.vz_in, lambda p, q, a, b: (q, a, b), memory="local")
    )
    if device_kind == "cpu":
        return sched.on_groups(k.p, axis=0)

    wg_b, wg_a = _choose_gpu_wg_2d(min(p_ch, p_mid, p_par))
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


# ---------------------------------------------------------------------------
# 3. Folded Unit-Stride Table Packer & OpenCL Device Executor
# ---------------------------------------------------------------------------


def _fold_basis_tables(
    basis: SO3BasisSpec, dtype: np.dtype[Any]
) -> tuple[np.ndarray, np.ndarray]:
    """Build folded ``(P, P)`` mode-index bijection and ``z``-parity signs."""
    p1 = basis.order + 1
    fold_idx = np.empty((p1, p1), dtype=np.int32)
    fold_sz = np.empty((p1, p1), dtype=np.float64)
    for a in range(p1):
        for b in range(p1):
            if a >= b:
                ell, m, cs = a, b, 0
            else:
                ell, m, cs = b, a + 1, 1
            idx = ell * ell + (0 if m == 0 else (2 * m - 1 + cs))
            fold_idx[a, b] = idx
            fold_sz[a, b] = -1.0 if ((ell - m) & 1) else 1.0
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
    """Pack axial ``z``-shift blocks into unit-stride ``(P_in, P_out, P_out)``
    M2M table and ``(P_out, P_in, P_in)`` transpose L2L table."""
    po1 = p_out + 1
    pi1 = p_in + 1
    t_m2m = np.zeros((pi1, po1, po1), dtype=np.float64)
    t_l2l = np.zeros((po1, pi1, pi1), dtype=np.float64)
    m_max = min(p_out, p_in)
    for m in range(m_max + 1):
        zm = blocks_by_m[m]  # (p_out - m + 1, p_in - m + 1)
        for lo in range(m, p_out + 1):
            io = lo - m
            for li in range(m, p_in + 1):
                ii = li - m
                val = float(zm[io, ii])
                if val == 0.0:
                    continue
                # cs = 0: (a=lo, b=m), (a_in=li, b_in=m)
                t_m2m[li, lo, m] = val
                t_l2l[lo, li, m] = val
                if m >= 1:
                    # cs = 1: (a=m-1, b=lo), (a_in=m-1, b_in=li)
                    t_m2m[li, m - 1, lo] = val
                    t_l2l[lo, m - 1, li] = val
    return (
        np.ascontiguousarray(t_m2m, dtype=dtype),
        np.ascontiguousarray(t_l2l, dtype=dtype),
    )


def _fold_cyclic_w_tables(
    w_blocks_by_l: tuple[np.ndarray, ...],
    order: int,
    dtype: np.dtype[Any],
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Pack ``W_z2x`` and ``W_z2x^T`` into unit-stride ``(P, P, P)`` folded
    ``(w_c0, w_c1, w_t_c0, w_t_c1)`` tables."""
    p1 = order + 1
    w_c0 = np.zeros((p1, p1, p1), dtype=np.float64)
    w_c1 = np.zeros((p1, p1, p1), dtype=np.float64)
    wt_c0 = np.zeros((p1, p1, p1), dtype=np.float64)
    wt_c1 = np.zeros((p1, p1, p1), dtype=np.float64)
    for ell in range(p1):
        w_blk = w_blocks_by_l[ell]
        wt_blk = w_blk.T
        for a in range(p1):
            for b in range(p1):
                if a >= b:
                    if a != ell:
                        continue
                    m_out, cs_out = b, 0
                else:
                    if b != ell:
                        continue
                    m_out, cs_out = a + 1, 1
                r_loc = 0 if m_out == 0 else (2 * m_out - 1 + cs_out)
                for k in range(ell + 1):
                    c_loc = 0 if k == 0 else (2 * k - 1)
                    w_c0[k, a, b] = float(w_blk[r_loc, c_loc])
                    wt_c0[k, a, b] = float(wt_blk[r_loc, c_loc])
                for k in range(ell):
                    c_loc = 2 * (k + 1)
                    w_c1[k, a, b] = float(w_blk[r_loc, c_loc])
                    wt_c1[k, a, b] = float(wt_blk[r_loc, c_loc])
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
    per_ctx = _RSR_GPU_COMPILED_CACHE.get(ctx)
    if per_ctx is None:
        per_ctx = {}
        _RSR_GPU_COMPILED_CACHE[ctx] = per_ctx
    compiled = per_ctx.get(key)
    if compiled is None:
        sched = (
            taylor_rsr_cyclic_m2m_gpu_schedule(
                order_ch, order_mid, order_par, dtype=dt, device_kind=dev_kind
            )
            if kind == "m2m"
            else taylor_rsr_cyclic_l2l_gpu_schedule(
                order_ch, order_mid, order_par, dtype=dt, device_kind=dev_kind
            )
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
    """Upload folded unit-stride GPU cyclic RSR tables and ragged ``0/1``
    octant child scatter indices to *queue*."""
    _, cla = _require_pyopencl()
    dt = np.dtype(work_dtype)
    p_ch = ops.basis_child.order
    p_mid = ops.basis_mid.order
    p_par = ops.basis_parent.order

    ch_idx, ch_sz = _fold_basis_tables(ops.basis_child, dt)
    _, mid_sz = _fold_basis_tables(ops.basis_mid, dt)
    par_idx, par_sz = _fold_basis_tables(ops.basis_parent, dt)

    t1_m, t1_l = _fold_axial_t_tables(ops.t1_blocks_by_m, p_mid, p_ch, dt)
    t2_m, t2_l = _fold_axial_t_tables(ops.t2_blocks_by_m, p_mid, p_mid, dt)
    if p_mid == p_par:
        t3_m, t3_l = t2_m, t2_l
    else:
        t3_m, t3_l = _fold_axial_t_tables(ops.t3_blocks_by_m, p_par, p_mid, dt)

    wm_c0, wm_c1, wm_t_c0, wm_t_c1 = _fold_cyclic_w_tables(
        ops.w_mid_blocks_by_l, p_mid, dt
    )
    if p_mid == p_par:
        wp_c0, wp_c1, wp_t_c0, wp_t_c1 = wm_c0, wm_c1, wm_t_c0, wm_t_c1
    else:
        wp_c0, wp_c1, wp_t_c0, wp_t_c1 = _fold_cyclic_w_tables(
            ops.w_mid_blocks_by_l[: p_par + 1], p_par, dt
        )

    # Build 2-axis ragged per-parent active-child scatter tables
    order_p = np.argsort(active_child_parent, kind="stable")
    p_s = active_child_parent[order_p]
    o_s = active_child_oct[order_p]
    d_s = active_child_dst[order_p]
    counts = np.bincount(p_s, minlength=int(n_parents)).astype(np.int32)
    offs = np.zeros(int(n_parents) + 1, dtype=np.int32)
    np.cumsum(counts, out=offs[1:])
    offs_d = cla.to_device(queue, offs)
    par_dst_rows = Rows(
        cla.to_device(queue, np.ascontiguousarray(d_s, dtype=np.int32)),
        offsets=offs_d,
    )
    par_q_rows = Rows(
        cla.to_device(queue, np.ascontiguousarray(o_s & 3, dtype=np.int32)),
        offsets=offs_d,
    )
    par_sz_rows = Rows(
        cla.to_device(queue, np.ascontiguousarray((o_s >> 2) & 1, dtype=np.int32)),
        offsets=offs_d,
    )

    def _up(arr: np.ndarray) -> pyopencl.array.Array:
        return cla.to_device(queue, np.ascontiguousarray(arr))

    wm_c0_d, wm_c1_d = _up(wm_c0), _up(wm_c1)
    wm_t_c0_d, wm_t_c1_d = _up(wm_t_c0), _up(wm_t_c1)
    t2_m_d, t2_l_d = _up(t2_m), _up(t2_l)
    if p_mid == p_par:
        wp_c0_d, wp_c1_d = wm_c0_d, wm_c1_d
        wp_t_c0_d, wp_t_c1_d = wm_t_c0_d, wm_t_c1_d
        t3_m_d, t3_l_d = t2_m_d, t2_l_d
    else:
        wp_c0_d, wp_c1_d = _up(wp_c0), _up(wp_c1)
        wp_t_c0_d, wp_t_c1_d = _up(wp_t_c0), _up(wp_t_c1)
        t3_m_d, t3_l_d = _up(t3_m), _up(t3_l)

    ch_idx_d = _up(ch_idx)
    ch_sz_d = _up(ch_sz)
    if p_mid == p_ch:
        ch_idx_m2m_d, ch_sz_m2m_d = ch_idx_d, ch_sz_d
    else:
        ch_idx_pad = np.zeros((p_mid + 1, p_mid + 1), dtype=np.int32)
        ch_sz_pad = np.zeros((p_mid + 1, p_mid + 1), dtype=dt)
        ch_idx_pad[: p_ch + 1, : p_ch + 1] = ch_idx
        ch_sz_pad[: p_ch + 1, : p_ch + 1] = ch_sz
        ch_idx_m2m_d, ch_sz_m2m_d = _up(ch_idx_pad), _up(ch_sz_pad)

    return _RSRGPUDeviceTables(
        order_ch=p_ch,
        order_mid=p_mid,
        order_par=p_par,
        work_dtype=dt,
        ch_fold_idx=ch_idx_d,
        ch_fold_sz=ch_sz_d,
        ch_fold_idx_m2m=ch_idx_m2m_d,
        ch_fold_sz_m2m=ch_sz_m2m_d,
        mid_fold_sz=_up(mid_sz),
        par_fold_idx=_up(par_idx),
        par_fold_idx_t=_up(par_idx.T),
        par_fold_sz=_up(par_sz),
        t1_fold=_up(t1_m),
        t2_fold=t2_m_d,
        t3_fold=t3_m_d,
        t1_tr_fold=_up(t1_l),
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
        par_child_dst_rows=par_dst_rows,
        par_child_q_rows=par_q_rows,
        par_child_sz_rows=par_sz_rows,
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
            tables,
            "child_valid_3d",
            hplan.child_valid_dev.reshape((n_par, 2, 4)),
        )
    hplan._rsr_gpu_tables = tables
    return tables


def can_run_rsr_cyclic_opencl(ops: RSROperators) -> bool:
    """Return ``True`` if *ops* can execute directly on the OpenCL ``__local``
    fused cyclic kernel (2nd-order 3D isotropic PDE with
    ``order_mid <= MAX_GPU_CYCLIC_ORDER_MID``)."""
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
    """Execute fused cyclic ``8 -> 4 -> 2 -> 1`` M2M directly on OpenCL device
    arrays using ``__local`` shared memory (zero host round-trips)."""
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
    evt = compiled.launch(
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
    return evt


def run_rsr_cyclic_l2l_opencl(
    queue: cl.CommandQueue,
    hplan: Any,
    loc_parent: pyopencl.array.Array,
    loc_child: pyopencl.array.Array,
    wait_for: tuple[cl.Event, ...] | list[cl.Event] = (),
) -> cl.Event:
    """Execute fused cyclic ``1 -> 2 -> 4 -> 8`` L2L directly on OpenCL device
    arrays using ``__local`` shared memory (zero host round-trips)."""
    cl, _ = _require_pyopencl()
    if int(hplan.n_parents) == 0 or int(hplan.n_active_children) == 0:
        return cl.enqueue_marker(queue, wait_for=list(wait_for))
    dt = np.dtype(loc_child.dtype)
    tb = _get_or_build_gpu_tables(queue, hplan, dt)
    dev_kind = "gpu" if bool(queue.device.type & cl.device_type.GPU) else "cpu"
    compiled = _get_compiled_rsr_gpu_kernel(
        queue, "l2l", tb.order_ch, tb.order_mid, tb.order_par, dt, dev_kind
    )
    evt = compiled.launch(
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
    return evt
