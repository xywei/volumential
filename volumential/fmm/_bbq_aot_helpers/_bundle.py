# SPDX-License-Identifier: MIT
"""Loopty ``StageBundle`` compiler and shared array/scale helpers for BBQ."""

from __future__ import annotations

import contextlib
import math
from typing import Any

import numpy as np
from loopty import Schedule, StageBundle
from loopty.ir.lir_schedule import DisjointWriteContract
from loopty.runtime import num_threads as _loopty_num_threads
from loopty.special import barycentric_weights_and_diff_matrix
from scipy import special as sp_special

from volumential.fmm._bbq_aot_helpers._quad_kernels import (
    MAX_Q,
    bbq_build_pair_blocks_kernel,
    bbq_build_self_blocks_kernel,
    bbq_closest_point_pairs_kernel,
    bbq_rrqr_compress_blocks_kernel,
    bbq_self_apply_kernel,
    bbq_touching_sinh_apply_kernel,
)
from volumential.fmm._bbq_aot_helpers._sh_kernels import (
    bbq_build_p2l_transfers_kernel,
    bbq_eval_outgoing_pts_kernel,
    bbq_eval_reg_basis_balls_kernel,
    bbq_p2l_surface_kernel,
    bbq_target_specific_addthm_kernel,
    octree_l2l_to_ball_kernel,
    octree_leaf_l2p_pts_kernel,
    octree_m2l_apply_phi_kernel,
    octree_m2l_eval_phi_kernel,
    octree_p2m_sh_kernel,
    qbx_near_p2l_eval_kernel,
)
from volumential.fmm._bbq_aot_helpers._sh_primitives import MAX_ORDER_P2


_EXT_EXTRA_CFLAGS: tuple[str, ...] = (
    "-fno-wrapv",
    "-ffp-contract=fast",
    "-fno-math-errno",
    "-fno-trapping-math",
)

_LAGRANGE_CACHE: dict[
    tuple[int, bytes], tuple[np.ndarray, np.ndarray, np.ndarray]
] = {}


@contextlib.contextmanager
def _thread_scope(n_threads: int):
    """Temporarily set OpenMP threads via ``loopty.runtime`` when positive."""
    if int(n_threads) > 0:
        with _loopty_num_threads(int(n_threads)):
            yield
    else:
        yield


def _as_f64(arr: Any) -> np.ndarray:
    """Return a C-contiguous ``float64`` view/array."""
    return np.ascontiguousarray(arr, dtype=np.float64)


def _as_i32(arr: Any) -> np.ndarray:
    """Return a C-contiguous ``int32`` view/array."""
    return np.ascontiguousarray(arr, dtype=np.int32)


def _as_i64(arr: Any) -> np.ndarray:
    """Return a C-contiguous ``int64`` view/array."""
    return np.ascontiguousarray(arr, dtype=np.int64)


def _pack_c128(
    re_arr: Any, im_arr: Any
) -> np.ndarray[Any, np.dtype[np.complex128]]:
    """Pack split real/imag arrays into a contiguous ``complex128`` array."""
    out: np.ndarray[Any, np.dtype[np.complex128]] = np.empty(
        np.asarray(re_arr).shape, dtype=np.complex128
    )
    out.real = re_arr
    out.imag = im_arr
    return out


def _reg_scale_ell(
    order: int, kernel_code: int, param: float, radius: float
) -> np.ndarray:
    """Compute length-34 regular radial scale factors for one ball/box."""
    sc = np.ones(MAX_ORDER_P2, dtype=np.float64)
    if kernel_code == 1:
        ell = np.arange(order + 1, dtype=np.int64)
        vals = sp_special.spherical_in(ell, float(param) * float(radius))
        sc[: order + 1] = np.maximum(vals, 1e-300)
    elif kernel_code == 2:
        df = 1.0
        pz = 1.0
        zr = float(param) * float(radius)
        for ell in range(order + 1):
            if ell > 0:
                df *= float(2 * ell + 1)
                pz *= zr
            sc[ell] = max(pz / df, 1e-300)
    return sc


def _out_scale_ell(
    order: int, kernel_code: int, param: float, radius: float
) -> np.ndarray:
    """Compute length-34 outgoing radial scale factors for one ball/box."""
    sc = np.ones(MAX_ORDER_P2, dtype=np.float64)
    if kernel_code == 1:
        ell = np.arange(order + 1, dtype=np.int64)
        vals = sp_special.spherical_in(ell, float(param) * float(radius))
        sc[: order + 1] = (2.0 * float(param) / math.pi) * vals
    elif kernel_code == 2:
        df = 1.0
        pz = 1.0
        zr = float(param) * float(radius)
        for ell in range(order + 1):
            if ell > 0:
                df *= float(2 * ell + 1)
                pz *= zr
            sc[ell] = float(param) * (pz / df)
    return sc


def _lagrange_tables(
    q: int, gl_x: Any, bary_w: Any
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return cached padded ``(gl_x, bary_w, diff_mat)`` of size ``20``."""
    gx_in = _as_f64(gl_x).ravel()[:q]
    key = (int(q), gx_in.tobytes())
    cached = _LAGRANGE_CACHE.get(key)
    if cached is not None:
        return cached
    bw_exact, d_exact = barycentric_weights_and_diff_matrix(gx_in)
    gx_pad = np.zeros(MAX_Q, dtype=np.float64)
    bw_pad = np.zeros(MAX_Q, dtype=np.float64)
    d_pad = np.zeros((MAX_Q, MAX_Q), dtype=np.float64)
    gx_pad[:q] = gx_in
    bw_in = _as_f64(bary_w).ravel()[:q]
    bw_pad[:q] = bw_in if bw_in.size == q else bw_exact
    d_pad[:q, :q] = d_exact
    for arr in (gx_pad, bw_pad, d_pad):
        arr.setflags(write=False)
    res = (gx_pad, bw_pad, d_pad)
    if len(_LAGRANGE_CACHE) < 64:
        _LAGRANGE_CACHE[key] = res
    return res


def _build_bbq_stage_map() -> dict[str, Any]:
    """Construct scheduled ``LIRSchedule`` map for all Fast BBQ helpers."""
    p2l_transfer_contract = DisjointWriteContract(
        loop_var="p",
        buffers=("t_data",),
        statement=(
            "pair_t_off prefix sums partition t_data into disjoint "
            "per-pair output ranges"
        ),
    )

    stages: dict[str, Any] = {
        "eval_reg_basis_balls_f64": Schedule(
            bbq_eval_reg_basis_balls_kernel
        ).parallelize_disjoint("b"),
        "closest_point_pairs_f64": Schedule(bbq_closest_point_pairs_kernel)
        .parallelize_disjoint("p")
        .schedule_dynamic("p", policy="dynamic", chunk=8),
    }

    for suffix, dt, is_c in (
        ("f64", np.float64, False),
        ("c128", np.complex128, True),
    ):
        stages[f"eval_outgoing_pts_{suffix}"] = Schedule(
            bbq_eval_outgoing_pts_kernel.specialize(T_RC=dt, is_complex=is_c)
        )
        stages[f"p2l_surface_{suffix}"] = (
            Schedule(
                bbq_p2l_surface_kernel.specialize(T_RC=dt, is_complex=is_c)
            )
            .parallelize_disjoint("b")
            .schedule_dynamic("b", policy="dynamic", chunk=4)
        )
        stages[f"octree_p2m_sh_{suffix}"] = (
            Schedule(octree_p2m_sh_kernel.specialize(T_RC=dt))
            .parallelize_disjoint("b")
            .schedule_dynamic("b", policy="dynamic", chunk=2)
        )
        stages[f"octree_m2l_eval_phi_{suffix}"] = Schedule(
            octree_m2l_eval_phi_kernel.specialize(T_RC=dt, is_complex=is_c)
        ).parallelize_disjoint("g")
        stages[f"octree_m2l_apply_phi_{suffix}"] = (
            Schedule(octree_m2l_apply_phi_kernel.specialize(T_RC=dt))
            .parallelize_disjoint("b")
            .schedule_dynamic("b", policy="dynamic", chunk=2)
        )
        stages[f"octree_l2l_to_ball_{suffix}"] = (
            Schedule(
                octree_l2l_to_ball_kernel.specialize(T_RC=dt, is_complex=is_c)
            )
            .parallelize_disjoint("b")
            .schedule_dynamic("b", policy="dynamic", chunk=4)
        )
        stages[f"octree_leaf_l2p_pts_{suffix}"] = Schedule(
            octree_leaf_l2p_pts_kernel.specialize(T_RC=dt)
        ).parallelize_disjoint("t")
        stages[f"build_p2l_transfers_{suffix}"] = (
            Schedule(
                bbq_build_p2l_transfers_kernel.specialize(
                    T_RC=dt, is_complex=is_c
                )
            )
            .parallelize_disjoint("p", contract=p2l_transfer_contract)
            .schedule_dynamic("p", policy="dynamic", chunk=4)
        )
        stages[f"qbx_near_p2l_eval_{suffix}"] = (
            Schedule(
                qbx_near_p2l_eval_kernel.specialize(T_RC=dt, is_complex=is_c)
            )
            .parallelize_disjoint("t")
            .schedule_dynamic("t", policy="dynamic", chunk=16)
        )
        stages[f"target_specific_addthm_{suffix}"] = (
            Schedule(
                bbq_target_specific_addthm_kernel.specialize(
                    T_RC=dt, is_complex=is_c
                )
            )
            .parallelize_disjoint("t")
            .schedule_dynamic("t", policy="dynamic", chunk=16)
        )
        stages[f"self_apply_{suffix}"] = Schedule(
            bbq_self_apply_kernel.specialize(T_RC=dt, is_complex=is_c)
        ).parallelize_disjoint("p")
        stages[f"build_self_blocks_{suffix}"] = Schedule(
            bbq_build_self_blocks_kernel.specialize(T_RC=dt, is_complex=is_c)
        ).parallelize_disjoint("p")
        stages[f"touching_sinh_apply_{suffix}"] = (
            Schedule(
                bbq_touching_sinh_apply_kernel.specialize(
                    T_RC=dt, is_complex=is_c
                )
            )
            .parallelize_disjoint("i")
            .schedule_dynamic("i", policy="dynamic", chunk=2)
        )
        stages[f"build_pair_blocks_{suffix}"] = (
            Schedule(
                bbq_build_pair_blocks_kernel.specialize(
                    T_RC=dt, is_complex=is_c
                )
            )
            .parallelize_disjoint("p")
            .schedule_dynamic("p", policy="dynamic", chunk=4)
        )
        stages[f"rrqr_compress_blocks_{suffix}"] = (
            Schedule(bbq_rrqr_compress_blocks_kernel.specialize(T_RC=dt))
            .parallelize_disjoint("p")
            .schedule_dynamic("p", policy="dynamic", chunk=4)
        )
    return stages


def compile_bbq_stage_bundle() -> tuple[Any | None, bool]:
    """Compile all Fast BBQ Loopty kernels into one cached ``StageBundle``."""
    stages = _build_bbq_stage_map()
    for omp, nat in ((True, True), (False, True), (False, False)):
        try:
            bundle = StageBundle(
                stages,
                name="volumential_bbq_helpers_v021",
                openmp=omp,
                opt_level=3,
                native=nat,
                extra_flags=_EXT_EXTRA_CFLAGS,
                cache=True,
                compose_inner_contracts=True,
            ).compile()
            return bundle, omp
        except Exception:
            continue
    return None, False
