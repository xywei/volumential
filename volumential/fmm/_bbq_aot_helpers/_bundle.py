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
    bbq_closest_point_pairs_kernel,
    bbq_rrqr_compress_blocks_kernel,
    bbq_self_quad_kernel,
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
)
from volumential.fmm._bbq_aot_helpers._sh_primitives import MAX_ORDER_P2


_EXT_EXTRA_CFLAGS = (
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


def _as_c128(arr: Any) -> np.ndarray:
    """Return a C-contiguous ``complex128`` view/array."""
    return np.ascontiguousarray(arr, dtype=np.complex128)


def _as_rc(arr: Any, is_complex: bool) -> np.ndarray:
    """Return a C-contiguous ``complex128`` or ``float64`` array."""
    return _as_c128(arr) if is_complex else _as_f64(arr)


def _as_i32(arr: Any) -> np.ndarray:
    """Return a C-contiguous ``int32`` view/array."""
    return np.ascontiguousarray(arr, dtype=np.int32)


def _as_i64(arr: Any) -> np.ndarray:
    """Return a C-contiguous ``int64`` view/array."""
    return np.ascontiguousarray(arr, dtype=np.int64)


def _scale_ell(
    order: int, kernel_code: int, param: float, radius: float, *, outgoing: bool
) -> np.ndarray:
    """Compute length-34 regular or outgoing radial scale factors."""
    sc = np.ones(MAX_ORDER_P2, dtype=np.float64)
    p_val, r_val = float(param), float(radius)
    if kernel_code == 1:
        vals = sp_special.spherical_in(
            np.arange(order + 1, dtype=np.int64), p_val * r_val
        )
        sc[: order + 1] = (
            (2.0 * p_val / math.pi) * vals if outgoing else np.maximum(vals, 1e-300)
        )
    elif kernel_code == 2:
        df, pz, zr = 1.0, 1.0, p_val * r_val
        for ell in range(order + 1):
            if ell > 0:
                df *= float(2 * ell + 1)
                pz *= zr
            sc[ell] = p_val * (pz / df) if outgoing else max(pz / df, 1e-300)
    return sc


def _reg_scale_ell(
    order: int, kernel_code: int, param: float, radius: float
) -> np.ndarray:
    """Compute length-34 regular radial scale factors for one ball/box."""
    return _scale_ell(order, kernel_code, param, radius, outgoing=False)


def _out_scale_ell(
    order: int, kernel_code: int, param: float, radius: float
) -> np.ndarray:
    """Compute length-34 outgoing radial scale factors for one ball/box."""
    return _scale_ell(order, kernel_code, param, radius, outgoing=True)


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
    gx_pad, bw_pad = (
        np.zeros(MAX_Q, dtype=np.float64),
        np.zeros(MAX_Q, dtype=np.float64),
    )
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
    p2l_contract = DisjointWriteContract(
        loop_var="p",
        buffers=("t_data",),
        statement=(
            "pair_t_off prefix sums partition t_data into disjoint per-pair ranges"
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
    rc_specs: tuple[tuple[str, Any, bool, str | None, int, Any], ...] = (
        ("eval_outgoing_pts", bbq_eval_outgoing_pts_kernel, True, None, 0, None),
        ("p2l_surface", bbq_p2l_surface_kernel, True, "b", 4, None),
        ("octree_p2m_sh", octree_p2m_sh_kernel, False, "b", 2, None),
        ("octree_m2l_eval_phi", octree_m2l_eval_phi_kernel, True, "g", 0, None),
        ("octree_m2l_apply_phi", octree_m2l_apply_phi_kernel, False, "b", 2, None),
        ("octree_l2l_to_ball", octree_l2l_to_ball_kernel, True, "b", 4, None),
        ("octree_leaf_l2p_pts", octree_leaf_l2p_pts_kernel, False, "t", 0, None),
        (
            "build_p2l_transfers",
            bbq_build_p2l_transfers_kernel,
            True,
            "p",
            4,
            p2l_contract,
        ),
        (
            "target_specific_addthm",
            bbq_target_specific_addthm_kernel,
            True,
            "t",
            16,
            None,
        ),
        (
            "self_apply",
            bbq_self_quad_kernel.specialize(build_blocks=False),
            True,
            "p",
            0,
            None,
        ),
        (
            "build_self_blocks",
            bbq_self_quad_kernel.specialize(build_blocks=True),
            True,
            "p",
            0,
            None,
        ),
        ("touching_sinh_apply", bbq_touching_sinh_apply_kernel, True, "i", 2, None),
        ("build_pair_blocks", bbq_build_pair_blocks_kernel, True, "p", 4, None),
        (
            "rrqr_compress_blocks",
            bbq_rrqr_compress_blocks_kernel,
            False,
            "p",
            4,
            None,
        ),
    )
    for suffix, dt, is_c in (
        ("f64", np.float64, False),
        ("c128", np.complex128, True),
    ):
        for prefix, knl, has_ic, ploop, chunk, contract in rc_specs:
            spec_knl = (
                knl.specialize(T_RC=dt, is_complex=is_c)
                if has_ic
                else knl.specialize(T_RC=dt)
            )
            sched = Schedule(spec_knl)
            if ploop is not None:
                sched = (
                    sched.parallelize_disjoint(ploop, contract=contract)
                    if contract is not None
                    else sched.parallelize_disjoint(ploop)
                )
                if chunk > 0:
                    sched = sched.schedule_dynamic(
                        ploop, policy="dynamic", chunk=chunk
                    )
            stages[f"{prefix}_{suffix}"] = sched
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
