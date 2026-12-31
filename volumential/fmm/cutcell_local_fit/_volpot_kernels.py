# SPDX-License-Identifier: MIT
"""Compiled OpenMP Loopty kernels for cut-cell volume-potential near-field work.

Accelerates the near-field stages of
:func:`volumential.fmm.cutcell_local_fit.bvp._eval_volume_potential_multilevel`
using checked ``@kernel(non_polyhedral=True)`` definitions compiled into one
OpenMP shared library via :class:`loopty.StageBundle`:

1. ``naive_sub_8pt_kernel``: exact coordinate-difference subtraction of the
   naive ``8^3`` Gauss sum (and optional gradient) with exact ``r2 > 0.0``
   self-node omission matching the global FMM/direct sum.
2. ``upsampled_ring_kernel``: zero-allocation tensor-product ``q^3`` Gauss ring
   accumulation (potential and optional gradient) parallelized across targets.
3. ``apply_exact_rows_kernel``: zero-copy contraction of cached exact
   :func:`~volumential.tables.identity.identity_cardinal_rows` against leaf
   densities ``f_arr[b]``.
"""

from __future__ import annotations

import math
import threading
from typing import Any

import loopty
import numpy as np
from loopty import Arr, Const, Fin, Schedule, dims, kernel

from volumential._runtime.native_c_backend import native_c_available


_n_tgt, _n_ptr, _n_pairs, _n_box, _n_grad_tgt, _n_slot, _n_q1 = dims(
    "n_tgt n_ptr n_pairs n_box n_grad_tgt n_slot n_q1"
)

_DUMMY_GRAD_OUT = np.zeros((1, 3), dtype=np.float64)


@kernel(non_polyhedral=True)
def naive_sub_8pt_kernel(
    tgt_ptr: Arr[Fin[_n_ptr], np.int64],  # pyright: ignore
    pair_bi: Arr[Fin[_n_pairs], np.int64],  # pyright: ignore
    targets: Arr[Fin[_n_tgt], Fin[3], np.float64],  # pyright: ignore
    box_nodes_1d: Arr[Fin[_n_box], Fin[3], Fin[8], np.float64],  # pyright: ignore
    charge_8: Arr[Fin[_n_box], Fin[512], np.float64],  # pyright: ignore
    out_pot: Arr[Fin[_n_tgt], np.float64],  # pyright: ignore
    out_grad: Arr[Fin[_n_grad_tgt], Fin[3], np.float64],  # pyright: ignore
    compute_grad: Const[bool],  # pyright: ignore
):
    """Subtract naive ``8^3`` near-box sums using precomputed node coordinates."""
    for t in Fin[_n_tgt]:
        tx = targets[t, 0]
        ty = targets[t, 1]
        tz = targets[t, 2]
        pot_acc = 0.0
        gx_acc = 0.0
        gy_acc = 0.0
        gz_acc = 0.0
        p = tgt_ptr[t]
        p1 = tgt_ptr[t + 1]
        while p < p1:
            b = pair_bi[p]
            for i in range(8):
                sx = box_nodes_1d[b, 0, i]
                dx = tx - sx
                dx2 = dx * dx
                i_off = i * 64
                for j in range(8):
                    sy = box_nodes_1d[b, 1, j]
                    dy = ty - sy
                    dxy2 = dx2 + dy * dy
                    ij_off = i_off + j * 8
                    for k in range(8):
                        sz = box_nodes_1d[b, 2, k]
                        dz = tz - sz
                        r2 = dxy2 + dz * dz
                        if r2 > 0.0:
                            inv_r = 1.0 / math.sqrt(r2)
                            q_val = charge_8[b, ij_off + k]
                            pot_acc += q_val * inv_r
                            if compute_grad:
                                fac = q_val * (inv_r * inv_r * inv_r)
                                gx_acc += fac * dx
                                gy_acc += fac * dy
                                gz_acc += fac * dz
            p += 1
        out_pot[t] = out_pot[t] - pot_acc
        if compute_grad:
            out_grad[t, 0] = out_grad[t, 0] + gx_acc
            out_grad[t, 1] = out_grad[t, 1] + gy_acc
            out_grad[t, 2] = out_grad[t, 2] + gz_acc


@kernel(non_polyhedral=True)
def upsampled_ring_kernel(
    tgt_ptr: Arr[Fin[_n_ptr], np.int64],  # pyright: ignore
    pair_bi: Arr[Fin[_n_pairs], np.int64],  # pyright: ignore
    pair_slot: Arr[Fin[_n_pairs], np.int64],  # pyright: ignore
    targets: Arr[Fin[_n_tgt], Fin[3], np.float64],  # pyright: ignore
    leaf_lo: Arr[Fin[_n_box], Fin[3], np.float64],  # pyright: ignore
    leaf_h: Arr[Fin[_n_box], np.float64],  # pyright: ignore
    nodes_1d: Arr[Fin[_n_q1], np.float64],  # pyright: ignore
    fb_q: Arr[
        Fin[_n_slot], Fin[_n_q1], Fin[_n_q1], Fin[_n_q1], np.float64
    ],  # pyright: ignore
    out_pot: Arr[Fin[_n_tgt], np.float64],  # pyright: ignore
    out_grad: Arr[Fin[_n_grad_tgt], Fin[3], np.float64],  # pyright: ignore
    compute_grad: Const[bool],  # pyright: ignore
):
    """Accumulate tensor-product ``q^3`` upsampled Gauss near-ring contributions."""
    for t in Fin[_n_tgt]:
        tx = targets[t, 0]
        ty = targets[t, 1]
        tz = targets[t, 2]
        acc = 0.0
        gx_acc = 0.0
        gy_acc = 0.0
        gz_acc = 0.0
        p = tgt_ptr[t]
        p1 = tgt_ptr[t + 1]
        while p < p1:
            b = pair_bi[p]
            slot = pair_slot[p]
            hb = leaf_h[b]
            inv_h = 1.0 / hb
            ux = (tx - leaf_lo[b, 0]) * inv_h
            uy = (ty - leaf_lo[b, 1]) * inv_h
            uz = (tz - leaf_lo[b, 2]) * inv_h
            box_acc = 0.0
            bgx = 0.0
            bgy = 0.0
            bgz = 0.0
            for i in Fin[_n_q1]:
                dx = ux - nodes_1d[i]
                dx2 = dx * dx
                for j in Fin[_n_q1]:
                    dy = uy - nodes_1d[j]
                    dxy2 = dx2 + dy * dy
                    for k in Fin[_n_q1]:
                        dz = uz - nodes_1d[k]
                        r2 = dxy2 + dz * dz
                        inv_r = 1.0 / math.sqrt(r2)
                        qv = fb_q[slot, i, j, k]
                        box_acc += qv * inv_r
                        if compute_grad:
                            fac = qv * (inv_r * inv_r * inv_r)
                            bgx -= fac * dx
                            bgy -= fac * dy
                            bgz -= fac * dz
            acc += (hb * hb) * box_acc
            if compute_grad:
                gx_acc += hb * bgx
                gy_acc += hb * bgy
                gz_acc += hb * bgz
            p += 1
        out_pot[t] = out_pot[t] + acc
        if compute_grad:
            out_grad[t, 0] = out_grad[t, 0] + gx_acc
            out_grad[t, 1] = out_grad[t, 1] + gy_acc
            out_grad[t, 2] = out_grad[t, 2] + gz_acc


@kernel(non_polyhedral=True)
def apply_exact_rows_kernel(
    tgt_ptr: Arr[Fin[_n_ptr], np.int64],  # pyright: ignore
    pair_bi: Arr[Fin[_n_pairs], np.int64],  # pyright: ignore
    leaf_h: Arr[Fin[_n_box], np.float64],  # pyright: ignore
    exact_rows: Arr[Fin[_n_pairs], Fin[512], np.float64],  # pyright: ignore
    f_arr: Arr[Fin[_n_box], Fin[512], np.float64],  # pyright: ignore
    out_pot: Arr[Fin[_n_tgt], np.float64],  # pyright: ignore
):
    """Contract cached ``identity_cardinal_rows`` against leaf densities in place."""
    for t in Fin[_n_tgt]:
        acc = 0.0
        p = tgt_ptr[t]
        p1 = tgt_ptr[t + 1]
        while p < p1:
            b = pair_bi[p]
            hb = leaf_h[b]
            dot = 0.0
            for j in range(512):
                dot += exact_rows[p, j] * f_arr[b, j]
            acc += (hb * hb) * dot
            p += 1
        out_pot[t] = out_pot[t] + acc


_VOLPOT_STAGES: dict[str, tuple[Any, dict[str, Any], str, int]] = {
    "naive_sub_8pt_pot": (naive_sub_8pt_kernel, {"compute_grad": False}, "t", 32),
    "naive_sub_8pt_grad": (naive_sub_8pt_kernel, {"compute_grad": True}, "t", 16),
    "upsampled_ring": (upsampled_ring_kernel, {"compute_grad": False}, "t", 16),
    "upsampled_ring_grad": (upsampled_ring_kernel, {"compute_grad": True}, "t", 16),
    "apply_exact_rows": (apply_exact_rows_kernel, {}, "t", 32),
}

_BUNDLE_LOCK = threading.Lock()
_BUNDLE_STATE: dict[str, Any] = {"attempted": False, "stages": None}


def cutcell_volpot_schedule(stage_name: str) -> Schedule:
    """Return the checked CPU OpenMP :class:`loopty.Schedule` for *stage_name*."""
    kern, const_kw, loop_name, dyn_chunk = _VOLPOT_STAGES[stage_name]
    spec = kern.specialize(**const_kw) if const_kw else kern
    return (
        Schedule(spec, target="c")
        .parallelize_disjoint(loop_name)
        .schedule_dynamic(loop_name, chunk=dyn_chunk)
    )


def _get_compiled_stages() -> dict[str, Any] | None:
    """Compile and cache all volume-potential near-field stages in one bundle."""
    if _BUNDLE_STATE["attempted"]:
        return _BUNDLE_STATE["stages"]
    with _BUNDLE_LOCK:
        if _BUNDLE_STATE["attempted"]:
            return _BUNDLE_STATE["stages"]
        stage_bundle_cls = getattr(loopty, "StageBundle", None)
        if not native_c_available() or stage_bundle_cls is None:
            _BUNDLE_STATE["attempted"] = True
            return None
        schedules = {name: cutcell_volpot_schedule(name) for name in _VOLPOT_STAGES}
        compiled = stage_bundle_cls(
            schedules, name="volumential_cutcell_volpot_v3", openmp=True
        ).compile()
        _BUNDLE_STATE["stages"] = {name: compiled[name] for name in schedules}
        _BUNDLE_STATE["attempted"] = True
        return _BUNDLE_STATE["stages"]


def _f64(arr: Any) -> np.ndarray:
    """Return a contiguous float64 view/copy of *arr*."""
    return np.ascontiguousarray(arr, dtype=np.float64)


def _i64(arr: Any) -> np.ndarray:
    """Return a contiguous int64 view/copy of *arr*."""
    return np.ascontiguousarray(arr, dtype=np.int64)


def subtract_naive_8pt_compiled(
    tgt_ptr: np.ndarray,
    pair_bi: np.ndarray,
    targets: np.ndarray,
    box_nodes_1d: np.ndarray,
    charge_8: np.ndarray,
    out_pot: np.ndarray,
    out_grad: np.ndarray | None = None,
) -> bool:
    """Subtract naive ``8^3`` near-box sums in OpenMP C99; returns ``False`` on
    fallback."""
    stages = _get_compiled_stages()
    if stages is None:
        return False
    if len(pair_bi) == 0 or len(targets) == 0:
        return True
    stage = "naive_sub_8pt_grad" if out_grad is not None else "naive_sub_8pt_pot"
    stages[stage](
        tgt_ptr=_i64(tgt_ptr),
        pair_bi=_i64(pair_bi),
        targets=_f64(targets),
        box_nodes_1d=_f64(box_nodes_1d),
        charge_8=_f64(charge_8),
        out_pot=out_pot,
        out_grad=out_grad if out_grad is not None else _DUMMY_GRAD_OUT,
    )
    return True


def eval_upsampled_ring_compiled(
    tgt_ptr: np.ndarray,
    pair_bi: np.ndarray,
    pair_slot: np.ndarray,
    targets: np.ndarray,
    leaf_lo: np.ndarray,
    leaf_h: np.ndarray,
    nodes_1d: np.ndarray,
    fb_q: np.ndarray,
    out_pot: np.ndarray,
    out_grad: np.ndarray | None = None,
) -> bool:
    """Accumulate one upsampled ``q^3`` ring in OpenMP C99; returns ``False`` on
    fallback."""
    stages = _get_compiled_stages()
    if stages is None:
        return False
    if len(pair_bi) == 0 or len(targets) == 0:
        return True
    stage = "upsampled_ring_grad" if out_grad is not None else "upsampled_ring"
    stages[stage](
        tgt_ptr=_i64(tgt_ptr),
        pair_bi=_i64(pair_bi),
        pair_slot=_i64(pair_slot),
        targets=_f64(targets),
        leaf_lo=_f64(leaf_lo),
        leaf_h=_f64(leaf_h),
        nodes_1d=_f64(nodes_1d),
        fb_q=_f64(fb_q),
        out_pot=out_pot,
        out_grad=out_grad if out_grad is not None else _DUMMY_GRAD_OUT,
    )
    return True


def apply_exact_rows_compiled(
    tgt_ptr: np.ndarray,
    pair_bi: np.ndarray,
    leaf_h: np.ndarray,
    exact_rows: np.ndarray,
    f_arr: np.ndarray,
    out_pot: np.ndarray,
) -> bool:
    """Contract cached exact cardinal rows in OpenMP C99; returns ``False`` on
    fallback."""
    stages = _get_compiled_stages()
    if stages is None:
        return False
    if len(pair_bi) == 0 or len(out_pot) == 0:
        return True
    stages["apply_exact_rows"](
        tgt_ptr=_i64(tgt_ptr),
        pair_bi=_i64(pair_bi),
        leaf_h=_f64(leaf_h),
        exact_rows=_f64(exact_rows),
        f_arr=_f64(f_arr),
        out_pot=out_pot,
    )
    return True
