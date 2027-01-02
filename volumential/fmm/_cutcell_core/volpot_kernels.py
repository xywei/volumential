# SPDX-License-Identifier: MIT
# pyright: reportInvalidTypeForm=false, reportInvalidTypeArguments=false
# pyright: reportArgumentType=false, reportReturnType=false
# pyright: reportGeneralTypeIssues=false
"""Compiled OpenMP Loopty kernels for cut-cell volume-potential near-field."""

from __future__ import annotations

import math
import threading
from typing import Any

import loopty
import numpy as np
from loopty import Arr, Const, DType, Fin, Schedule, dims, kernel

from volumential._runtime.native_c_backend import native_c_available
from volumential.fmm._cutcell_core.basis import _compile_stage_bundle, _f64, _i64


local_scratch: Any = getattr(loopty, "local_scratch", None)
_INV_4PI: float = 1.0 / (4.0 * math.pi)
_T_row = DType("T_row", kind="floating")
_n_ptr, _n_pairs, _n_tgt, _n_box, _n_grad_tgt, _n_slot, _n_q1 = dims(
    "n_ptr n_pairs n_tgt n_box n_grad_tgt n_slot n_q1"
)
_DUMMY_GRAD_OUT = np.zeros((1, 3), dtype=np.float64)


@kernel(non_polyhedral=True)
def naive_sub_8pt_kernel(
    tgt_ptr: Arr[Fin[_n_ptr], np.int64], pair_bi: Arr[Fin[_n_pairs], np.int64],
    targets: Arr[Fin[_n_tgt], Fin[3], np.float64],
    box_nodes_1d: Arr[Fin[_n_box], Fin[3], Fin[8], np.float64],
    charge_8: Arr[Fin[_n_box], Fin[512], np.float64],
    out_pot: Arr[Fin[_n_tgt], np.float64],
    out_grad: Arr[Fin[_n_grad_tgt], Fin[3], np.float64],
    compute_grad: Const[bool],
):
    """Subtract naive ``8^3`` near-box sums using precomputed node coordinates."""
    for t in Fin[_n_tgt]:
        tx, ty, tz = targets[t, 0], targets[t, 1], targets[t, 2]
        pot_acc, gx_acc, gy_acc, gz_acc = 0.0, 0.0, 0.0, 0.0
        p, p1 = tgt_ptr[t], tgt_ptr[t + 1]
        while p < p1:
            b = pair_bi[p]
            for i in range(8):
                dx = tx - box_nodes_1d[b, 0, i]
                dx2, i_off = dx * dx, i * 64
                for j in range(8):
                    dy = ty - box_nodes_1d[b, 1, j]
                    dxy2, ij_off = dx2 + dy * dy, i_off + j * 8
                    for k in range(8):
                        dz = tz - box_nodes_1d[b, 2, k]
                        r2 = dxy2 + dz * dz
                        if r2 > 0.0:
                            inv_r = 1.0 / math.sqrt(r2)
                            qv = charge_8[b, ij_off + k]
                            pot_acc += qv * inv_r
                            if compute_grad:
                                fac = qv * (inv_r * inv_r * inv_r)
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
    tgt_ptr: Arr[Fin[_n_ptr], np.int64], pair_bi: Arr[Fin[_n_pairs], np.int64],
    pair_slot: Arr[Fin[_n_pairs], np.int64],
    targets: Arr[Fin[_n_tgt], Fin[3], np.float64],
    leaf_lo: Arr[Fin[_n_box], Fin[3], np.float64],
    leaf_h: Arr[Fin[_n_box], np.float64],
    nodes_1d: Arr[Fin[_n_q1], np.float64],
    fb_q: Arr[Fin[_n_slot], Fin[_n_q1], Fin[_n_q1], Fin[_n_q1], np.float64],
    out_pot: Arr[Fin[_n_tgt], np.float64],
    out_grad: Arr[Fin[_n_grad_tgt], Fin[3], np.float64],
    compute_grad: Const[bool],
):
    """Accumulate tensor-product ``q^3`` upsampled Gauss near-ring sums."""
    for t in Fin[_n_tgt]:
        tx, ty, tz = targets[t, 0], targets[t, 1], targets[t, 2]
        acc, gx_acc, gy_acc, gz_acc = 0.0, 0.0, 0.0, 0.0
        p, p1 = tgt_ptr[t], tgt_ptr[t + 1]
        while p < p1:
            b, slot = pair_bi[p], pair_slot[p]
            hb = leaf_h[b]
            inv_h = 1.0 / hb
            ux = (tx - leaf_lo[b, 0]) * inv_h
            uy = (ty - leaf_lo[b, 1]) * inv_h
            uz = (tz - leaf_lo[b, 2]) * inv_h
            box_acc, bgx, bgy, bgz = 0.0, 0.0, 0.0, 0.0
            for i in Fin[_n_q1]:
                dx = ux - nodes_1d[i]
                dx2 = dx * dx
                for j in Fin[_n_q1]:
                    dy = uy - nodes_1d[j]
                    dxy2 = dx2 + dy * dy
                    for k in Fin[_n_q1]:
                        dz = uz - nodes_1d[k]
                        inv_r = 1.0 / math.sqrt(dxy2 + dz * dz)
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
    tgt_ptr: Arr[Fin[_n_ptr], np.int64], pair_bi: Arr[Fin[_n_pairs], np.int64],
    leaf_h: Arr[Fin[_n_box], np.float64],
    exact_rows: Arr[Fin[_n_pairs], Fin[512], _T_row],
    f_arr: Arr[Fin[_n_box], Fin[512], np.float64],
    out_pot: Arr[Fin[_n_tgt], np.float64],
):
    """Contract cached 512-entry exact or ring-delta rows against leaf densities."""
    for t in Fin[_n_tgt]:
        acc, p, p1 = 0.0, tgt_ptr[t], tgt_ptr[t + 1]
        while p < p1:
            b = pair_bi[p]
            hb, dot = leaf_h[b], 0.0
            for j in range(512):
                dot += exact_rows[p, j] * f_arr[b, j]
            acc += (hb * hb) * dot
            p += 1
        out_pot[t] = out_pot[t] + acc


@kernel(non_polyhedral=True)
def ring_delta_rows_512_kernel(
    pair_ti: Arr[Fin[_n_pairs], np.int64], pair_bi: Arr[Fin[_n_pairs], np.int64],
    targets: Arr[Fin[_n_tgt], Fin[3], np.float64],
    leaf_lo: Arr[Fin[_n_box], Fin[3], np.float64],
    leaf_h: Arr[Fin[_n_box], np.float64],
    box_nodes_1d: Arr[Fin[_n_box], Fin[3], Fin[8], np.float64],
    nodes_1d: Arr[Fin[_n_q1], np.float64],
    wlag_q8: Arr[Fin[_n_q1], Fin[8], np.float64],
    w8_scaled: Arr[Fin[512], np.float64],
    rows_out: Arr[Fin[_n_pairs], Fin[512], _T_row],
):
    """Compute fused ``ring_q - naive_8pt`` 512-node delta rows in OpenMP."""
    for p in Fin[_n_pairs]:
        ti, b = pair_ti[p], pair_bi[p]
        tx, ty, tz, hb = targets[ti, 0], targets[ti, 1], targets[ti, 2], leaf_h[b]
        inv_h = 1.0 / hb
        ux = (tx - leaf_lo[b, 0]) * inv_h
        uy = (ty - leaf_lo[b, 1]) * inv_h
        uz = (tz - leaf_lo[b, 2]) * inv_h
        tmp_c = local_scratch((8,), np.float64, init=None)
        tmp_bc = local_scratch((8, 8), np.float64, init=None)
        out_abc = local_scratch((8, 8, 8), np.float64, init=None)
        for a_i in range(8):
            for b_i in range(8):
                for c_i in range(8):
                    out_abc[a_i, b_i, c_i] = 0.0
        for i in Fin[_n_q1]:
            dx = ux - nodes_1d[i]
            dx2 = dx * dx
            for b_i in range(8):
                for c_i in range(8):
                    tmp_bc[b_i, c_i] = 0.0
            for j in Fin[_n_q1]:
                dy = uy - nodes_1d[j]
                dxy2 = dx2 + dy * dy
                for c_i in range(8):
                    tmp_c[c_i] = 0.0
                for k in Fin[_n_q1]:
                    dz = uz - nodes_1d[k]
                    inv_r = 1.0 / math.sqrt(dxy2 + dz * dz)
                    for c_i in range(8):
                        tmp_c[c_i] += inv_r * wlag_q8[k, c_i]
                for b_i in range(8):
                    m_jb = wlag_q8[j, b_i]
                    for c_i in range(8):
                        tmp_bc[b_i, c_i] += m_jb * tmp_c[c_i]
            for a_i in range(8):
                m_ia = _INV_4PI * wlag_q8[i, a_i]
                for b_i in range(8):
                    for c_i in range(8):
                        out_abc[a_i, b_i, c_i] += m_ia * tmp_bc[b_i, c_i]
        for a_i in range(8):
            dx8 = tx - box_nodes_1d[b, 0, a_i]
            dx8_2, a_off = dx8 * dx8, a_i * 64
            for b_i in range(8):
                dy8 = ty - box_nodes_1d[b, 1, b_i]
                dxy8_2, ab_off = dx8_2 + dy8 * dy8, a_off + b_i * 8
                for c_i in range(8):
                    dz8 = tz - box_nodes_1d[b, 2, c_i]
                    r2 = dxy8_2 + dz8 * dz8
                    idx = ab_off + c_i
                    val = out_abc[a_i, b_i, c_i]
                    if r2 > 0.0:
                        val = val - (hb * w8_scaled[idx]) / math.sqrt(r2)
                    rows_out[p, idx] = val


_VOLPOT_STAGES: dict[str, tuple[Any, dict[str, Any], str, int]] = {
    "naive_sub_8pt_pot": (naive_sub_8pt_kernel, {"compute_grad": False}, "t", 32),
    "naive_sub_8pt_grad": (naive_sub_8pt_kernel, {"compute_grad": True}, "t", 16),
    "upsampled_ring": (upsampled_ring_kernel, {"compute_grad": False}, "t", 16),
    "upsampled_ring_grad": (upsampled_ring_kernel, {"compute_grad": True}, "t", 16),
    "apply_exact_rows": (apply_exact_rows_kernel, {"T_row": np.float64}, "t", 32),
    "apply_exact_rows_f32": (
        apply_exact_rows_kernel, {"T_row": np.float32}, "t", 32
    ),
    "ring_delta_rows_f64": (
        ring_delta_rows_512_kernel, {"T_row": np.float64}, "p", 32
    ),
    "ring_delta_rows_f32": (
        ring_delta_rows_512_kernel, {"T_row": np.float32}, "p", 32
    ),
}
_VOLPOT_LOCK = threading.Lock()
_BUNDLE_STATE: dict[str, Any] = {"attempted": False, "stages": None}


def cutcell_volpot_schedule(stage_name: str) -> Schedule:
    """Return the checked CPU OpenMP :class:`loopty.Schedule` for *stage_name*."""
    kern, const_kw, loop_name, dyn = _VOLPOT_STAGES[stage_name]
    spec = kern.specialize(**const_kw) if const_kw else kern
    return (
        Schedule(spec, target="c")
        .parallelize_disjoint(loop_name)
        .schedule_dynamic(loop_name, chunk=dyn)
    )


def _get_volpot_stages() -> dict[str, Any] | None:
    return _compile_stage_bundle(
        _BUNDLE_STATE, _VOLPOT_LOCK, loopty, native_c_available(),
        lambda: {n: cutcell_volpot_schedule(n) for n in _VOLPOT_STAGES},
        "volumential_cutcell_volpot_v5", require_scratch=True,
    )


_get_compiled_stages = _get_volpot_stages


def subtract_naive_8pt_compiled(
    tgt_ptr: np.ndarray, pair_bi: np.ndarray, targets: np.ndarray,
    box_nodes_1d: np.ndarray, charge_8: np.ndarray, out_pot: np.ndarray,
    out_grad: np.ndarray | None = None,
) -> bool:
    """Subtract naive ``8^3`` near-box sums in OpenMP; ``False`` on fallback."""
    if (stages := _get_volpot_stages()) is None:
        return False
    if len(pair_bi) and len(targets):
        st = "naive_sub_8pt_grad" if out_grad is not None else "naive_sub_8pt_pot"
        stages[st](
            tgt_ptr=_i64(tgt_ptr), pair_bi=_i64(pair_bi), targets=_f64(targets),
            box_nodes_1d=_f64(box_nodes_1d), charge_8=_f64(charge_8),
            out_pot=out_pot,
            out_grad=out_grad if out_grad is not None else _DUMMY_GRAD_OUT,
        )
    return True


def eval_upsampled_ring_compiled(
    tgt_ptr: np.ndarray, pair_bi: np.ndarray, pair_slot: np.ndarray,
    targets: np.ndarray, leaf_lo: np.ndarray, leaf_h: np.ndarray,
    nodes_1d: np.ndarray, fb_q: np.ndarray, out_pot: np.ndarray,
    out_grad: np.ndarray | None = None,
) -> bool:
    """Accumulate one upsampled ``q^3`` ring in OpenMP; ``False`` on fallback."""
    if (stages := _get_volpot_stages()) is None:
        return False
    if len(pair_bi) and len(targets):
        st = "upsampled_ring_grad" if out_grad is not None else "upsampled_ring"
        stages[st](
            tgt_ptr=_i64(tgt_ptr), pair_bi=_i64(pair_bi), pair_slot=_i64(pair_slot),
            targets=_f64(targets), leaf_lo=_f64(leaf_lo), leaf_h=_f64(leaf_h),
            nodes_1d=_f64(nodes_1d), fb_q=_f64(fb_q), out_pot=out_pot,
            out_grad=out_grad if out_grad is not None else _DUMMY_GRAD_OUT,
        )
    return True


def apply_exact_rows_compiled(
    tgt_ptr: np.ndarray, pair_bi: np.ndarray, leaf_h: np.ndarray,
    exact_rows: np.ndarray, f_arr: np.ndarray, out_pot: np.ndarray,
) -> bool:
    """Contract cached 512-entry f64/f32 rows in OpenMP; ``False`` on fallback."""
    if (stages := _get_volpot_stages()) is None:
        return False
    if len(pair_bi) and len(out_pot):
        is_f32 = exact_rows.dtype == np.float32
        rows = np.ascontiguousarray(exact_rows, np.float32 if is_f32 else np.float64)
        stages["apply_exact_rows_f32" if is_f32 else "apply_exact_rows"](
            tgt_ptr=_i64(tgt_ptr), pair_bi=_i64(pair_bi), leaf_h=_f64(leaf_h),
            exact_rows=rows, f_arr=_f64(f_arr), out_pot=out_pot,
        )
    return True


def build_ring_delta_rows_512_compiled(
    pair_ti: np.ndarray, pair_bi: np.ndarray, targets: np.ndarray,
    leaf_lo: np.ndarray, leaf_h: np.ndarray, box_nodes_1d: np.ndarray,
    nodes_1d: np.ndarray, wlag_q8: np.ndarray, w8_scaled: np.ndarray,
    rows_out: np.ndarray,
) -> bool:
    """Compute fused ``ring_q - naive_8pt`` 512-node delta rows in OpenMP."""
    if (stages := _get_volpot_stages()) is None:
        return False
    if len(pair_bi) and len(targets):
        st = (
            "ring_delta_rows_f32"
            if rows_out.dtype == np.float32 else "ring_delta_rows_f64"
        )
        stages[st](
            pair_ti=_i64(pair_ti), pair_bi=_i64(pair_bi), targets=_f64(targets),
            leaf_lo=_f64(leaf_lo), leaf_h=_f64(leaf_h),
            box_nodes_1d=_f64(box_nodes_1d), nodes_1d=_f64(nodes_1d),
            wlag_q8=_f64(wlag_q8), w8_scaled=_f64(w8_scaled), rows_out=rows_out,
        )
    return True
