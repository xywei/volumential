# SPDX-License-Identifier: MIT
"""3D Helmholtz direct and adaptive FMM dispatch helpers."""

from __future__ import annotations

import time
from typing import Any

import numpy as np

from volumential.fmm.adaptive_native_fmm._numpy_eval import _direct_eval_numpy
from volumential.fmm.adaptive_native_fmm.types import _required_order_unclamped


#: Max level-2 box wavenumber handled by the low/mid-frequency Sommerfeld engine.
_HELM3D_CLASSICAL_MAX_KH: float = 6.0

#: Max spherical-harmonic order supported by the low/mid-frequency 3D engine.
_HELM3D_CLASSICAL_MAX_ORDER: int = 37


def _should_use_wideband_helm3d(
    kh_lv2: float, tol: float, *, has_dipoles: bool, pg: int
) -> bool:
    """Return ``True`` when 3D Helmholtz requires the wideband Rokhlin route."""
    if kh_lv2 > _HELM3D_CLASSICAL_MAX_KH:
        return True
    p_req = _required_order_unclamped(
        3, "helmholtz", tol, kh_max=kh_lv2, has_dipoles=has_dipoles, pg=pg
    )
    return p_req > _HELM3D_CLASSICAL_MAX_ORDER


def _eval_helmholtz_3d_direct_c(
    src: np.ndarray,
    tgt: np.ndarray,
    q_in: np.ndarray | None,
    d_in: np.ndarray | None,
    *,
    helmholtz_k: complex,
    scale: complex,
    pg: int,
) -> tuple[np.ndarray, np.ndarray | None]:
    """Evaluate 3D Helmholtz direct summation via Loopty AOT (NumPy fallback)."""
    n_src, n_tgt = int(src.shape[1]), int(tgt.shape[1])
    nd = int(q_in.shape[0]) if q_in is not None else int(d_in.shape[0])  # type: ignore[union-attr]
    if n_src == 0 or n_tgt == 0:
        pot0 = np.zeros((nd, n_tgt), dtype=np.complex128)
        grad0 = np.zeros((nd, 3, n_tgt), dtype=np.complex128) if pg == 2 else None
        return pot0, grad0

    from volumential.fmm.classical_kernels_native.runtime import (
        _P2P_W,
        _get_classical_aot_lib,
        _pad_targets_w4,
        classical_kernels_c_available,
    )

    if not classical_kernels_c_available():
        return _direct_eval_numpy(
            3, src, tgt, q_in, d_in, "helmholtz", 0.0, helmholtz_k, scale, pg
        )

    aot_lib = _get_classical_aot_lib()
    sx, sy, sz = (np.ascontiguousarray(src[i], dtype=np.float64) for i in range(3))
    (tx_t, ty_t, tz_t), n_tt = _pad_targets_w4(tgt, 3)
    den_r = np.zeros((nd, 4, n_src), dtype=np.float64)
    den_i = np.zeros((nd, 4, n_src), dtype=np.float64)
    if q_in is not None:
        den_r[:, 0, :], den_i[:, 0, :] = np.real(q_in), np.imag(q_in)
    if d_in is not None:
        den_r[:, 1:4, :], den_i[:, 1:4, :] = np.real(d_in), np.imag(d_in)
    out_r = np.zeros((nd, 10, n_tt, _P2P_W), dtype=np.float64)
    out_i = np.zeros((nd, 10, n_tt, _P2P_W), dtype=np.float64)
    aot_lib.classical_direct_3d_helm_all_pg3_f64(
        tx_t, ty_t, tz_t, sx, sy, sz, den_r, den_i, float(helmholtz_k.real),
        float(helmholtz_k.imag), float(scale.real), out_r, out_i,
    )
    fr = out_r.reshape(nd, 10, n_tt * _P2P_W)[:, :, :n_tgt]
    fi = out_i.reshape(nd, 10, n_tt * _P2P_W)[:, :, :n_tgt]
    pot = np.ascontiguousarray(fr[:, 0, :] + 1j * fi[:, 0, :], dtype=np.complex128)
    grad = (
        np.ascontiguousarray(fr[:, 1:4, :] + 1j * fi[:, 1:4, :], dtype=np.complex128)
        if pg == 2
        else None
    )
    return pot, grad


def _eval_helmholtz_3d_fmm(
    fmm_obj: Any,
    q_in: np.ndarray | None,
    d_in: np.ndarray | None,
    *,
    nd: int,
    eval_tol: float,
    pg: int,
    list3_p2p_threshold: int | None,
    list4_p2p_threshold: int | None,
) -> tuple[np.ndarray, np.ndarray | None, tuple[float, ...], int]:
    """Evaluate 3D Helmholtz adaptive FMM in original (unpermuted) order."""
    tree = fmm_obj.tree
    has_far = (
        tree.list2_boxes.size > 0
        or tree.list3_boxes.size > 0
        or tree.list4_boxes.size > 0
    )
    if not has_far:
        t0 = time.perf_counter()
        src_o = np.ascontiguousarray(
            tree.src_soa[:, tree.src_inv_perm], dtype=np.float64
        )
        tgt_o = (
            src_o
            if tree.same_src_tgt
            else np.ascontiguousarray(
                tree.tgt_soa[:, tree.tgt_inv_perm], dtype=np.float64
            )
        )
        if fmm_obj.backend == "c":
            pot, grad = _eval_helmholtz_3d_direct_c(
                src_o, tgt_o, q_in, d_in, helmholtz_k=fmm_obj.helmholtz_k,
                scale=fmm_obj.scale, pg=pg,
            )
        else:
            pot, grad = _direct_eval_numpy(
                3,
                src_o,
                tgt_o,
                q_in,
                d_in,
                "helmholtz",
                0.0,
                fmm_obj.helmholtz_k,
                fmm_obj.scale,
                pg,
            )
        return (
            pot, grad, (0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, time.perf_counter() - t0),
            0,
        )

    kh_lv2 = abs(fmm_obj.helmholtz_k) * (tree.root_extent / 4.0)
    if not _should_use_wideband_helm3d(
        kh_lv2, eval_tol, has_dipoles=d_in is not None, pg=pg
    ):
        from volumential.fmm.classical_kernels_native import AdaptiveClassicalFMM

        tol_key = float(eval_tol)
        classical = fmm_obj._helm3d_classical_cache.get(tol_key)
        if classical is None:
            classical = AdaptiveClassicalFMM(
                None, None, kernel="helmholtz", tol=tol_key,
                helmholtz_k=fmm_obj.helmholtz_k, normalization=fmm_obj.normalization,
                config=fmm_obj.config, tree=tree,
                cone_plans_3d=fmm_obj._cone_plans_3d,
            )
            fmm_obj._helm3d_classical_cache[tol_key] = classical

        res = classical.evaluate(
            charges=q_in, dipoles=d_in, pg=pg,
            list3_p2p_threshold=list3_p2p_threshold,
            list4_p2p_threshold=list4_p2p_threshold,
        )
        tm = res.timing
        st = (
            tm.p2m_s, tm.m2m_s, tm.m2l_s, tm.list3_s, tm.list4_s, tm.l2l_s, tm.l2p_s,
            tm.near_list1_s,
        )
        return res.pot, res.grad, st, tm.order

    from volumential.fmm.wideband_helmholtz_3d import (
        WidebandHelmholtz3DConfig,
        WidebandHelmholtz3DFMM,
    )

    wb_tol = max(float(eval_tol), 1.0e-12)
    wb = fmm_obj._helm3d_wideband_cache.get(wb_tol)
    if wb is None:
        src_o = np.ascontiguousarray(
            tree.src_soa[:, tree.src_inv_perm], dtype=np.float64
        )
        tgt_o = (
            None
            if tree.same_src_tgt
            else np.ascontiguousarray(
                tree.tgt_soa[:, tree.tgt_inv_perm], dtype=np.float64
            )
        )
        wb_cfg = WidebandHelmholtz3DConfig(
            k=fmm_obj.helmholtz_k, tol=wb_tol, ncrit=fmm_obj.config.max_leaf_size,
            max_level=min(int(fmm_obj.config.max_level), 20),
            normalization=fmm_obj.normalization,
            use_native_c=(fmm_obj.backend == "c"), points_layout="3xN",
        )
        wb = WidebandHelmholtz3DFMM(src_o, targets=tgt_o, config=wb_cfg)
        fmm_obj._helm3d_wideband_cache[wb_tol] = wb

    pot_out = np.zeros((nd, tree.n_tgt), dtype=np.complex128)
    grad_out = (
        np.zeros((nd, 3, tree.n_tgt), dtype=np.complex128) if pg == 2 else None
    )
    keys = (
        "p2m_s",
        "upward_s",
        "m2l_s",
        "list3_s",
        "list4_s",
        "downward_s",
        "l2p_s",
        "near_s",
    )
    st_acc = [0.0] * 8
    max_ord = 0
    for d in range(nd):
        wb_res = wb.evaluate(
            charges=None if q_in is None else q_in[d],
            dipoles=None if d_in is None else d_in[d], pg=pg,
        )
        pot_out[d] = wb_res.potential
        if grad_out is not None and wb_res.grad is not None:
            grad_out[d] = wb_res.grad
        for i, k in enumerate(keys):
            st_acc[i] += float(wb_res.timings.get(k, 0.0))
        lvl_orders = wb_res.stats.get("level_orders", {})
        if lvl_orders:
            max_ord = max(max_ord, *(int(v) for v in lvl_orders.values()))
    return pot_out, grad_out, tuple(st_acc), max_ord
