# SPDX-License-Identifier: MIT
# ruff: noqa: E501
"""Pillar 4a: 2D Stokeslet + Stresslet FMM (FMM2D stfmm2d parity)."""

from __future__ import annotations

import math
import time
from typing import Any, Literal

import numpy as np

from volumential.fmm.adaptive_native_fmm import (
    AdaptiveBackendMode,
    AdaptiveFMMTiming,
    AdaptiveTree,
    AdaptiveTreeConfig,
    KernelNormalization,
    PointsLayout,
    _normalize_points,
    _peak_rss_mb,
    _resolve_backend,
)
from volumential.fmm.classical_kernels_native.runtime import (
    _P2P_W,
    _get_classical_aot_lib,
    _get_classical_native_kernel,
    _get_stream2d_list1_plan,
    _pad_targets_w4,
)
from volumential.fmm.classical_kernels_native.scalar_fmm import AdaptiveClassicalFMM
from volumential.fmm.classical_kernels_native.types import (
    _INV_2PI,
    StokesFMMResult,
    _check_nd_consistency,
    _norm_vec_field,
)


def _direct_stokes2d_numpy(
    src: np.ndarray,
    tgt: np.ndarray,
    forces: np.ndarray | None,
    doublets: np.ndarray | None,
    normals: np.ndarray | None,
    *,
    visc: float,
    scale: float,
    pg: int,
    want_p: bool,
) -> tuple[np.ndarray, np.ndarray | None, np.ndarray | None]:
    """Vectorized pure-NumPy 2D Stokeslet + Stresslet direct summation."""
    n_tgt = int(tgt.shape[1])
    nd = int(forces.shape[0]) if forces is not None else int(doublets.shape[0])  # type: ignore[union-attr]
    vel = np.zeros((nd, 2, n_tgt), dtype=np.float64)
    pres = np.zeros((nd, n_tgt), dtype=np.float64) if want_p else None
    grad = np.zeros((nd, 2, 2, n_tgt), dtype=np.float64) if pg == 2 else None
    c_f = 0.5 * scale / visc
    c_fp = scale
    c_s = -2.0 * scale
    c_sp = 2.0 * scale * visc

    chunk = 128
    for i0 in range(0, n_tgt, chunk):
        i1 = min(n_tgt, i0 + chunk)
        rx = tgt[0, i0:i1, None] - src[0, None, :]
        ry = tgt[1, i0:i1, None] - src[1, None, :]
        r2 = rx * rx + ry * ry
        mask = r2 > 0.0
        sr2 = np.where(mask, r2, 1.0)
        logr = np.where(mask, 0.5 * np.log(sr2), 0.0)
        ir2 = np.where(mask, 1.0 / sr2, 0.0)
        ir4 = ir2 * ir2
        ir6 = ir4 * ir2
        rv = (rx, ry)

        if forces is not None:
            for d in range(nd):
                f = forces[d]
                rdots = rx * f[0, None, :] + ry * f[1, None, :]
                rdots_ir2 = rdots * ir2
                for j in range(2):
                    vel[d, j, i0:i1] += c_f * (
                        -logr @ f[j] + np.sum(rdots_ir2 * rv[j], axis=1)
                    )
                if pres is not None:
                    pres[d, i0:i1] += c_fp * np.sum(rdots_ir2, axis=1)
                if grad is not None:
                    t4 = -2.0 * rdots * ir4
                    for a in range(2):
                        for b in range(2):
                            mat = (
                                (-f[b, None, :] * rv[a] + f[a, None, :] * rv[b])
                                * ir2
                                + (rdots_ir2 if a == b else 0.0)
                                + t4 * rv[a] * rv[b]
                            )
                            grad[d, a, b, i0:i1] += c_f * np.sum(mat, axis=1)
        if doublets is not None and normals is not None:
            for d in range(nd):
                m = doublets[d]
                n = normals[d]
                a_dot = rx * m[0, None, :] + ry * m[1, None, :]
                b_dot = rx * n[0, None, :] + ry * n[1, None, :]
                ab = a_dot * b_dot
                ab_ir4 = ab * ir4
                for j in range(2):
                    vel[d, j, i0:i1] += c_s * np.sum(ab_ir4 * rv[j], axis=1)
                if pres is not None:
                    mdn = np.sum(m * n, axis=0)
                    pres[d, i0:i1] += c_sp * (
                        ir2 @ mdn - 2.0 * np.sum(ab_ir4, axis=1)
                    )
                if grad is not None:
                    t6 = -4.0 * ab * ir6
                    for a in range(2):
                        wa = m[a, None, :] * b_dot + n[a, None, :] * a_dot
                        for b in range(2):
                            mat = (
                                wa * rv[b] + (ab if a == b else 0.0)
                            ) * ir4 + t6 * rv[a] * rv[b]
                            grad[d, a, b, i0:i1] += c_s * np.sum(mat, axis=1)
    return vel, pres, grad


class AdaptiveStokes2DFMM:
    """Compiled C99+OpenMP 2D Stokes FMM (FMM2D ``stfmm2d`` parity).

    Evaluates 2D Stokeslet and Type-I Stresslet velocity, pressure, and full
    2x2 velocity gradient via the exact 3-scalar 2D Laplace harmonic
    decomposition on a shared adaptive quadtree plus fused C99+OpenMP List-1 P2P.

    Parameters
    ----------
    sources:
        Source coordinates of shape ``(2, N_s)`` or ``(N_s, 2)``.
    targets:
        Optional target coordinates of shape ``(2, N_t)`` or ``(N_t, 2)``.
    tol:
        Target relative tolerance in ``(0, 0.1]``.
    viscosity:
        Positive dynamic viscosity :math:`\\mu` (default ``1.0``).
    normalization:
        ``'green'`` (includes :math:`1/(2\\pi)` prefactor) or ``'raw'``
        (matches FMM2D ``stfmm2d`` directly without :math:`1/(2\\pi)`).
    config:
        Optional :class:`~volumential.tree.adaptive.AdaptiveTreeConfig`.
    layout:
        Coordinate layout selector.
    """

    def __init__(
        self,
        sources: Any,
        targets: Any | None = None,
        *,
        tol: float = 1.0e-6,
        viscosity: float = 1.0,
        normalization: KernelNormalization = "green",
        config: AdaptiveTreeConfig | None = None,
        layout: PointsLayout = "auto",
    ) -> None:
        if not math.isfinite(float(viscosity)) or float(viscosity) <= 0.0:
            raise ValueError(f"viscosity must be positive, got {viscosity!r}")
        self.viscosity: float = float(viscosity)
        self.normalization: KernelNormalization = normalization
        self.scale: float = _INV_2PI if normalization == "green" else 1.0
        self._lap_fmm = AdaptiveClassicalFMM(
            sources,
            targets,
            kernel="laplace",
            tol=tol,
            normalization="raw",
            config=config,
            layout=layout,
        )
        if self._lap_fmm.dim != 2:
            raise ValueError(
                f"AdaptiveStokes2DFMM requires 2D points, got dim={self._lap_fmm.dim}"
            )
        self.tree: AdaptiveTree = self._lap_fmm.tree
        self.tol: float = self._lap_fmm.tol
        self.backend: Literal["c", "numpy"] = self._lap_fmm.backend

    def evaluate(
        self,
        forces: Any | None = None,
        doublets: Any | None = None,
        normals: Any | None = None,
        *,
        pg: int = 1,
        include_pressure: bool = True,
        list3_p2p_threshold: int | None = None,
        list4_p2p_threshold: int | None = None,
    ) -> StokesFMMResult:
        """Evaluate 2D velocity, pressure, and velocity gradient."""
        if pg not in (1, 2):
            raise ValueError(f"pg must be 1 or 2, got {pg!r}")
        if (doublets is None) != (normals is None):
            raise ValueError(
                "doublets and normals must both be provided or both be None"
            )
        t0 = time.perf_counter()
        tree = self.tree
        f_in, nd_f, sq_f = _norm_vec_field(
            forces, 2, tree.n_src, is_complex=False, name="forces"
        )
        m_in, nd_m, sq_m = _norm_vec_field(
            doublets, 2, tree.n_src, is_complex=False, name="doublets"
        )
        n_in, nd_n, sq_n = _norm_vec_field(
            normals, 2, tree.n_src, is_complex=False, name="normals"
        )
        nd, squeezed = _check_nd_consistency(
            [(f_in, nd_f, sq_f), (m_in, nd_m, sq_m), (n_in, nd_n, sq_n)]
        )
        want_p = bool(include_pressure or pg == 2)

        f_soa = (
            None if f_in is None else np.ascontiguousarray(f_in[:, :, tree.src_perm])
        )
        m_soa = (
            None if m_in is None else np.ascontiguousarray(m_in[:, :, tree.src_perm])
        )
        n_soa = (
            None if n_in is None else np.ascontiguousarray(n_in[:, :, tree.src_perm])
        )

        c0 = tree.root_center
        y0 = tree.src_soa - c0[:, None]
        x0 = tree.tgt_soa - c0[:, None]

        q_lap = (
            np.zeros((nd, 3, tree.n_src), dtype=np.float64)
            if f_soa is not None
            else None
        )
        d_lap = (
            np.zeros((nd, 3, 2, tree.n_src), dtype=np.float64)
            if m_soa is not None
            else None
        )
        inv_mu = 1.0 / self.viscosity

        if f_soa is not None:
            assert q_lap is not None
            fs = (-0.5 * inv_mu) * f_soa
            q_lap[:, 0:2, :] = fs
            q_lap[:, 2, :] = np.sum(fs * y0[None, :, :], axis=1)
        if m_soa is not None and n_soa is not None:
            assert d_lap is not None
            for l_i in range(2):
                for k_i in range(2):
                    d_lap[:, l_i, k_i, :] = 0.5 * (
                        m_soa[:, l_i, :] * n_soa[:, k_i, :]
                        + n_soa[:, l_i, :] * m_soa[:, k_i, :]
                    )
            my = np.sum(m_soa * y0[None, :, :], axis=1)
            ny = np.sum(n_soa * y0[None, :, :], axis=1)
            for k_i in range(2):
                d_lap[:, 2, k_i, :] = 0.5 * (
                    m_soa[:, k_i, :] * ny + n_soa[:, k_i, :] * my
                )

        lap_res = self._lap_fmm.evaluate(
            charges=None if q_lap is None else q_lap.reshape(3 * nd, tree.n_src),
            dipoles=None if d_lap is None else d_lap.reshape(3 * nd, 2, tree.n_src),
            pg=pg + 1,
            list3_p2p_threshold=list3_p2p_threshold,
            list4_p2p_threshold=list4_p2p_threshold,
            skip_list1=True,
            _pre_permuted=True,
        )
        pot_l = lap_res.pot.reshape(nd, 3, tree.n_tgt)
        assert lap_res.grad is not None
        grad_l = lap_res.grad.reshape(nd, 3, 2, tree.n_tgt)
        sc = self.scale

        vel_soa = np.ascontiguousarray(
            sc
            * (
                pot_l[:, 0:2, :]
                - np.einsum("kn,dkin->din", x0, grad_l[:, 0:2, :, :])
                + grad_l[:, 2, :, :]
            ),
            dtype=np.float64,
        )
        pres_soa = (
            np.ascontiguousarray(
                (-2.0 * sc * self.viscosity)
                * (grad_l[:, 0, 0, :] + grad_l[:, 1, 1, :]),
                dtype=np.float64,
            )
            if want_p
            else None
        )
        grad_soa: np.ndarray | None = None
        if pg == 2:
            assert lap_res.hess is not None
            hl = lap_res.hess.reshape(nd, 3, 3, tree.n_tgt)
            h_idx = ((0, 1), (1, 2))
            g_arr = np.empty((nd, 2, 2, tree.n_tgt), dtype=np.float64)
            for i in range(2):
                for j in range(2):
                    hi = h_idx[i][j]
                    g_arr[:, i, j, :] = sc * (
                        grad_l[:, j, i, :]
                        - grad_l[:, i, j, :]
                        - (
                            x0[0][None, :] * hl[:, 0, hi, :]
                            + x0[1][None, :] * hl[:, 1, hi, :]
                        )
                        + hl[:, 2, hi, :]
                    )
            grad_soa = g_arr

        tn0 = time.perf_counter()
        if self.backend == "c":
            splan = _get_stream2d_list1_plan(tree)
            if splan.has_pairs:
                from loopty import Rows

                c_f = 0.5 * sc / self.viscosity
                c_fp = sc
                c_s = -2.0 * sc
                c_sp = 2.0 * sc * self.viscosity
                bkey = ("stream_list1_stokes2d", c_f, c_fp, c_s, c_sp)
                cached = splan.bound_cache.get(bkey)
                if cached is None:
                    n_nb = splan.n_nbr_total
                    n_ta = splan.n_tgt_active
                    fx_b = np.zeros(n_nb, dtype=np.float64)
                    fy_b = np.zeros(n_nb, dtype=np.float64)
                    mx_b = np.zeros(n_nb, dtype=np.float64)
                    my_b = np.zeros(n_nb, dtype=np.float64)
                    nx_b = np.zeros(n_nb, dtype=np.float64)
                    ny_b = np.zeros(n_nb, dtype=np.float64)
                    outs = [np.zeros(n_ta, dtype=np.float64) for _ in range(7)]
                    kern = _get_classical_native_kernel(
                        "list1_stokes2d", parallel=splan.n_chunks >= 8
                    )
                    bound = kern.bind(
                        tx=splan.tx_rows,
                        ty=splan.ty_rows,
                        sx_nbr=splan.sx_nbr_rows,
                        sy_nbr=splan.sy_nbr_rows,
                        fx_nbr=Rows(fx_b, offsets=splan.nbr_offs),
                        fy_nbr=Rows(fy_b, offsets=splan.nbr_offs),
                        mx_nbr=Rows(mx_b, offsets=splan.nbr_offs),
                        my_nbr=Rows(my_b, offsets=splan.nbr_offs),
                        nx_nbr=Rows(nx_b, offsets=splan.nbr_offs),
                        ny_nbr=Rows(ny_b, offsets=splan.nbr_offs),
                        c_f=c_f,
                        c_fp=c_fp,
                        c_s=c_s,
                        c_sp=c_sp,
                        out0=Rows(outs[0], offsets=splan.tgt_offs),
                        out1=Rows(outs[1], offsets=splan.tgt_offs),
                        out2=Rows(outs[2], offsets=splan.tgt_offs),
                        out3=Rows(outs[3], offsets=splan.tgt_offs),
                        out4=Rows(outs[4], offsets=splan.tgt_offs),
                        out5=Rows(outs[5], offsets=splan.tgt_offs),
                        out6=Rows(outs[6], offsets=splan.tgt_offs),
                    )
                    cached = (fx_b, fy_b, mx_b, my_b, nx_b, ny_b, outs, bound)
                    splan.bound_cache[bkey] = cached
                fx_b, fy_b, mx_b, my_b, nx_b, ny_b, outs, bound = cached
                n_idx = splan.nbr_src_idx
                t_idx = splan.tgt_idx
                for d in range(nd):
                    if f_soa is not None:
                        fx_b[:] = f_soa[d, 0, n_idx]
                        fy_b[:] = f_soa[d, 1, n_idx]
                    else:
                        fx_b.fill(0.0)
                        fy_b.fill(0.0)
                    if m_soa is not None and n_soa is not None:
                        mx_b[:] = m_soa[d, 0, n_idx]
                        my_b[:] = m_soa[d, 1, n_idx]
                        nx_b[:] = n_soa[d, 0, n_idx]
                        ny_b[:] = n_soa[d, 1, n_idx]
                    else:
                        mx_b.fill(0.0)
                        my_b.fill(0.0)
                        nx_b.fill(0.0)
                        ny_b.fill(0.0)
                    bound()
                    vel_soa[d, 0, t_idx] += outs[0]
                    vel_soa[d, 1, t_idx] += outs[1]
                    if pres_soa is not None:
                        pres_soa[d, t_idx] += outs[2]
                    if grad_soa is not None:
                        grad_soa[d, 0, 0, t_idx] += outs[3]
                        grad_soa[d, 0, 1, t_idx] += outs[4]
                        grad_soa[d, 1, 0, t_idx] += outs[5]
                        grad_soa[d, 1, 1, t_idx] += outs[6]
        else:
            for b in tree.leaf_boxes:
                bi = int(b)
                t0_b, t1_b = int(tree.tgt_start[bi]), int(tree.tgt_end[bi])
                if t1_b <= t0_b:
                    continue
                for ki in range(
                    int(tree.list1_offsets[bi]), int(tree.list1_offsets[bi + 1])
                ):
                    sb = int(tree.list1_boxes[ki])
                    s0, s1 = int(tree.src_start[sb]), int(tree.src_end[sb])
                    if s1 <= s0:
                        continue
                    vb, pb, gb = _direct_stokes2d_numpy(
                        tree.src_soa[:, s0:s1],
                        tree.tgt_soa[:, t0_b:t1_b],
                        None if f_soa is None else f_soa[:, :, s0:s1],
                        None if m_soa is None else m_soa[:, :, s0:s1],
                        None if n_soa is None else n_soa[:, :, s0:s1],
                        visc=self.viscosity,
                        scale=sc,
                        pg=pg,
                        want_p=want_p,
                    )
                    vel_soa[:, :, t0_b:t1_b] += vb
                    if pres_soa is not None and pb is not None:
                        pres_soa[:, t0_b:t1_b] += pb
                    if grad_soa is not None and gb is not None:
                        grad_soa[:, :, :, t0_b:t1_b] += gb
        near_s = time.perf_counter() - tn0

        vel_out = np.ascontiguousarray(vel_soa[:, :, tree.tgt_inv_perm])
        pres_out = (
            None
            if pres_soa is None
            else np.ascontiguousarray(pres_soa[:, tree.tgt_inv_perm])
        )
        grad_out = (
            None
            if grad_soa is None
            else np.ascontiguousarray(grad_soa[:, :, :, tree.tgt_inv_perm])
        )
        if squeezed:
            vel_out = vel_out[0]
            if pres_out is not None:
                pres_out = pres_out[0]
            if grad_out is not None:
                grad_out = grad_out[0]

        lt = lap_res.timing
        timing = AdaptiveFMMTiming(
            tree_build_s=tree.tree_build_s,
            list_build_s=tree.list_build_s,
            p2m_s=lt.p2m_s,
            m2m_s=lt.m2m_s,
            m2l_s=lt.m2l_s,
            list3_s=lt.list3_s,
            list4_s=lt.list4_s,
            l2l_s=lt.l2l_s,
            l2p_s=lt.l2p_s,
            near_list1_s=near_s,
            far_list234_s=lt.far_list234_s,
            total_s=time.perf_counter() - t0,
            peak_rss_mb=_peak_rss_mb(),
            n_boxes=tree.n_boxes,
            n_leaves=tree.n_leaves,
            max_depth=tree.max_depth,
            order=lt.order,
            backend=self.backend,
        )
        return StokesFMMResult(
            vel=vel_out, pressure=pres_out, grad=grad_out, timing=timing
        )


def stokes2d_direct_eval(
    sources: Any,
    *,
    targets: Any | None = None,
    forces: Any | None = None,
    doublets: Any | None = None,
    normals: Any | None = None,
    pg: int = 1,
    include_pressure: bool = True,
    viscosity: float = 1.0,
    normalization: KernelNormalization = "green",
    backend: AdaptiveBackendMode = "auto",
    layout: PointsLayout = "auto",
) -> tuple[np.ndarray, np.ndarray | None, np.ndarray | None]:
    """Direct pairwise 2D Stokeslet + Stresslet evaluation."""
    if pg not in (1, 2):
        raise ValueError(f"pg must be 1 or 2, got {pg!r}")
    if (doublets is None) != (normals is None):
        raise ValueError(
            "doublets and normals must both be provided or both be None"
        )
    src_arr, _ = _normalize_points(sources, dim=2, layout=layout, name="sources")
    tgt_arr = (
        src_arr
        if targets is None
        else _normalize_points(targets, dim=2, layout=layout, name="targets")[0]
    )
    n_src, n_tgt = int(src_arr.shape[1]), int(tgt_arr.shape[1])
    f_in, nd_f, sq_f = _norm_vec_field(
        forces, 2, n_src, is_complex=False, name="forces"
    )
    m_in, nd_m, sq_m = _norm_vec_field(
        doublets, 2, n_src, is_complex=False, name="doublets"
    )
    n_in, nd_n, sq_n = _norm_vec_field(
        normals, 2, n_src, is_complex=False, name="normals"
    )
    nd, squeezed = _check_nd_consistency(
        [(f_in, nd_f, sq_f), (m_in, nd_m, sq_m), (n_in, nd_n, sq_n)]
    )
    want_p = bool(include_pressure or pg == 2)
    sc = _INV_2PI if normalization == "green" else 1.0
    resolved = _resolve_backend(backend)
    if resolved == "numpy":
        vel, pres, grad = _direct_stokes2d_numpy(
            src_arr,
            tgt_arr,
            f_in,
            m_in,
            n_in,
            visc=float(viscosity),
            scale=sc,
            pg=pg,
            want_p=want_p,
        )
    else:
        aot_lib = _get_classical_aot_lib()
        vel = np.zeros((nd, 2, n_tgt), dtype=np.float64)
        pres = np.zeros((nd, n_tgt), dtype=np.float64) if want_p else None
        grad = np.zeros((nd, 2, 2, n_tgt), dtype=np.float64) if pg == 2 else None
        if n_src > 0 and n_tgt > 0:
            (tx_t, ty_t), n_tt = _pad_targets_w4(tgt_arr, 2)
            src_den = np.zeros((nd, 6, n_src), dtype=np.float64)
            if f_in is not None:
                src_den[:, 0:2, :] = f_in
            if m_in is not None and n_in is not None:
                src_den[:, 2:4, :] = m_in
                src_den[:, 4:6, :] = n_in
            out_t = np.zeros((nd, 7, n_tt, _P2P_W), dtype=np.float64)
            visc_f = float(viscosity)
            aot_lib.classical_direct_stokes2d_f64(
                tx_t, ty_t,
                np.ascontiguousarray(src_arr[0], dtype=np.float64),
                np.ascontiguousarray(src_arr[1], dtype=np.float64),
                src_den,
                0.5 * sc / visc_f, sc, -2.0 * sc, 2.0 * sc * visc_f, out_t,
            )
            flat = out_t.reshape(nd, 7, n_tt * _P2P_W)[:, :, :n_tgt]
            vel[:] = flat[:, 0:2, :]
            if pres is not None:
                pres[:] = flat[:, 2, :]
            if grad is not None:
                grad[:] = flat[:, 3:7, :].reshape(nd, 2, 2, n_tgt)
    if squeezed:
        vel = vel[0]
        if pres is not None:
            pres = pres[0]
        if grad is not None:
            grad = grad[0]
    return vel, pres, grad
