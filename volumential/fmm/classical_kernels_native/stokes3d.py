# SPDX-License-Identifier: MIT
# ruff: noqa: E501
"""Pillar 2: 3D Stokeslet + Stresslet FMM (FMM3D stfmm3d parity)."""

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
    PointsLayout,
    _normalize_points,
    _peak_rss_mb,
    _resolve_backend,
)
from volumential.fmm.classical_kernels_native.runtime import (
    _P2P_W,
    _get_classical_aot_lib,
    _get_classical_native_kernel,
    _get_list1_tile_plan,
    _pack_src_tiles_into,
    _pad_targets_w4,
)
from volumential.fmm.classical_kernels_native.scalar_fmm import AdaptiveClassicalFMM
from volumential.fmm.classical_kernels_native.types import (
    _INV_2PI,
    _INV_4PI,
    StokesFMMResult,
    _check_nd_consistency,
    _norm_vec_field,
)


def _direct_stokes3d_numpy(
    src: np.ndarray,
    tgt: np.ndarray,
    forces: np.ndarray | None,
    doublets: np.ndarray | None,
    normals: np.ndarray | None,
    *,
    visc: float,
    pg: int,
    want_p: bool,
) -> tuple[np.ndarray, np.ndarray | None, np.ndarray | None]:
    """Vectorized pure-NumPy 3D Stokeslet + Stresslet direct summation."""
    n_tgt = int(tgt.shape[1])
    nd = int(forces.shape[0]) if forces is not None else int(doublets.shape[0])  # type: ignore[union-attr]
    vel = np.zeros((nd, 3, n_tgt), dtype=np.float64)
    pres = np.zeros((nd, n_tgt), dtype=np.float64) if want_p else None
    grad = np.zeros((nd, 3, 3, n_tgt), dtype=np.float64) if pg == 2 else None
    c_f = 1.0 / (8.0 * math.pi * visc)
    c_fp = _INV_4PI
    c_s = 3.0 * _INV_4PI
    c_sp = visc * _INV_2PI

    chunk = 128
    for i0 in range(0, n_tgt, chunk):
        i1 = min(n_tgt, i0 + chunk)
        rx = tgt[0, i0:i1, None] - src[0, None, :]
        ry = tgt[1, i0:i1, None] - src[1, None, :]
        rz = tgt[2, i0:i1, None] - src[2, None, :]
        r2 = rx * rx + ry * ry + rz * rz
        mask = r2 > 0.0
        sr2 = np.where(mask, r2, 1.0)
        ir = np.where(mask, 1.0 / np.sqrt(sr2), 0.0)
        ir2 = ir * ir
        ir3 = ir2 * ir
        ir5 = ir3 * ir2
        ir7 = ir5 * ir2
        rv = (rx, ry, rz)

        if forces is not None:
            for d in range(nd):
                f = forces[d]
                rdots = rx * f[0, None, :] + ry * f[1, None, :] + rz * f[2, None, :]
                rdots_ir3 = rdots * ir3
                for j in range(3):
                    vel[d, j, i0:i1] += c_f * (
                        ir @ f[j] + np.sum(rdots_ir3 * rv[j], axis=1)
                    )
                if pres is not None:
                    pres[d, i0:i1] += c_fp * np.sum(rdots_ir3, axis=1)
                if grad is not None:
                    t5 = -3.0 * rdots * ir5
                    for a in range(3):
                        for b in range(3):
                            mat = (
                                (-f[b, None, :] * rv[a] + f[a, None, :] * rv[b])
                                * ir3
                                + (rdots_ir3 if a == b else 0.0)
                                + t5 * rv[a] * rv[b]
                            )
                            grad[d, a, b, i0:i1] += c_f * np.sum(mat, axis=1)
        if doublets is not None and normals is not None:
            for d in range(nd):
                m = doublets[d]
                n = normals[d]
                a_dot = rx * m[0, None, :] + ry * m[1, None, :] + rz * m[2, None, :]
                b_dot = rx * n[0, None, :] + ry * n[1, None, :] + rz * n[2, None, :]
                ab = a_dot * b_dot
                ab_ir5 = ab * ir5
                for j in range(3):
                    vel[d, j, i0:i1] += c_s * np.sum(ab_ir5 * rv[j], axis=1)
                if pres is not None:
                    mdn = np.sum(m * n, axis=0)
                    pres[d, i0:i1] += c_sp * (
                        -ir3 @ mdn + 3.0 * np.sum(ab_ir5, axis=1)
                    )
                if grad is not None:
                    t7 = -5.0 * ab * ir7
                    for a in range(3):
                        wa = m[a, None, :] * b_dot + n[a, None, :] * a_dot
                        for b in range(3):
                            mat = (
                                wa * rv[b] + (ab if a == b else 0.0)
                            ) * ir5 + t7 * rv[a] * rv[b]
                            grad[d, a, b, i0:i1] += c_s * np.sum(mat, axis=1)
    return vel, pres, grad


class AdaptiveStokes3DFMM:
    """Compiled C99+OpenMP 3D Stokes FMM (FMM3D ``stfmm3d`` parity).

    Evaluates 3D Stokeslet and Type-I Stresslet potentials, pressures, and
    velocity gradients using the exact 4-scalar 3D Laplace harmonic
    decomposition on a single shared adaptive octree plus fused C99+OpenMP
    List-1 near-field P2P.

    Parameters
    ----------
    sources:
        Source coordinates of shape ``(3, N_s)`` or ``(N_s, 3)``.
    targets:
        Optional target coordinates of shape ``(3, N_t)`` or ``(N_t, 3)``.
    tol:
        Target relative tolerance in ``(0, 0.1]``.
    viscosity:
        Positive dynamic viscosity :math:`\\mu` (default ``1.0``, matching
        FMM3D ``stfmm3d``).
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
        config: AdaptiveTreeConfig | None = None,
        layout: PointsLayout = "auto",
    ) -> None:
        if not math.isfinite(float(viscosity)) or float(viscosity) <= 0.0:
            raise ValueError(f"viscosity must be positive, got {viscosity!r}")
        self.viscosity: float = float(viscosity)
        self._lap_fmm = AdaptiveClassicalFMM(
            sources,
            targets,
            kernel="laplace",
            tol=tol,
            normalization="green",
            config=config,
            layout=layout,
        )
        if self._lap_fmm.dim != 3:
            raise ValueError(
                f"AdaptiveStokes3DFMM requires 3D points, got dim={self._lap_fmm.dim}"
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
        """Evaluate velocity, optional pressure, and optional velocity gradient.

        Parameters
        ----------
        forces:
            Optional Stokeslet force vectors of shape ``(3, N_s)`` or
            ``(nd, 3, N_s)``.
        doublets:
            Optional Stresslet strength vectors of shape ``(3, N_s)`` or
            ``(nd, 3, N_s)``. Must be paired with *normals*.
        normals:
            Optional Stresslet orientation/normal vectors of shape ``(3, N_s)``
            or ``(nd, 3, N_s)``.
        pg:
            ``1`` for velocity (+ optional pressure), ``2`` for velocity,
            pressure, and ``(3, 3)`` velocity gradient tensor
            (``grad[..., i, j, :] = du_j / dx_i``).
        include_pressure:
            Whether to return the scalar pressure field when ``pg == 1``
            (always returned when ``pg == 2``).
        list3_p2p_threshold:
            Optional List-3 P2P threshold forwarded to the scalar Laplace engine.
        list4_p2p_threshold:
            Optional List-4 P2P threshold forwarded to the scalar Laplace engine.

        Returns
        -------
        StokesFMMResult
            Velocity, pressure, velocity gradient, and stage timings.
        """
        if pg not in (1, 2):
            raise ValueError(f"pg must be 1 or 2, got {pg!r}")
        if (doublets is None) != (normals is None):
            raise ValueError(
                "doublets and normals must both be provided or both be None"
            )

        t0 = time.perf_counter()
        tree = self.tree
        f_in, nd_f, sq_f = _norm_vec_field(
            forces, 3, tree.n_src, is_complex=False, name="forces"
        )
        m_in, nd_m, sq_m = _norm_vec_field(
            doublets, 3, tree.n_src, is_complex=False, name="doublets"
        )
        n_in, nd_n, sq_n = _norm_vec_field(
            normals, 3, tree.n_src, is_complex=False, name="normals"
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

        # Shifted coordinates relative to root center for roundoff-free far-field
        c0 = tree.root_center
        y0 = tree.src_soa - c0[:, None]
        x0 = tree.tgt_soa - c0[:, None]

        # Pack 4*nd Laplace densities in SoA order
        q_lap = (
            np.zeros((nd, 4, tree.n_src), dtype=np.float64)
            if f_soa is not None
            else None
        )
        d_lap = (
            np.zeros((nd, 4, 3, tree.n_src), dtype=np.float64)
            if m_soa is not None
            else None
        )
        inv_mu = 1.0 / self.viscosity

        if f_soa is not None:
            assert q_lap is not None
            fs = (0.5 * inv_mu) * f_soa
            q_lap[:, 0:3, :] = fs
            q_lap[:, 3, :] = np.sum(fs * y0[None, :, :], axis=1)

        if m_soa is not None and n_soa is not None:
            assert d_lap is not None
            for l_i in range(3):
                for k_i in range(3):
                    d_lap[:, l_i, k_i, :] = 0.5 * (
                        m_soa[:, l_i, :] * n_soa[:, k_i, :]
                        + n_soa[:, l_i, :] * m_soa[:, k_i, :]
                    )
            my = np.sum(m_soa * y0[None, :, :], axis=1)
            ny = np.sum(n_soa * y0[None, :, :], axis=1)
            for k_i in range(3):
                d_lap[:, 3, k_i, :] = 0.5 * (
                    m_soa[:, k_i, :] * ny + n_soa[:, k_i, :] * my
                )

        q_flat = None if q_lap is None else q_lap.reshape(4 * nd, tree.n_src)
        d_flat = None if d_lap is None else d_lap.reshape(4 * nd, 3, tree.n_src)

        # Far-field Lists 2, 3, 4 via single 4*nd batched 3D Laplace call
        extra_ord = (
            (2 if pg == 2 else 1) if m_soa is not None else (1 if pg == 2 else 0)
        )
        lap_res = self._lap_fmm.evaluate(
            charges=q_flat,
            dipoles=d_flat,
            pg=pg + 1,
            list3_p2p_threshold=list3_p2p_threshold,
            list4_p2p_threshold=list4_p2p_threshold,
            skip_list1=True,
            _pre_permuted=True,
            _extra_order=extra_ord,
        )
        pot_l = lap_res.pot.reshape(nd, 4, tree.n_tgt)
        assert lap_res.grad is not None
        grad_l = lap_res.grad.reshape(nd, 4, 3, tree.n_tgt)

        # Unpack far-field into vel, pressure, grad_u (in SoA target order)
        vel_soa = (
            pot_l[:, 0:3, :]
            - np.einsum("kn,dkin->din", x0, grad_l[:, 0:3, :, :])
            + grad_l[:, 3, :, :]
        )
        vel_soa = np.ascontiguousarray(vel_soa, dtype=np.float64)
        pres_soa = (
            np.ascontiguousarray(
                (-2.0 * self.viscosity)
                * (grad_l[:, 0, 0, :] + grad_l[:, 1, 1, :] + grad_l[:, 2, 2, :]),
                dtype=np.float64,
            )
            if want_p
            else None
        )
        grad_soa: np.ndarray | None = None
        if pg == 2:
            assert lap_res.hess is not None
            hl = lap_res.hess.reshape(nd, 4, 6, tree.n_tgt)
            # Symmetric 3x3 Hessian index map from [xx, xy, xz, yy, yz, zz]
            h_idx = ((0, 1, 2), (1, 3, 4), (2, 4, 5))
            g_arr = np.empty((nd, 3, 3, tree.n_tgt), dtype=np.float64)
            for i in range(3):
                for j in range(3):
                    hi = h_idx[i][j]
                    g_arr[:, i, j, :] = (
                        grad_l[:, j, i, :]
                        - grad_l[:, i, j, :]
                        - (
                            x0[0][None, :] * hl[:, 0, hi, :]
                            + x0[1][None, :] * hl[:, 1, hi, :]
                            + x0[2][None, :] * hl[:, 2, hi, :]
                        )
                        + hl[:, 3, hi, :]
                    )
            grad_soa = g_arr

        # Fused List-1 P2P directly via pre-bound Loopty Native-C (or NumPy fallback)
        tn0 = time.perf_counter()
        if self.backend == "c":
            plan = _get_list1_tile_plan(tree)
            if plan.has_pairs:
                assert plan.tz is not None and plan.sz is not None
                entries: list[tuple[int, np.ndarray]] = []
                if f_soa is not None:
                    for ax in range(3):
                        entries.append((ax, f_soa[:, ax, :]))
                if m_soa is not None and n_soa is not None:
                    for ax in range(3):
                        entries.append((3 + ax, m_soa[:, ax, :]))
                        entries.append((6 + ax, n_soa[:, ax, :]))
                c_f = 1.0 / (8.0 * math.pi * self.viscosity)
                c_fp = _INV_4PI
                c_s = 3.0 * _INV_4PI
                c_sp = self.viscosity * _INV_2PI
                bkey = ("list1_stokes3d", nd, c_f, c_fp, c_s, c_sp)
                cached = plan.bound_cache.get(bkey)
                if cached is None:
                    src_den = np.zeros((nd, 9, plan.n_st, _P2P_W), dtype=np.float64)
                    out_t = np.zeros((nd, 13, plan.n_tt, _P2P_W), dtype=np.float64)
                    kern = _get_classical_native_kernel(
                        "list1_stokes3d",
                        has_f=True,
                        has_s=True,
                        pg=2,
                        want_p=True,
                        parallel=plan.n_tt >= 32,
                    )
                    bound = kern.bind(
                        tx=plan.tx, ty=plan.ty, tz=plan.tz,
                        sx=plan.sx, sy=plan.sy, sz=plan.sz,
                        src_den=src_den, nbr_tile=plan.nbr_tiles_rows,
                        c_f=c_f, c_fp=c_fp, c_s=c_s, c_sp=c_sp, out=out_t,
                    )
                    cached = (src_den, out_t, bound)
                    plan.bound_cache[bkey] = cached
                src_den, out_t, bound = cached
                _pack_src_tiles_into(plan, src_den, entries)
                out_t.fill(0.0)
                bound()
                flat = out_t.reshape(nd, 13, plan.n_tt * _P2P_W)[:, :, plan.tgt_lane_of_pt]
                vel_soa += flat[:, 0:3, :]
                if pres_soa is not None:
                    pres_soa += flat[:, 3, :]
                if grad_soa is not None:
                    grad_soa += flat[:, 4:13, :].reshape(nd, 3, 3, tree.n_tgt)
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
                    vb, pb, gb = _direct_stokes3d_numpy(
                        tree.src_soa[:, s0:s1],
                        tree.tgt_soa[:, t0_b:t1_b],
                        None if f_soa is None else f_soa[:, :, s0:s1],
                        None if m_soa is None else m_soa[:, :, s0:s1],
                        None if n_soa is None else n_soa[:, :, s0:s1],
                        visc=self.viscosity,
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


def stokes3d_direct_eval(
    sources: Any,
    *,
    targets: Any | None = None,
    forces: Any | None = None,
    doublets: Any | None = None,
    normals: Any | None = None,
    pg: int = 1,
    include_pressure: bool = True,
    viscosity: float = 1.0,
    backend: AdaptiveBackendMode = "auto",
    layout: PointsLayout = "auto",
) -> tuple[np.ndarray, np.ndarray | None, np.ndarray | None]:
    """Direct pairwise 3D Stokeslet + Stresslet evaluation."""
    if pg not in (1, 2):
        raise ValueError(f"pg must be 1 or 2, got {pg!r}")
    if (doublets is None) != (normals is None):
        raise ValueError(
            "doublets and normals must both be provided or both be None"
        )
    src_arr, _dim = _normalize_points(sources, dim=3, layout=layout, name="sources")
    tgt_arr = (
        src_arr
        if targets is None
        else _normalize_points(targets, dim=3, layout=layout, name="targets")[0]
    )
    n_src, n_tgt = int(src_arr.shape[1]), int(tgt_arr.shape[1])
    f_in, nd_f, sq_f = _norm_vec_field(
        forces, 3, n_src, is_complex=False, name="forces"
    )
    m_in, nd_m, sq_m = _norm_vec_field(
        doublets, 3, n_src, is_complex=False, name="doublets"
    )
    n_in, nd_n, sq_n = _norm_vec_field(
        normals, 3, n_src, is_complex=False, name="normals"
    )
    nd, squeezed = _check_nd_consistency(
        [(f_in, nd_f, sq_f), (m_in, nd_m, sq_m), (n_in, nd_n, sq_n)]
    )
    want_p = bool(include_pressure or pg == 2)
    resolved = _resolve_backend(backend)
    if resolved == "numpy":
        vel, pres, grad = _direct_stokes3d_numpy(
            src_arr,
            tgt_arr,
            f_in,
            m_in,
            n_in,
            visc=float(viscosity),
            pg=pg,
            want_p=want_p,
        )
    else:
        aot_lib = _get_classical_aot_lib()
        vel = np.zeros((nd, 3, n_tgt), dtype=np.float64)
        pres = np.zeros((nd, n_tgt), dtype=np.float64) if want_p else None
        grad = np.zeros((nd, 3, 3, n_tgt), dtype=np.float64) if pg == 2 else None
        if n_src > 0 and n_tgt > 0:
            (tx_t, ty_t, tz_t), n_tt = _pad_targets_w4(tgt_arr, 3)
            src_den = np.zeros((nd, 9, n_src), dtype=np.float64)
            if f_in is not None:
                src_den[:, 0:3, :] = f_in
            if m_in is not None and n_in is not None:
                src_den[:, 3:6, :] = m_in
                src_den[:, 6:9, :] = n_in
            out_t = np.zeros((nd, 13, n_tt, _P2P_W), dtype=np.float64)
            visc_f = float(viscosity)
            aot_lib.classical_direct_stokes3d_f64(
                tx_t, ty_t, tz_t,
                np.ascontiguousarray(src_arr[0], dtype=np.float64),
                np.ascontiguousarray(src_arr[1], dtype=np.float64),
                np.ascontiguousarray(src_arr[2], dtype=np.float64),
                src_den,
                1.0 / (8.0 * math.pi * visc_f), _INV_4PI,
                3.0 * _INV_4PI, visc_f * _INV_2PI, out_t,
            )
            flat = out_t.reshape(nd, 13, n_tt * _P2P_W)[:, :, :n_tgt]
            vel[:] = flat[:, 0:3, :]
            if pres is not None:
                pres[:] = flat[:, 3, :]
            if grad is not None:
                grad[:] = flat[:, 4:13, :].reshape(nd, 3, 3, n_tgt)
    if squeezed:
        vel = vel[0]
        if pres is not None:
            pres = pres[0]
        if grad is not None:
            grad = grad[0]
    return vel, pres, grad
