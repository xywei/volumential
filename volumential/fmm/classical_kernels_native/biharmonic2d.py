# SPDX-License-Identifier: MIT
# ruff: noqa: E501
"""Pillar 4b: 2D scalar and Goursat biharmonic FMM (bhfmm2d parity)."""

from __future__ import annotations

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
    _normalize_densities,
    _normalize_points,
    _peak_rss_mb,
    _resolve_backend,
)
from volumential.fmm.classical_kernels_native._lap2d_loopty import (
    _eval_cauchy2d_far_loopty,
)
from volumential.fmm.classical_kernels_native._numpy_eval_2d import (
    _eval_cauchy2d_far_np,
)
from volumential.fmm.classical_kernels_native.runtime import (
    _P2P_W,
    _get_classical_aot_lib,
    _get_classical_native_kernel,
    _get_list1_tile_plan,
    _get_stream2d_list1_plan,
    _pack_src_tiles,
    _pad_targets_w4,
)
from volumential.fmm.classical_kernels_native.scalar_fmm import AdaptiveClassicalFMM
from volumential.fmm.classical_kernels_native.types import (
    _INV_8PI,
    Biharmonic2DFMMResult,
    _check_nd_consistency,
    _norm_scalar_field,
    _select_order_classical,
)


def _direct_bh2d_scalar_numpy(
    src: np.ndarray,
    tgt: np.ndarray,
    q: np.ndarray | None,
    dip: np.ndarray | None,
    *,
    scale: float,
    pg: int,
    include_dip_lin: bool = True,
) -> tuple[np.ndarray, np.ndarray | None, np.ndarray | None]:
    """Vectorized pure-NumPy 2D scalar biharmonic direct summation."""
    n_tgt = int(tgt.shape[1])
    nd = int(q.shape[0]) if q is not None else int(dip.shape[0])  # type: ignore[union-attr]
    pot = np.zeros((nd, n_tgt), dtype=np.float64)
    grad = np.zeros((nd, 2, n_tgt), dtype=np.float64) if pg >= 2 else None
    hess = np.zeros((nd, 3, n_tgt), dtype=np.float64) if pg == 3 else None
    dip_c = 1.0 if include_dip_lin else 0.0

    chunk = 128
    for i0 in range(0, n_tgt, chunk):
        i1 = min(n_tgt, i0 + chunk)
        dx = tgt[0, i0:i1, None] - src[0, None, :]
        dy = tgt[1, i0:i1, None] - src[1, None, :]
        r2 = dx * dx + dy * dy
        mask = r2 > 0.0
        sr2 = np.where(mask, r2, 1.0)
        lr = np.where(mask, 0.5 * np.log(sr2), 0.0)
        ir2 = np.where(mask, 1.0 / sr2, 0.0)
        a0 = np.where(mask, r2 * lr, 0.0)
        a1 = np.where(mask, 2.0 * lr + 1.0, 0.0)
        a1_d = np.where(mask, 2.0 * lr + dip_c, 0.0)
        a2 = 2.0 * ir2
        a3 = -4.0 * ir2 * ir2
        dl = (dx, dy)
        if q is not None:
            pot[:, i0:i1] += scale * (q @ a0.T)
            if grad is not None:
                grad[:, 0, i0:i1] += scale * (q @ (a1 * dx).T)
                grad[:, 1, i0:i1] += scale * (q @ (a1 * dy).T)
            if hess is not None:
                hess[:, 0, i0:i1] += scale * (q @ (a1 + a2 * dx * dx).T)
                hess[:, 1, i0:i1] += scale * (q @ (a2 * dx * dy).T)
                hess[:, 2, i0:i1] += scale * (q @ (a1 + a2 * dy * dy).T)
        if dip is not None:
            pot[:, i0:i1] -= scale * (
                dip[:, 0, :] @ (a1_d * dx).T + dip[:, 1, :] @ (a1_d * dy).T
            )
            if grad is not None:
                for a in range(2):
                    acc = np.zeros((nd, i1 - i0), dtype=np.float64)
                    for b in range(2):
                        mat = (a1_d if a == b else 0.0) + a2 * dl[a] * dl[b]
                        acc -= dip[:, b, :] @ mat.T
                    grad[:, a, i0:i1] += scale * acc
                if not include_dip_lin:
                    coinc = (~mask).astype(np.float64)
                    grad[:, 0, i0:i1] += scale * (dip[:, 0, :] @ coinc.T)
                    grad[:, 1, i0:i1] += scale * (dip[:, 1, :] @ coinc.T)
            if hess is not None:
                for h_i, (a, b) in enumerate(((0, 0), (0, 1), (1, 1))):
                    acc = np.zeros((nd, i1 - i0), dtype=np.float64)
                    for c in range(2):
                        ta2 = (
                            (dl[c] if a == b else 0.0)
                            + (dl[b] if a == c else 0.0)
                            + (dl[a] if b == c else 0.0)
                        )
                        acc -= (
                            dip[:, c, :] @ (a2 * ta2 + a3 * dl[a] * dl[b] * dl[c]).T
                        )
                    hess[:, h_i, i0:i1] += scale * acc
    return pot, grad, hess


def _direct_bh2d_goursat_numpy(
    src: np.ndarray,
    tgt: np.ndarray,
    c1: np.ndarray | None,
    c2: np.ndarray | None,
    d1: np.ndarray | None,
    d2: np.ndarray | None,
    d3: np.ndarray | None,
    *,
    pg: int,
) -> tuple[np.ndarray, np.ndarray | None, np.ndarray | None]:
    """Vectorized pure-NumPy 2D Goursat biharmonic (FMM2D ``bhfmm2d`` + Hessian)."""
    n_tgt = int(tgt.shape[1])
    nd = next(a.shape[0] for a in (c1, c2, d1, d2, d3) if a is not None)
    pot = np.zeros((nd, n_tgt), dtype=np.complex128)
    grad = np.zeros((nd, 3, n_tgt), dtype=np.complex128) if pg >= 2 else None
    hess = np.zeros((nd, 3, n_tgt), dtype=np.complex128) if pg == 3 else None

    chunk = 128
    for i0 in range(0, n_tgt, chunk):
        i1 = min(n_tgt, i0 + chunk)
        dx = tgt[0, i0:i1, None] - src[0, None, :]
        dy = tgt[1, i0:i1, None] - src[1, None, :]
        z = dx + 1j * dy
        r2 = dx * dx + dy * dy
        mask = r2 > 0.0
        sz = np.where(mask, z, 1.0 + 0.0j)
        z1 = np.where(mask, 1.0 / sz, 0.0 + 0.0j)
        zb1 = np.conj(z1)
        z2, zb2 = z1 * z1, zb1 * zb1
        z3, zb3 = z2 * z1, zb2 * zb1
        zb4 = zb2 * zb2
        two_lr = np.where(mask, np.log(np.where(mask, r2, 1.0)), 0.0)

        zz = np.zeros((nd, i1 - i0), dtype=np.complex128) if pg == 3 else None
        zb = np.zeros((nd, i1 - i0), dtype=np.complex128) if pg == 3 else None
        bb = np.zeros((nd, i1 - i0), dtype=np.complex128) if pg == 3 else None

        if c1 is not None:
            pot[:, i0:i1] += c1 @ two_lr.T
            if grad is not None:
                grad[:, 0, i0:i1] += c1 @ z1.T
                grad[:, 2, i0:i1] += c1 @ zb1.T
            if zz is not None and bb is not None:
                zz -= c1 @ z2.T
                bb -= c1 @ zb2.T
        if c2 is not None:
            pot[:, i0:i1] += c2 @ (z * zb1).T
            if grad is not None:
                grad[:, 1, i0:i1] += c2 @ zb1.T
                grad[:, 2, i0:i1] -= c2 @ (z * zb2).T
            if zb is not None and bb is not None:
                zb -= c2 @ zb2.T
                bb += 2.0 * (c2 @ (z * zb3).T)
        if d1 is not None:
            pot[:, i0:i1] += d1 @ z1.T
            if grad is not None:
                grad[:, 0, i0:i1] -= d1 @ z2.T
            if zz is not None:
                zz += 2.0 * (d1 @ z3.T)
        if d2 is not None:
            pot[:, i0:i1] += d2 @ (z * zb2).T
            if grad is not None:
                grad[:, 1, i0:i1] += d2 @ zb2.T
                grad[:, 2, i0:i1] -= 2.0 * (d2 @ (z * zb3).T)
            if zb is not None and bb is not None:
                zb -= 2.0 * (d2 @ zb3.T)
                bb += 6.0 * (d2 @ (z * zb4).T)
        if d3 is not None:
            pot[:, i0:i1] += d3 @ zb1.T
            if grad is not None:
                grad[:, 2, i0:i1] -= d3 @ zb2.T
            if bb is not None:
                bb += 2.0 * (d3 @ zb3.T)
        if hess is not None and zz is not None and zb is not None and bb is not None:
            hess[:, 0, i0:i1] = zz + 2.0 * zb + bb
            hess[:, 1, i0:i1] = 1j * (zz - bb)
            hess[:, 2, i0:i1] = -zz + 2.0 * zb - bb
    return pot, grad, hess


class AdaptiveBiharmonic2DFMM:
    """Compiled C99+OpenMP 2D Biharmonic FMM (scalar :math:`r^2\\log r` & ``bhfmm2d``).

    Provides both:

    - :meth:`evaluate`: scalar 2D biharmonic (:math:`r^2 \\log r` + dipoles) to
      potential, gradient, and full symmetric Hessian (``pg in {1, 2, 3}``) via
      an exact 4-scalar 2D Laplace decomposition + fused C99 List-1 P2P.
    - :meth:`evaluate_goursat`: complex Goursat biharmonic matching FMM2D
      ``bhfmm2d`` (plus full Hessian ``pg = 3``) via batched 2D holomorphic
      Cauchy + 2D Laplace far-field calls + fused C99 List-1 P2P.

    Parameters
    ----------
    sources:
        Source coordinates of shape ``(2, N_s)`` or ``(N_s, 2)``.
    targets:
        Optional target coordinates of shape ``(2, N_t)`` or ``(N_t, 2)``.
    tol:
        Target relative tolerance in ``(0, 0.1]``.
    normalization:
        ``'green'`` (:math:`\\frac{1}{8\\pi} r^2 \\log r`) or ``'raw'``
        (:math:`r^2 \\log r`) for :meth:`evaluate`.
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
        normalization: KernelNormalization = "green",
        config: AdaptiveTreeConfig | None = None,
        layout: PointsLayout = "auto",
    ) -> None:
        self.normalization: KernelNormalization = normalization
        self.scale: float = _INV_8PI if normalization == "green" else 1.0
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
                f"AdaptiveBiharmonic2DFMM requires 2D points, got dim={self._lap_fmm.dim}"
            )
        self.tree: AdaptiveTree = self._lap_fmm.tree
        self.tol: float = self._lap_fmm.tol
        self.backend: Literal["c", "numpy"] = self._lap_fmm.backend

    def evaluate(
        self,
        charges: Any | None = None,
        dipoles: Any | None = None,
        *,
        pg: int = 1,
        list3_p2p_threshold: int | None = None,
        list4_p2p_threshold: int | None = None,
    ) -> Biharmonic2DFMMResult:
        """Evaluate scalar 2D biharmonic (:math:`r^2 \\log r` + dipoles, ``pg=1..3``)."""
        if pg not in (1, 2, 3):
            raise ValueError(f"pg must be 1, 2, or 3, got {pg!r}")
        t0 = time.perf_counter()
        tree = self.tree
        q_in, d_in, nd, squeezed = _normalize_densities(
            2, tree.n_src, charges, dipoles, is_complex=False
        )
        q_soa = (
            None if q_in is None else np.ascontiguousarray(q_in[:, tree.src_perm])
        )
        d_soa = (
            None if d_in is None else np.ascontiguousarray(d_in[:, :, tree.src_perm])
        )

        c0 = tree.root_center
        y0 = tree.src_soa - c0[:, None]
        x0 = tree.tgt_soa - c0[:, None]
        y02 = y0[0] * y0[0] + y0[1] * y0[1]
        x02 = x0[0] * x0[0] + x0[1] * x0[1]

        # Exact 4-charge 2D Laplace decomposition (zero Laplace dipoles needed!)
        q_lap = np.zeros((nd, 4, tree.n_src), dtype=np.float64)
        if q_soa is not None:
            q_lap[:, 0, :] += q_soa
            q_lap[:, 1, :] += q_soa * y0[0][None, :]
            q_lap[:, 2, :] += q_soa * y0[1][None, :]
            q_lap[:, 3, :] += q_soa * y02[None, :]
        if d_soa is not None:
            q_lap[:, 1, :] += d_soa[:, 0, :]
            q_lap[:, 2, :] += d_soa[:, 1, :]
            q_lap[:, 3, :] += 2.0 * (
                d_soa[:, 0, :] * y0[0][None, :] + d_soa[:, 1, :] * y0[1][None, :]
            )

        lap_res = self._lap_fmm.evaluate(
            charges=q_lap.reshape(4 * nd, tree.n_src),
            dipoles=None,
            pg=pg,
            list3_p2p_threshold=list3_p2p_threshold,
            list4_p2p_threshold=list4_p2p_threshold,
            skip_list1=True,
            _pre_permuted=True,
        )
        lp = lap_res.pot.reshape(nd, 4, tree.n_tgt)
        sc = self.scale

        pot_soa = np.ascontiguousarray(
            sc
            * (
                x02[None, :] * lp[:, 0, :]
                - 2.0 * x0[0][None, :] * lp[:, 1, :]
                - 2.0 * x0[1][None, :] * lp[:, 2, :]
                + lp[:, 3, :]
            ),
            dtype=np.float64,
        )
        grad_soa: np.ndarray | None = None
        hess_soa: np.ndarray | None = None
        if pg >= 2:
            assert lap_res.grad is not None
            lg = lap_res.grad.reshape(nd, 4, 2, tree.n_tgt)
            g_arr = np.empty((nd, 2, tree.n_tgt), dtype=np.float64)
            g_arr[:, 0, :] = sc * (
                2.0 * x0[0][None, :] * lp[:, 0, :]
                + x02[None, :] * lg[:, 0, 0, :]
                - 2.0 * lp[:, 1, :]
                - 2.0 * x0[0][None, :] * lg[:, 1, 0, :]
                - 2.0 * x0[1][None, :] * lg[:, 2, 0, :]
                + lg[:, 3, 0, :]
            )
            g_arr[:, 1, :] = sc * (
                2.0 * x0[1][None, :] * lp[:, 0, :]
                + x02[None, :] * lg[:, 0, 1, :]
                - 2.0 * x0[0][None, :] * lg[:, 1, 1, :]
                - 2.0 * lp[:, 2, :]
                - 2.0 * x0[1][None, :] * lg[:, 2, 1, :]
                + lg[:, 3, 1, :]
            )
            grad_soa = g_arr
            if pg == 3:
                assert lap_res.hess is not None
                lh = lap_res.hess.reshape(nd, 4, 3, tree.n_tgt)
                h_arr = np.empty((nd, 3, tree.n_tgt), dtype=np.float64)
                h_arr[:, 0, :] = sc * (
                    2.0 * lp[:, 0, :]
                    + 4.0 * x0[0][None, :] * lg[:, 0, 0, :]
                    + x02[None, :] * lh[:, 0, 0, :]
                    - 4.0 * lg[:, 1, 0, :]
                    - 2.0 * x0[0][None, :] * lh[:, 1, 0, :]
                    - 2.0 * x0[1][None, :] * lh[:, 2, 0, :]
                    + lh[:, 3, 0, :]
                )
                h_arr[:, 1, :] = sc * (
                    2.0 * x0[0][None, :] * lg[:, 0, 1, :]
                    + 2.0 * x0[1][None, :] * lg[:, 0, 0, :]
                    + x02[None, :] * lh[:, 0, 1, :]
                    - 2.0 * lg[:, 1, 1, :]
                    - 2.0 * lg[:, 2, 0, :]
                    - 2.0 * x0[0][None, :] * lh[:, 1, 1, :]
                    - 2.0 * x0[1][None, :] * lh[:, 2, 1, :]
                    + lh[:, 3, 1, :]
                )
                h_arr[:, 2, :] = sc * (
                    2.0 * lp[:, 0, :]
                    + 4.0 * x0[1][None, :] * lg[:, 0, 1, :]
                    + x02[None, :] * lh[:, 0, 2, :]
                    - 2.0 * x0[0][None, :] * lh[:, 1, 2, :]
                    - 4.0 * lg[:, 2, 1, :]
                    - 2.0 * x0[1][None, :] * lh[:, 2, 2, :]
                    + lh[:, 3, 2, :]
                )
                hess_soa = h_arr

        # Global linear polynomial term from dipoles: -d.(x0 - y0) across ALL pairs
        if d_soa is not None:
            d_sum = np.sum(d_soa, axis=2)  # (nd, 2)
            dy_sum = np.sum(
                d_soa[:, 0, :] * y0[0][None, :] + d_soa[:, 1, :] * y0[1][None, :],
                axis=1,
            )
            pot_soa += sc * (
                -(d_sum[:, 0:1] * x0[0][None, :] + d_sum[:, 1:2] * x0[1][None, :])
                + dy_sum[:, None]
            )
            if grad_soa is not None:
                grad_soa[:, 0, :] -= sc * d_sum[:, 0:1]
                grad_soa[:, 1, :] -= sc * d_sum[:, 1:2]

        # Fused List-1 P2P (with include_dip_lin=0 since global polynomial covers all pairs!)
        tn0 = time.perf_counter()
        if self.backend == "c":
            splan = _get_stream2d_list1_plan(tree)
            if splan.has_pairs:
                from loopty import Rows

                bkey = ("stream_list1_bh2d_scalar", float(sc))
                cached = splan.bound_cache.get(bkey)
                if cached is None:
                    n_nb = splan.n_nbr_total
                    n_ta = splan.n_tgt_active
                    q_b = np.zeros(n_nb, dtype=np.float64)
                    px_b = np.zeros(n_nb, dtype=np.float64)
                    py_b = np.zeros(n_nb, dtype=np.float64)
                    outs = [np.zeros(n_ta, dtype=np.float64) for _ in range(6)]
                    kern = _get_classical_native_kernel(
                        "list1_bh2d_scalar", parallel=splan.n_chunks >= 8
                    )
                    bound = kern.bind(
                        tx=splan.tx_rows,
                        ty=splan.ty_rows,
                        sx_nbr=splan.sx_nbr_rows,
                        sy_nbr=splan.sy_nbr_rows,
                        q_nbr=Rows(q_b, offsets=splan.nbr_offs),
                        px_nbr=Rows(px_b, offsets=splan.nbr_offs),
                        py_nbr=Rows(py_b, offsets=splan.nbr_offs),
                        scale=sc,
                        out0=Rows(outs[0], offsets=splan.tgt_offs),
                        out1=Rows(outs[1], offsets=splan.tgt_offs),
                        out2=Rows(outs[2], offsets=splan.tgt_offs),
                        out3=Rows(outs[3], offsets=splan.tgt_offs),
                        out4=Rows(outs[4], offsets=splan.tgt_offs),
                        out5=Rows(outs[5], offsets=splan.tgt_offs),
                    )
                    cached = (q_b, px_b, py_b, outs, bound)
                    splan.bound_cache[bkey] = cached
                q_b, px_b, py_b, outs, bound = cached
                n_idx = splan.nbr_src_idx
                t_idx = splan.tgt_idx
                for d in range(nd):
                    if q_soa is not None:
                        q_b[:] = q_soa[d, n_idx]
                    else:
                        q_b.fill(0.0)
                    if d_soa is not None:
                        px_b[:] = d_soa[d, 0, n_idx]
                        py_b[:] = d_soa[d, 1, n_idx]
                    else:
                        px_b.fill(0.0)
                        py_b.fill(0.0)
                    bound()
                    pot_soa[d, t_idx] += outs[0]
                    if grad_soa is not None:
                        grad_soa[d, 0, t_idx] += outs[1]
                        grad_soa[d, 1, t_idx] += outs[2]
                    if hess_soa is not None:
                        hess_soa[d, 0, t_idx] += outs[3]
                        hess_soa[d, 1, t_idx] += outs[4]
                        hess_soa[d, 2, t_idx] += outs[5]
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
                    pb, gb, hb = _direct_bh2d_scalar_numpy(
                        tree.src_soa[:, s0:s1],
                        tree.tgt_soa[:, t0_b:t1_b],
                        None if q_soa is None else q_soa[:, s0:s1],
                        None if d_soa is None else d_soa[:, :, s0:s1],
                        scale=sc,
                        pg=pg,
                        include_dip_lin=False,
                    )
                    pot_soa[:, t0_b:t1_b] += pb
                    if grad_soa is not None and gb is not None:
                        grad_soa[:, :, t0_b:t1_b] += gb
                    if hess_soa is not None and hb is not None:
                        hess_soa[:, :, t0_b:t1_b] += hb
        near_s = time.perf_counter() - tn0

        pot_out = np.ascontiguousarray(pot_soa[:, tree.tgt_inv_perm])
        grad_out = (
            None
            if grad_soa is None
            else np.ascontiguousarray(grad_soa[:, :, tree.tgt_inv_perm])
        )
        hess_out = (
            None
            if hess_soa is None
            else np.ascontiguousarray(hess_soa[:, :, tree.tgt_inv_perm])
        )
        if squeezed:
            pot_out = pot_out[0]
            if grad_out is not None:
                grad_out = grad_out[0]
            if hess_out is not None:
                hess_out = hess_out[0]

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
        return Biharmonic2DFMMResult(
            pot=pot_out, grad=grad_out, hess=hess_out, timing=timing
        )

    def evaluate_goursat(
        self,
        charge1: Any | None = None,
        charge2: Any | None = None,
        dip1: Any | None = None,
        dip2: Any | None = None,
        dip3: Any | None = None,
        *,
        pg: int = 1,
        list3_p2p_threshold: int | None = None,
        list4_p2p_threshold: int | None = None,
    ) -> Biharmonic2DFMMResult:
        """Evaluate FMM2D ``bhfmm2d`` Goursat biharmonic potential, gradient, & Hessian."""
        if pg not in (1, 2, 3):
            raise ValueError(f"pg must be 1, 2, or 3, got {pg!r}")
        t0 = time.perf_counter()
        tree = self.tree
        c1_in, n1, sq1 = _norm_scalar_field(
            charge1, tree.n_src, is_complex=True, name="charge1"
        )
        c2_in, n2, sq2 = _norm_scalar_field(
            charge2, tree.n_src, is_complex=True, name="charge2"
        )
        d1_in, n3, sq3 = _norm_scalar_field(
            dip1, tree.n_src, is_complex=True, name="dip1"
        )
        d2_in, n4, sq4 = _norm_scalar_field(
            dip2, tree.n_src, is_complex=True, name="dip2"
        )
        d3_in, n5, sq5 = _norm_scalar_field(
            dip3, tree.n_src, is_complex=True, name="dip3"
        )
        nd, squeezed = _check_nd_consistency(
            [
                (c1_in, n1, sq1),
                (c2_in, n2, sq2),
                (d1_in, n3, sq3),
                (d2_in, n4, sq4),
                (d3_in, n5, sq5),
            ]
        )

        c1_s = (
            None if c1_in is None else np.ascontiguousarray(c1_in[:, tree.src_perm])
        )
        c2_s = (
            None if c2_in is None else np.ascontiguousarray(c2_in[:, tree.src_perm])
        )
        d1_s = (
            None if d1_in is None else np.ascontiguousarray(d1_in[:, tree.src_perm])
        )
        d2_s = (
            None if d2_in is None else np.ascontiguousarray(d2_in[:, tree.src_perm])
        )
        d3_s = (
            None if d3_in is None else np.ascontiguousarray(d3_in[:, tree.src_perm])
        )

        c0 = tree.root_center
        zs0 = (tree.src_soa[0] - c0[0]) + 1j * (tree.src_soa[1] - c0[1])
        zt0 = (tree.tgt_soa[0] - c0[0]) + 1j * (tree.tgt_soa[1] - c0[1])

        pot_soa = np.zeros((nd, tree.n_tgt), dtype=np.complex128)
        grad_soa = (
            np.zeros((nd, 3, tree.n_tgt), dtype=np.complex128) if pg >= 2 else None
        )
        zz_soa = np.zeros((nd, tree.n_tgt), dtype=np.complex128) if pg == 3 else None
        zb_soa = np.zeros((nd, tree.n_tgt), dtype=np.complex128) if pg == 3 else None
        bb_soa = np.zeros((nd, tree.n_tgt), dtype=np.complex128) if pg == 3 else None

        order = _select_order_classical(
            2, "laplace", self.tol, has_dipoles=True, pg=pg
        )
        p2m_s = m2m_s = m2l_s = list3_s = list4_s = l2l_s = l2p_s = 0.0

        # Part A: 2*c1 * log|z - z_j| via 2*nd real 2D Laplace far-field
        if c1_s is not None:
            q_c1 = np.ascontiguousarray(
                np.concatenate([2.0 * np.real(c1_s), 2.0 * np.imag(c1_s)], axis=0)
            )
            lres = self._lap_fmm.evaluate(
                charges=q_c1,
                dipoles=None,
                pg=pg,
                list3_p2p_threshold=list3_p2p_threshold,
                list4_p2p_threshold=list4_p2p_threshold,
                skip_list1=True,
                _pre_permuted=True,
            )
            lt = lres.timing
            p2m_s += lt.p2m_s
            m2m_s += lt.m2m_s
            m2l_s += lt.m2l_s
            list3_s += lt.list3_s
            list4_s += lt.list4_s
            l2l_s += lt.l2l_s
            l2p_s += lt.l2p_s
            pot_soa += lres.pot[:nd] + 1j * lres.pot[nd:]
            if grad_soa is not None:
                assert lres.grad is not None
                gx = lres.grad[:nd, 0, :] + 1j * lres.grad[nd:, 0, :]
                gy = lres.grad[:nd, 1, :] + 1j * lres.grad[nd:, 1, :]
                grad_soa[:, 0, :] += 0.5 * (gx - 1j * gy)
                grad_soa[:, 2, :] += 0.5 * (gx + 1j * gy)
            if pg == 3:
                assert (
                    lres.hess is not None
                    and zz_soa is not None
                    and bb_soa is not None
                )
                hxx = lres.hess[:nd, 0, :] + 1j * lres.hess[nd:, 0, :]
                hxy = lres.hess[:nd, 1, :] + 1j * lres.hess[nd:, 1, :]
                # Harmonic: hyy = -hxx => d_z^2 = (hxx - i*hxy)/2, d_zb^2 = (hxx + i*hxy)/2
                zz_soa += 0.5 * (hxx - 1j * hxy)
                bb_soa += 0.5 * (hxx + 1j * hxy)

        # Part B: Holomorphic Cauchy batch for [H1, conj(A1), conj(A2)]
        has_cauchy = any(x is not None for x in (c2_s, d1_s, d2_s, d3_s))
        if has_cauchy:
            a_c = np.zeros((nd, 3, tree.n_src), dtype=np.complex128)
            b_c = np.zeros((nd, 3, tree.n_src), dtype=np.complex128)
            if d1_s is not None:
                a_c[:, 0, :] += d1_s
            if c2_s is not None:
                a_c[:, 1, :] += np.conj(c2_s)
                a_c[:, 2, :] -= np.conj(zs0[None, :] * c2_s)
            if d2_s is not None:
                b_c[:, 1, :] += np.conj(d2_s)
                b_c[:, 2, :] -= np.conj(zs0[None, :] * d2_s)
            if d3_s is not None:
                a_c[:, 2, :] += np.conj(d3_s)

            a_flat = a_c.reshape(3 * nd, tree.n_src)
            b_flat = b_c.reshape(3 * nd, tree.n_src)
            has_a = 1 if np.any(a_flat != 0.0) else 0
            has_b = 1 if np.any(b_flat != 0.0) else 0
            if self.backend == "c":
                f0_f, f1_f, f2_f, t_c = _eval_cauchy2d_far_loopty(
                    tree, a_flat, b_flat, order=order, pg=pg
                )
                f0 = f0_f.reshape(nd, 3, tree.n_tgt)
                f1 = None if f1_f is None else f1_f.reshape(nd, 3, tree.n_tgt)
                f2 = None if f2_f is None else f2_f.reshape(nd, 3, tree.n_tgt)
                p2m_s += t_c[0]
                m2m_s += t_c[1]
                m2l_s += t_c[2]
                list3_s += t_c[3]
                list4_s += t_c[4]
                l2l_s += t_c[5]
                l2p_s += t_c[6]
            else:
                f0_f, f1_f, f2_f, tm = _eval_cauchy2d_far_np(
                    tree,
                    a_flat if has_a else None,
                    b_flat if has_b else None,
                    order=order,
                    pg=pg,
                )
                f0 = f0_f.reshape(nd, 3, tree.n_tgt)
                f1 = None if f1_f is None else f1_f.reshape(nd, 3, tree.n_tgt)
                f2 = None if f2_f is None else f2_f.reshape(nd, 3, tree.n_tgt)
                p2m_s += tm["p2m_s"]
                m2m_s += tm["m2m_s"]
                m2l_s += tm["m2l_s"]
                list3_s += tm["list3_s"]
                list4_s += tm["list4_s"]
                l2l_s += tm["l2l_s"]
                l2p_s += tm["l2p_s"]

            h1 = f0[:, 0, :]
            a1 = np.conj(f0[:, 1, :])
            a2 = np.conj(f0[:, 2, :])
            pot_soa += h1 + zt0[None, :] * a1 + a2
            if grad_soa is not None:
                assert f1 is not None
                grad_soa[:, 0, :] += f1[:, 0, :]
                grad_soa[:, 1, :] += a1
                grad_soa[:, 2, :] += zt0[None, :] * np.conj(f1[:, 1, :]) + np.conj(
                    f1[:, 2, :]
                )
            if pg == 3:
                assert f1 is not None and f2 is not None
                assert (
                    zz_soa is not None and zb_soa is not None and bb_soa is not None
                )
                zz_soa += f2[:, 0, :]
                zb_soa += np.conj(f1[:, 1, :])
                bb_soa += zt0[None, :] * np.conj(f2[:, 1, :]) + np.conj(f2[:, 2, :])

        hess_soa: np.ndarray | None = None
        if pg == 3:
            assert zz_soa is not None and zb_soa is not None and bb_soa is not None
            h_arr = np.empty((nd, 3, tree.n_tgt), dtype=np.complex128)
            h_arr[:, 0, :] = zz_soa + 2.0 * zb_soa + bb_soa
            h_arr[:, 1, :] = 1j * (zz_soa - bb_soa)
            h_arr[:, 2, :] = -zz_soa + 2.0 * zb_soa - bb_soa
            hess_soa = h_arr

        # Fused List-1 Goursat P2P
        tn0 = time.perf_counter()
        if self.backend == "c":
            plan = _get_list1_tile_plan(tree)
            if plan.has_pairs:
                er_list = []
                ei_list = []
                for slot, arr in enumerate((c1_s, c2_s, d1_s, d2_s, d3_s)):
                    if arr is not None:
                        er_list.append((slot, np.real(arr)))
                        ei_list.append((slot, np.imag(arr)))
                den_r = _pack_src_tiles(plan, nd, 5, er_list)
                den_i = _pack_src_tiles(plan, nd, 5, ei_list)
                out_r = np.zeros((nd, 7, plan.n_tt, _P2P_W), dtype=np.float64)
                out_i = np.zeros((nd, 7, plan.n_tt, _P2P_W), dtype=np.float64)
                kern = _get_classical_native_kernel("list1_bh2d_goursat", pg=3)
                kern(
                    tx=plan.tx, ty=plan.ty, sx=plan.sx, sy=plan.sy,
                    den_r=den_r, den_i=den_i, nbr_tile=plan.nbr_tiles_rows,
                    out_r=out_r, out_i=out_i,
                )
                fr = out_r.reshape(nd, 7, plan.n_tt * _P2P_W)[:, :, plan.tgt_lane_of_pt]
                fi = out_i.reshape(nd, 7, plan.n_tt * _P2P_W)[:, :, plan.tgt_lane_of_pt]
                pot_soa += fr[:, 0, :] + 1j * fi[:, 0, :]
                if grad_soa is not None:
                    grad_soa += fr[:, 1:4, :] + 1j * fi[:, 1:4, :]
                if hess_soa is not None:
                    hess_soa += fr[:, 4:7, :] + 1j * fi[:, 4:7, :]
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
                    pb, gb, hb = _direct_bh2d_goursat_numpy(
                        tree.src_soa[:, s0:s1],
                        tree.tgt_soa[:, t0_b:t1_b],
                        None if c1_s is None else c1_s[:, s0:s1],
                        None if c2_s is None else c2_s[:, s0:s1],
                        None if d1_s is None else d1_s[:, s0:s1],
                        None if d2_s is None else d2_s[:, s0:s1],
                        None if d3_s is None else d3_s[:, s0:s1],
                        pg=pg,
                    )
                    pot_soa[:, t0_b:t1_b] += pb
                    if grad_soa is not None and gb is not None:
                        grad_soa[:, :, t0_b:t1_b] += gb
                    if hess_soa is not None and hb is not None:
                        hess_soa[:, :, t0_b:t1_b] += hb
        near_s = time.perf_counter() - tn0

        pot_out = np.ascontiguousarray(pot_soa[:, tree.tgt_inv_perm])
        grad_out = (
            None
            if grad_soa is None
            else np.ascontiguousarray(grad_soa[:, :, tree.tgt_inv_perm])
        )
        hess_out = (
            None
            if hess_soa is None
            else np.ascontiguousarray(hess_soa[:, :, tree.tgt_inv_perm])
        )
        if squeezed:
            pot_out = pot_out[0]
            if grad_out is not None:
                grad_out = grad_out[0]
            if hess_out is not None:
                hess_out = hess_out[0]

        far_s = p2m_s + m2m_s + m2l_s + list3_s + list4_s + l2l_s + l2p_s
        timing = AdaptiveFMMTiming(
            tree_build_s=tree.tree_build_s,
            list_build_s=tree.list_build_s,
            p2m_s=p2m_s,
            m2m_s=m2m_s,
            m2l_s=m2l_s,
            list3_s=list3_s,
            list4_s=list4_s,
            l2l_s=l2l_s,
            l2p_s=l2p_s,
            near_list1_s=near_s,
            far_list234_s=far_s,
            total_s=time.perf_counter() - t0,
            peak_rss_mb=_peak_rss_mb(),
            n_boxes=tree.n_boxes,
            n_leaves=tree.n_leaves,
            max_depth=tree.max_depth,
            order=order,
            backend=self.backend,
        )
        return Biharmonic2DFMMResult(
            pot=pot_out, grad=grad_out, hess=hess_out, timing=timing
        )


def biharmonic2d_direct_eval(
    sources: Any,
    *,
    targets: Any | None = None,
    charges: Any | None = None,
    dipoles: Any | None = None,
    pg: int = 1,
    normalization: KernelNormalization = "green",
    backend: AdaptiveBackendMode = "auto",
    layout: PointsLayout = "auto",
) -> tuple[np.ndarray, np.ndarray | None, np.ndarray | None]:
    """Direct pairwise scalar 2D biharmonic (:math:`r^2 \\log r` + dipoles) evaluation."""
    if pg not in (1, 2, 3):
        raise ValueError(f"pg must be 1, 2, or 3, got {pg!r}")
    src_arr, _ = _normalize_points(sources, dim=2, layout=layout, name="sources")
    tgt_arr = (
        src_arr
        if targets is None
        else _normalize_points(targets, dim=2, layout=layout, name="targets")[0]
    )
    n_src, n_tgt = int(src_arr.shape[1]), int(tgt_arr.shape[1])
    q_in, d_in, nd, squeezed = _normalize_densities(
        2, n_src, charges, dipoles, is_complex=False
    )
    sc = _INV_8PI if normalization == "green" else 1.0
    resolved = _resolve_backend(backend)
    if resolved == "numpy":
        pot, grad, hess = _direct_bh2d_scalar_numpy(
            src_arr, tgt_arr, q_in, d_in, scale=sc, pg=pg
        )
    else:
        aot_lib = _get_classical_aot_lib()
        pot = np.zeros((nd, n_tgt), dtype=np.float64)
        grad = np.zeros((nd, 2, n_tgt), dtype=np.float64) if pg >= 2 else None
        hess = np.zeros((nd, 3, n_tgt), dtype=np.float64) if pg == 3 else None
        if n_src > 0 and n_tgt > 0:
            (tx_t, ty_t), n_tt = _pad_targets_w4(tgt_arr, 2)
            src_den = np.zeros((nd, 3, n_src), dtype=np.float64)
            if q_in is not None:
                src_den[:, 0, :] = q_in
            if d_in is not None:
                src_den[:, 1, :] = d_in[:, 0, :]
                src_den[:, 2, :] = d_in[:, 1, :]
            out_t = np.zeros((nd, 6, n_tt, _P2P_W), dtype=np.float64)
            aot_lib.classical_direct_bh2d_scalar_f64(
                tx_t, ty_t,
                np.ascontiguousarray(src_arr[0], dtype=np.float64),
                np.ascontiguousarray(src_arr[1], dtype=np.float64),
                src_den, sc, out_t,
            )
            flat = out_t.reshape(nd, 6, n_tt * _P2P_W)[:, :, :n_tgt]
            pot[:] = flat[:, 0, :]
            if grad is not None:
                grad[:] = flat[:, 1:3, :]
            if hess is not None:
                hess[:] = flat[:, 3:6, :]
    if squeezed:
        pot = pot[0]
        if grad is not None:
            grad = grad[0]
        if hess is not None:
            hess = hess[0]
    return pot, grad, hess


def biharmonic2d_goursat_direct_eval(
    sources: Any,
    *,
    targets: Any | None = None,
    charge1: Any | None = None,
    charge2: Any | None = None,
    dip1: Any | None = None,
    dip2: Any | None = None,
    dip3: Any | None = None,
    pg: int = 1,
    backend: AdaptiveBackendMode = "auto",
    layout: PointsLayout = "auto",
) -> tuple[np.ndarray, np.ndarray | None, np.ndarray | None]:
    """Direct pairwise 2D Goursat biharmonic (FMM2D ``bhfmm2d`` + Hessian) evaluation."""
    if pg not in (1, 2, 3):
        raise ValueError(f"pg must be 1, 2, or 3, got {pg!r}")
    src_arr, _ = _normalize_points(sources, dim=2, layout=layout, name="sources")
    tgt_arr = (
        src_arr
        if targets is None
        else _normalize_points(targets, dim=2, layout=layout, name="targets")[0]
    )
    n_src, n_tgt = int(src_arr.shape[1]), int(tgt_arr.shape[1])
    c1_in, n1, sq1 = _norm_scalar_field(
        charge1, n_src, is_complex=True, name="charge1"
    )
    c2_in, n2, sq2 = _norm_scalar_field(
        charge2, n_src, is_complex=True, name="charge2"
    )
    d1_in, n3, sq3 = _norm_scalar_field(dip1, n_src, is_complex=True, name="dip1")
    d2_in, n4, sq4 = _norm_scalar_field(dip2, n_src, is_complex=True, name="dip2")
    d3_in, n5, sq5 = _norm_scalar_field(dip3, n_src, is_complex=True, name="dip3")
    nd, squeezed = _check_nd_consistency(
        [
            (c1_in, n1, sq1),
            (c2_in, n2, sq2),
            (d1_in, n3, sq3),
            (d2_in, n4, sq4),
            (d3_in, n5, sq5),
        ]
    )
    resolved = _resolve_backend(backend)
    if resolved == "numpy":
        pot, grad, hess = _direct_bh2d_goursat_numpy(
            src_arr, tgt_arr, c1_in, c2_in, d1_in, d2_in, d3_in, pg=pg
        )
    else:
        aot_lib = _get_classical_aot_lib()
        pot = np.zeros((nd, n_tgt), dtype=np.complex128)
        grad = np.zeros((nd, 3, n_tgt), dtype=np.complex128) if pg >= 2 else None
        hess = np.zeros((nd, 3, n_tgt), dtype=np.complex128) if pg == 3 else None
        if n_src > 0 and n_tgt > 0:
            (tx_t, ty_t), n_tt = _pad_targets_w4(tgt_arr, 2)
            den_r = np.zeros((nd, 5, n_src), dtype=np.float64)
            den_i = np.zeros((nd, 5, n_src), dtype=np.float64)
            for slot, arr in enumerate((c1_in, c2_in, d1_in, d2_in, d3_in)):
                if arr is not None:
                    den_r[:, slot, :] = np.real(arr)
                    den_i[:, slot, :] = np.imag(arr)
            out_r = np.zeros((nd, 7, n_tt, _P2P_W), dtype=np.float64)
            out_i = np.zeros((nd, 7, n_tt, _P2P_W), dtype=np.float64)
            aot_lib.classical_direct_bh2d_goursat_f64(
                tx_t, ty_t,
                np.ascontiguousarray(src_arr[0], dtype=np.float64),
                np.ascontiguousarray(src_arr[1], dtype=np.float64),
                den_r, den_i, out_r, out_i,
            )
            fr = out_r.reshape(nd, 7, n_tt * _P2P_W)[:, :, :n_tgt]
            fi = out_i.reshape(nd, 7, n_tt * _P2P_W)[:, :, :n_tgt]
            pot[:] = fr[:, 0, :] + 1j * fi[:, 0, :]
            if grad is not None:
                grad[:] = fr[:, 1:4, :] + 1j * fi[:, 1:4, :]
            if hess is not None:
                hess[:] = fr[:, 4:7, :] + 1j * fi[:, 4:7, :]
    if squeezed:
        pot = pot[0]
        if grad is not None:
            grad = grad[0]
        if hess is not None:
            hess = hess[0]
    return pot, grad, hess
