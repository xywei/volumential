# SPDX-License-Identifier: MIT
"""Pillar 4b: 2D scalar and Goursat biharmonic FMM (bhfmm2d parity)."""

from __future__ import annotations

import time
from typing import Any, Literal

import numpy as np

from volumential.fmm.adaptive_native_fmm import (
    AdaptiveBackendMode,
    AdaptiveTree,
    AdaptiveTreeConfig,
    KernelNormalization,
    PointsLayout,
    _normalize_densities,
    _resolve_backend,
)
from volumential.fmm.adaptive_native_fmm._numpy_eval import _eval_cauchy2d_far_np
from volumential.fmm.classical_kernels_native._lap2d_loopty import (
    _eval_cauchy2d_far_loopty,
)
from volumential.fmm.classical_kernels_native.runtime import (
    _get_classical_aot_lib,
    _get_list1_tile_plan,
    _run_direct_cplx_tile,
    _run_direct_real_tile,
    _run_list1_cplx_tile,
    _run_list1_pairs_np,
    _run_list1_real_tile,
    _scalar_entries,
)
from volumential.fmm.classical_kernels_native.scalar_fmm import (
    AdaptiveClassicalFMM,
)
from volumential.fmm.classical_kernels_native.types import (
    _INV_8PI,
    Biharmonic2DFMMResult,
    _check_nd_consistency,
    _compose_timing,
    _norm_scalar_field,
    _norm_src_tgt,
    _select_order_classical,
    _squeeze_tuple,
    _unpermute_opt,
)


def _direct_bh2d_scalar_numpy(
    src: np.ndarray, tgt: np.ndarray, q: np.ndarray | None,
    dip: np.ndarray | None, *, scale: float, pg: int,
    include_dip_lin: bool = True,
) -> tuple[np.ndarray, np.ndarray | None, np.ndarray | None]:
    """Vectorized pure-NumPy 2D scalar biharmonic direct summation."""
    n_tgt = int(tgt.shape[1])
    nd = int(q.shape[0]) if q is not None else int(dip.shape[0])  # type: ignore[union-attr]
    pot = np.zeros((nd, n_tgt))
    grad = np.zeros((nd, 2, n_tgt)) if pg >= 2 else None
    hess = np.zeros((nd, 3, n_tgt)) if pg == 3 else None
    dip_c = 1.0 if include_dip_lin else 0.0
    for i0 in range(0, n_tgt, 128):
        i1 = min(n_tgt, i0 + 128)
        dx = tgt[0, i0:i1, None] - src[0, None, :]
        dy = tgt[1, i0:i1, None] - src[1, None, :]
        r2 = dx * dx + dy * dy
        mask = r2 > 0.0
        sr2 = np.where(mask, r2, 1.0)
        lr = np.where(mask, 0.5 * np.log(sr2), 0.0)
        ir2 = np.where(mask, 1.0 / sr2, 0.0)
        a1 = np.where(mask, 2.0 * lr + 1.0, 0.0)
        a1_d = np.where(mask, 2.0 * lr + dip_c, 0.0)
        a2, a3, dl = 2.0 * ir2, -4.0 * ir2 * ir2, (dx, dy)
        if q is not None:
            pot[:, i0:i1] += scale * (q @ np.where(mask, r2 * lr, 0.0).T)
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
                    grad[:, a, i0:i1] += scale * sum(
                        -dip[:, b, :]
                        @ ((a1_d if a == b else 0.0) + a2 * dl[a] * dl[b]).T
                        for b in range(2)
                    )
                if not include_dip_lin:
                    coinc = (~mask).astype(np.float64)
                    grad[:, 0, i0:i1] += scale * (dip[:, 0, :] @ coinc.T)
                    grad[:, 1, i0:i1] += scale * (dip[:, 1, :] @ coinc.T)
            if hess is not None:
                for hi, (a, b) in enumerate(((0, 0), (0, 1), (1, 1))):
                    hess[:, hi, i0:i1] += scale * sum(
                        -dip[:, c, :]
                        @ (
                            a2 * (
                                (dl[c] if a == b else 0.0)
                                + (dl[b] if a == c else 0.0)
                                + (dl[a] if b == c else 0.0)
                            )
                            + a3 * dl[a] * dl[b] * dl[c]
                        ).T
                        for c in range(2)
                    )
    return pot, grad, hess


def _direct_bh2d_goursat_numpy(
    src: np.ndarray, tgt: np.ndarray, c1: np.ndarray | None,
    c2: np.ndarray | None, d1: np.ndarray | None, d2: np.ndarray | None,
    d3: np.ndarray | None, *, pg: int,
) -> tuple[np.ndarray, np.ndarray | None, np.ndarray | None]:
    """Vectorized pure-NumPy 2D Goursat biharmonic (``bhfmm2d`` + Hessian)."""
    n_tgt = int(tgt.shape[1])
    nd = next(a.shape[0] for a in (c1, c2, d1, d2, d3) if a is not None)
    cdt = np.complex128
    pot = np.zeros((nd, n_tgt), dtype=cdt)
    grad = np.zeros((nd, 3, n_tgt), dtype=cdt) if pg >= 2 else None
    hess = np.zeros((nd, 3, n_tgt), dtype=cdt) if pg == 3 else None
    for i0 in range(0, n_tgt, 128):
        i1 = min(n_tgt, i0 + 128)
        dx = tgt[0, i0:i1, None] - src[0, None, :]
        dy = tgt[1, i0:i1, None] - src[1, None, :]
        z, r2 = dx + 1j * dy, dx * dx + dy * dy
        mask = r2 > 0.0
        z1 = np.where(mask, 1.0 / np.where(mask, z, 1.0 + 0.0j), 0.0 + 0.0j)
        zb1 = np.conj(z1)
        z2, zb2 = z1 * z1, zb1 * zb1
        z3, zb3, zb4 = z2 * z1, zb2 * zb1, zb2 * zb2
        zz, zb, bb = (
            np.zeros((nd, i1 - i0), dtype=cdt) if pg == 3 else None
            for _ in range(3)
        )
        if c1 is not None:
            pot[:, i0:i1] += c1 @ np.where(
                mask, np.log(np.where(mask, r2, 1.0)), 0.0
            ).T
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
    """Compiled 2D Biharmonic FMM (scalar :math:`r^2\\log r` & Goursat)."""

    def __init__(
        self, sources: Any, targets: Any | None = None, *, tol: float = 1.0e-6,
        normalization: KernelNormalization = "green",
        config: AdaptiveTreeConfig | None = None, layout: PointsLayout = "auto",
    ) -> None:
        self.normalization: KernelNormalization = normalization
        self.scale: float = _INV_8PI if normalization == "green" else 1.0
        self._lap_fmm = AdaptiveClassicalFMM(
            sources, targets, kernel="laplace", tol=tol, normalization="raw",
            config=config, layout=layout,
        )
        if self._lap_fmm.dim != 2:
            raise ValueError(
                "AdaptiveBiharmonic2DFMM requires 2D points, "
                f"got dim={self._lap_fmm.dim}"
            )
        self.tree: AdaptiveTree = self._lap_fmm.tree
        self.tol: float = self._lap_fmm.tol
        self.backend: Literal["c", "numpy"] = self._lap_fmm.backend

    def evaluate(
        self, charges: Any | None = None, dipoles: Any | None = None, *,
        pg: int = 1, list3_p2p_threshold: int | None = None,
        list4_p2p_threshold: int | None = None,
    ) -> Biharmonic2DFMMResult:
        """Evaluate scalar 2D biharmonic (:math:`r^2\\log r` + dipoles)."""
        if pg not in (1, 2, 3):
            raise ValueError(f"pg must be 1, 2, or 3, got {pg!r}")
        t0, tree, sc = time.perf_counter(), self.tree, self.scale
        q_in, d_in, nd, squeezed = _normalize_densities(
            2, tree.n_src, charges, dipoles, is_complex=False
        )
        q_soa = (
            None if q_in is None else np.ascontiguousarray(q_in[:, tree.src_perm])
        )
        d_soa = (
            None if d_in is None else np.ascontiguousarray(d_in[:, :, tree.src_perm])
        )
        y0 = tree.src_soa - tree.root_center[:, None]
        x0 = tree.tgt_soa - tree.root_center[:, None]
        y02, x02 = y0[0] * y0[0] + y0[1] * y0[1], x0[0] * x0[0] + x0[1] * x0[1]

        q_lap = np.zeros((nd, 4, tree.n_src))
        if q_soa is not None:
            q_lap[:, 0, :] = q_soa
            q_lap[:, 1, :], q_lap[:, 2, :] = (
                q_soa * y0[0][None, :], q_soa * y0[1][None, :]
            )
            q_lap[:, 3, :] = q_soa * y02[None, :]
        if d_soa is not None:
            q_lap[:, 1, :] += d_soa[:, 0, :]
            q_lap[:, 2, :] += d_soa[:, 1, :]
            q_lap[:, 3, :] += 2.0 * (
                d_soa[:, 0, :] * y0[0][None, :] + d_soa[:, 1, :] * y0[1][None, :]
            )

        lap_res = self._lap_fmm.evaluate(
            charges=q_lap.reshape(4 * nd, tree.n_src), dipoles=None, pg=pg,
            list3_p2p_threshold=list3_p2p_threshold,
            list4_p2p_threshold=list4_p2p_threshold, skip_list1=True,
            _pre_permuted=True,
        )
        lp = lap_res.pot.reshape(nd, 4, tree.n_tgt)
        pot_soa = np.ascontiguousarray(
            sc * (
                x02[None, :] * lp[:, 0, :]
                - 2.0 * x0[0][None, :] * lp[:, 1, :]
                - 2.0 * x0[1][None, :] * lp[:, 2, :]
                + lp[:, 3, :]
            )
        )
        grad_soa = hess_soa = None
        if pg >= 2:
            assert lap_res.grad is not None
            lg = lap_res.grad.reshape(nd, 4, 2, tree.n_tgt)
            grad_soa = np.stack([
                sc * (
                    2.0 * x0[a][None, :] * lp[:, 0, :]
                    + x02[None, :] * lg[:, 0, a, :]
                    - 2.0 * lp[:, 1 + a, :]
                    - 2.0 * x0[0][None, :] * lg[:, 1, a, :]
                    - 2.0 * x0[1][None, :] * lg[:, 2, a, :]
                    + lg[:, 3, a, :]
                )
                for a in range(2)
            ], axis=1)
            if pg == 3:
                assert lap_res.hess is not None
                lh = lap_res.hess.reshape(nd, 4, 3, tree.n_tgt)
                hess_soa = np.stack([
                    sc * (
                        (2.0 * lp[:, 0, :] if a == b else 0.0)
                        + 2.0 * x0[a][None, :] * lg[:, 0, b, :]
                        + 2.0 * x0[b][None, :] * lg[:, 0, a, :]
                        + x02[None, :] * lh[:, 0, hi, :]
                        - 2.0 * lg[:, 1 + a, b, :] - 2.0 * lg[:, 1 + b, a, :]
                        - 2.0 * x0[0][None, :] * lh[:, 1, hi, :]
                        - 2.0 * x0[1][None, :] * lh[:, 2, hi, :]
                        + lh[:, 3, hi, :]
                    )
                    for hi, (a, b) in enumerate(((0, 0), (0, 1), (1, 1)))
                ], axis=1)
        if d_soa is not None:
            d_sum = np.sum(d_soa, axis=2)
            d_dot_y = np.sum(
                d_soa[:, 0, :] * y0[0][None, :] + d_soa[:, 1, :] * y0[1][None, :],
                axis=1,
            )
            pot_soa += sc * (
                -(d_sum[:, 0:1] * x0[0][None, :] + d_sum[:, 1:2] * x0[1][None, :])
                + d_dot_y[:, None]
            )
            if grad_soa is not None:
                grad_soa -= sc * d_sum[:, :, None]

        tn0 = time.perf_counter()
        if self.backend == "c":
            flat = _run_list1_real_tile(
                _get_list1_tile_plan(tree), "list1_bh2d_scalar", nd, 3, 6,
                _scalar_entries(q_soa, d_soa, 2),
                spec_kw={
                    "has_chg": True, "has_dip": True, "pg": 3,
                    "include_dip_lin": False,
                },
                call_kw={"scale": sc},
            )
            if flat is not None:
                pot_soa += flat[:, 0, :]
                if grad_soa is not None:
                    grad_soa += flat[:, 1:3, :]
                if hess_soa is not None:
                    hess_soa += flat[:, 3:6, :]
        else:
            def _accum(t0_b: int, t1_b: int, s0: int, s1: int) -> None:
                pb, gb, hb = _direct_bh2d_scalar_numpy(
                    tree.src_soa[:, s0:s1], tree.tgt_soa[:, t0_b:t1_b],
                    None if q_soa is None else q_soa[:, s0:s1],
                    None if d_soa is None else d_soa[:, :, s0:s1],
                    scale=sc, pg=pg, include_dip_lin=False,
                )
                pot_soa[:, t0_b:t1_b] += pb
                if grad_soa is not None and gb is not None:
                    grad_soa[:, :, t0_b:t1_b] += gb
                if hess_soa is not None and hb is not None:
                    hess_soa[:, :, t0_b:t1_b] += hb

            _run_list1_pairs_np(tree, _accum)
        pot_out = _unpermute_opt(pot_soa, tree.tgt_inv_perm, squeezed)
        assert pot_out is not None
        return Biharmonic2DFMMResult(
            pot_out, _unpermute_opt(grad_soa, tree.tgt_inv_perm, squeezed),
            _unpermute_opt(hess_soa, tree.tgt_inv_perm, squeezed),
            _compose_timing(
                tree, self.backend, time.perf_counter() - tn0,
                time.perf_counter() - t0, far=lap_res.timing,
            ),
        )

    def evaluate_goursat(
        self, charge1: Any | None = None, charge2: Any | None = None,
        dip1: Any | None = None, dip2: Any | None = None, dip3: Any | None = None,
        *, pg: int = 1, list3_p2p_threshold: int | None = None,
        list4_p2p_threshold: int | None = None,
    ) -> Biharmonic2DFMMResult:
        """Evaluate FMM2D ``bhfmm2d`` Goursat biharmonic potential/grad/Hessian."""
        if pg not in (1, 2, 3):
            raise ValueError(f"pg must be 1, 2, or 3, got {pg!r}")
        t0, tree = time.perf_counter(), self.tree
        normed = [
            _norm_scalar_field(v, tree.n_src, is_complex=True, name=nm)
            for v, nm in zip(
                (charge1, charge2, dip1, dip2, dip3),
                ("charge1", "charge2", "dip1", "dip2", "dip3"),
                strict=True,
            )
        ]
        nd, squeezed = _check_nd_consistency(normed)
        c1_s, c2_s, d1_s, d2_s, d3_s = [
            None if a is None else np.ascontiguousarray(a[:, tree.src_perm])
            for a, _, _ in normed
        ]
        c0 = tree.root_center
        zs0 = (tree.src_soa[0] - c0[0]) + 1j * (tree.src_soa[1] - c0[1])
        zt0 = (tree.tgt_soa[0] - c0[0]) + 1j * (tree.tgt_soa[1] - c0[1])
        cdt = np.complex128
        pot_soa = np.zeros((nd, tree.n_tgt), dtype=cdt)
        grad_soa = np.zeros((nd, 3, tree.n_tgt), dtype=cdt) if pg >= 2 else None
        zz_soa, zb_soa, bb_soa = (
            np.zeros((nd, tree.n_tgt), dtype=cdt) if pg == 3 else None
            for _ in range(3)
        )
        order = _select_order_classical(
            2, "laplace", self.tol, has_dipoles=True, pg=pg
        )
        st = [0.0] * 7

        if c1_s is not None:
            lres = self._lap_fmm.evaluate(
                charges=np.ascontiguousarray(
                    np.concatenate(
                        [2.0 * np.real(c1_s), 2.0 * np.imag(c1_s)], axis=0
                    )
                ),
                dipoles=None, pg=pg, list3_p2p_threshold=list3_p2p_threshold,
                list4_p2p_threshold=list4_p2p_threshold, skip_list1=True,
                _pre_permuted=True,
            )
            lt = lres.timing
            st = [
                a + b for a, b in zip(
                    st,
                    (
                        lt.p2m_s, lt.m2m_s, lt.m2l_s, lt.list3_s,
                        lt.list4_s, lt.l2l_s, lt.l2p_s,
                    ),
                    strict=True,
                )
            ]
            pot_soa += lres.pot[:nd] + 1j * lres.pot[nd:]
            if grad_soa is not None:
                assert lres.grad is not None
                gx = lres.grad[:nd, 0, :] + 1j * lres.grad[nd:, 0, :]
                gy = lres.grad[:nd, 1, :] + 1j * lres.grad[nd:, 1, :]
                grad_soa[:, 0, :] += 0.5 * (gx - 1j * gy)
                grad_soa[:, 2, :] += 0.5 * (gx + 1j * gy)
            if pg == 3 and zz_soa is not None and bb_soa is not None:
                assert lres.hess is not None
                hxx = lres.hess[:nd, 0, :] + 1j * lres.hess[nd:, 0, :]
                hxy = lres.hess[:nd, 1, :] + 1j * lres.hess[nd:, 1, :]
                zz_soa += 0.5 * (hxx - 1j * hxy)
                bb_soa += 0.5 * (hxx + 1j * hxy)

        if any(x is not None for x in (c2_s, d1_s, d2_s, d3_s)):
            a_c, b_c = (np.zeros((nd, 3, tree.n_src), dtype=cdt) for _ in range(2))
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
            if self.backend == "c":
                f0_f, f1_f, f2_f, tc = _eval_cauchy2d_far_loopty(
                    tree, a_flat, b_flat, order=order, pg=pg
                )
                st = [a + b for a, b in zip(st, tc, strict=True)]
            else:
                f0_f, f1_f, f2_f, tm = _eval_cauchy2d_far_np(
                    tree, a_flat if np.any(a_flat != 0.0) else None,
                    b_flat if np.any(b_flat != 0.0) else None, order=order, pg=pg,
                )
                ks = (
                    "p2m_s", "m2m_s", "m2l_s", "list3_s", "list4_s", "l2l_s", "l2p_s"
                )
                st = [a + tm[k_s] for a, k_s in zip(st, ks, strict=True)]
            f0 = f0_f.reshape(nd, 3, tree.n_tgt)
            f1 = None if f1_f is None else f1_f.reshape(nd, 3, tree.n_tgt)
            f2 = None if f2_f is None else f2_f.reshape(nd, 3, tree.n_tgt)
            a1 = np.conj(f0[:, 1, :])
            pot_soa += f0[:, 0, :] + zt0[None, :] * a1 + np.conj(f0[:, 2, :])
            if grad_soa is not None and f1 is not None:
                grad_soa[:, 0, :] += f1[:, 0, :]
                grad_soa[:, 1, :] += a1
                grad_soa[:, 2, :] += (
                    zt0[None, :] * np.conj(f1[:, 1, :]) + np.conj(f1[:, 2, :])
                )
            if (
                pg == 3 and f1 is not None and f2 is not None
                and zz_soa is not None and zb_soa is not None and bb_soa is not None
            ):
                zz_soa += f2[:, 0, :]
                zb_soa += np.conj(f1[:, 1, :])
                bb_soa += zt0[None, :] * np.conj(f2[:, 1, :]) + np.conj(f2[:, 2, :])

        hess_soa = (
            np.stack(
                (
                    zz_soa + 2.0 * zb_soa + bb_soa,
                    1j * (zz_soa - bb_soa),
                    -zz_soa + 2.0 * zb_soa - bb_soa,
                ),
                axis=1,
            )
            if (
                pg == 3 and zz_soa is not None
                and zb_soa is not None and bb_soa is not None
            )
            else None
        )
        tn0 = time.perf_counter()
        if self.backend == "c":
            arrs_g = (c1_s, c2_s, d1_s, d2_s, d3_s)
            er = [(s, np.real(a)) for s, a in enumerate(arrs_g) if a is not None]
            ei = [(s, np.imag(a)) for s, a in enumerate(arrs_g) if a is not None]
            res = _run_list1_cplx_tile(
                _get_list1_tile_plan(tree), "list1_bh2d_goursat", nd, 5, 7, er, ei,
                spec_kw={"pg": 3}, call_kw={},
            )
            if res is not None:
                fr, fi = res
                pot_soa += fr[:, 0, :] + 1j * fi[:, 0, :]
                if grad_soa is not None:
                    grad_soa += fr[:, 1:4, :] + 1j * fi[:, 1:4, :]
                if hess_soa is not None:
                    hess_soa += fr[:, 4:7, :] + 1j * fi[:, 4:7, :]
        else:
            def _accum_g(t0_b: int, t1_b: int, s0: int, s1: int) -> None:
                pb, gb, hb = _direct_bh2d_goursat_numpy(
                    tree.src_soa[:, s0:s1], tree.tgt_soa[:, t0_b:t1_b],
                    None if c1_s is None else c1_s[:, s0:s1],
                    None if c2_s is None else c2_s[:, s0:s1],
                    None if d1_s is None else d1_s[:, s0:s1],
                    None if d2_s is None else d2_s[:, s0:s1],
                    None if d3_s is None else d3_s[:, s0:s1], pg=pg,
                )
                pot_soa[:, t0_b:t1_b] += pb
                if grad_soa is not None and gb is not None:
                    grad_soa[:, :, t0_b:t1_b] += gb
                if hess_soa is not None and hb is not None:
                    hess_soa[:, :, t0_b:t1_b] += hb

            _run_list1_pairs_np(tree, _accum_g)
        pot_out = _unpermute_opt(pot_soa, tree.tgt_inv_perm, squeezed)
        assert pot_out is not None
        return Biharmonic2DFMMResult(
            pot_out, _unpermute_opt(grad_soa, tree.tgt_inv_perm, squeezed),
            _unpermute_opt(hess_soa, tree.tgt_inv_perm, squeezed),
            _compose_timing(
                tree, self.backend, time.perf_counter() - tn0,
                time.perf_counter() - t0, stages=tuple(st), order=order,
            ),
        )


def biharmonic2d_direct_eval(
    sources: Any, *, targets: Any | None = None, charges: Any | None = None,
    dipoles: Any | None = None, pg: int = 1,
    normalization: KernelNormalization = "green",
    backend: AdaptiveBackendMode = "auto", layout: PointsLayout = "auto",
) -> tuple[np.ndarray, np.ndarray | None, np.ndarray | None]:
    """Direct pairwise scalar 2D biharmonic (:math:`r^2\\log r` + dipoles)."""
    if pg not in (1, 2, 3):
        raise ValueError(f"pg must be 1, 2, or 3, got {pg!r}")
    src_arr, tgt_arr, _ = _norm_src_tgt(sources, targets, dim=2, layout=layout)
    q_in, d_in, nd, squeezed = _normalize_densities(
        2, int(src_arr.shape[1]), charges, dipoles, is_complex=False
    )
    sc = _INV_8PI if normalization == "green" else 1.0
    if _resolve_backend(backend) == "numpy":
        pot, grad, hess = _direct_bh2d_scalar_numpy(
            src_arr, tgt_arr, q_in, d_in, scale=sc, pg=pg
        )
    else:
        flat = _run_direct_real_tile(
            _get_classical_aot_lib().classical_direct_bh2d_scalar_f64, 2,
            src_arr, tgt_arr, nd, 3, 6, _scalar_entries(q_in, d_in, 2), sc,
        )
        pot = np.ascontiguousarray(flat[:, 0, :])
        grad = np.ascontiguousarray(flat[:, 1:3, :]) if pg >= 2 else None
        hess = np.ascontiguousarray(flat[:, 3:6, :]) if pg == 3 else None
    return _squeeze_tuple((pot, grad, hess), squeezed)


def biharmonic2d_goursat_direct_eval(
    sources: Any, *, targets: Any | None = None, charge1: Any | None = None,
    charge2: Any | None = None, dip1: Any | None = None, dip2: Any | None = None,
    dip3: Any | None = None, pg: int = 1, backend: AdaptiveBackendMode = "auto",
    layout: PointsLayout = "auto",
) -> tuple[np.ndarray, np.ndarray | None, np.ndarray | None]:
    """Direct pairwise 2D Goursat biharmonic (``bhfmm2d`` + Hessian)."""
    if pg not in (1, 2, 3):
        raise ValueError(f"pg must be 1, 2, or 3, got {pg!r}")
    src_arr, tgt_arr, _ = _norm_src_tgt(sources, targets, dim=2, layout=layout)
    normed = [
        _norm_scalar_field(v, int(src_arr.shape[1]), is_complex=True, name=nm)
        for v, nm in zip(
            (charge1, charge2, dip1, dip2, dip3),
            ("charge1", "charge2", "dip1", "dip2", "dip3"),
            strict=True,
        )
    ]
    nd, squeezed = _check_nd_consistency(normed)
    arrs = [a for a, _, _ in normed]
    if _resolve_backend(backend) == "numpy":
        pot, grad, hess = _direct_bh2d_goursat_numpy(
            src_arr, tgt_arr, arrs[0], arrs[1], arrs[2], arrs[3], arrs[4], pg=pg
        )
    else:
        er = [(s, np.real(a)) for s, a in enumerate(arrs) if a is not None]
        ei = [(s, np.imag(a)) for s, a in enumerate(arrs) if a is not None]
        fr, fi = _run_direct_cplx_tile(
            _get_classical_aot_lib().classical_direct_bh2d_goursat_f64, 2,
            src_arr, tgt_arr, nd, 5, 7, er, ei,
        )
        pot = np.ascontiguousarray(fr[:, 0, :] + 1j * fi[:, 0, :])
        grad = (
            np.ascontiguousarray(fr[:, 1:4, :] + 1j * fi[:, 1:4, :])
            if pg >= 2
            else None
        )
        hess = (
            np.ascontiguousarray(fr[:, 4:7, :] + 1j * fi[:, 4:7, :])
            if pg == 3
            else None
        )
    return _squeeze_tuple((pot, grad, hess), squeezed)
