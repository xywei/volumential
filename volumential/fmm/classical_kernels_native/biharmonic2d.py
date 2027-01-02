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
from volumential.fmm.classical_kernels_native._lap2d_loopty import (
    _eval_cauchy2d_far_loopty,
)
from volumential.fmm.classical_kernels_native.runtime import (
    _get_classical_aot_lib,
    _get_list1_tile_plan,
    _run_direct_cplx_tile,
    _run_direct_real_tile,
    _run_list1_cplx_tile,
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
from volumential.kernels.greens import direct_scalar_eval_numpy


def _bh2d_scalar_pack(
    y0: np.ndarray, q_soa: np.ndarray | None, d_soa: np.ndarray | None
) -> np.ndarray:
    """Pack 2D scalar biharmonic sources into 4 Laplace charge densities."""
    nd = int(q_soa.shape[0]) if q_soa is not None else int(d_soa.shape[0])  # type: ignore[union-attr]
    y02 = y0[0] * y0[0] + y0[1] * y0[1]
    q_lap = np.zeros((nd, 4, int(y0.shape[1])))
    if q_soa is not None:
        q_lap[:, 0, :] = q_soa
        q_lap[:, 1, :], q_lap[:, 2, :] = q_soa * y0[0], q_soa * y0[1]
        q_lap[:, 3, :] = q_soa * y02
    if d_soa is not None:
        q_lap[:, 1, :] += d_soa[:, 0, :]
        q_lap[:, 2, :] += d_soa[:, 1, :]
        q_lap[:, 3, :] += 2.0 * (d_soa[:, 0, :] * y0[0] + d_soa[:, 1, :] * y0[1])
    return q_lap


def _bh2d_scalar_unpack(
    nd: int, x0: np.ndarray, y0: np.ndarray, d_soa: np.ndarray | None,
    pot: np.ndarray, grad: np.ndarray | None, hess: np.ndarray | None,
    *, sc: float, pg: int,
) -> tuple[np.ndarray, np.ndarray | None, np.ndarray | None]:
    """Reconstruct scalar 2D biharmonic fields from 4 raw Laplace outputs."""
    n_tgt, x02 = int(x0.shape[1]), x0[0] * x0[0] + x0[1] * x0[1]
    lp = pot.reshape(nd, 4, n_tgt)
    pot_s = np.ascontiguousarray(sc * (
        x02 * lp[:, 0, :] - 2.0 * x0[0] * lp[:, 1, :]
        - 2.0 * x0[1] * lp[:, 2, :] + lp[:, 3, :]
    ))
    grad_s = hess_s = None
    if pg >= 2:
        assert grad is not None
        lg = grad.reshape(nd, 4, 2, n_tgt)
        grad_s = np.stack([
            sc * (
                2.0 * x0[a] * lp[:, 0, :] + x02 * lg[:, 0, a, :]
                - 2.0 * lp[:, 1 + a, :] - 2.0 * x0[0] * lg[:, 1, a, :]
                - 2.0 * x0[1] * lg[:, 2, a, :] + lg[:, 3, a, :]
            )
            for a in range(2)
        ], axis=1)
        if pg == 3:
            assert hess is not None
            lh = hess.reshape(nd, 4, 3, n_tgt)
            hess_s = np.stack([
                sc * (
                    (2.0 * lp[:, 0, :] if a == b else 0.0)
                    + 2.0 * x0[a] * lg[:, 0, b, :] + 2.0 * x0[b] * lg[:, 0, a, :]
                    + x02 * lh[:, 0, hi, :]
                    - 2.0 * lg[:, 1 + a, b, :] - 2.0 * lg[:, 1 + b, a, :]
                    - 2.0 * x0[0] * lh[:, 1, hi, :]
                    - 2.0 * x0[1] * lh[:, 2, hi, :] + lh[:, 3, hi, :]
                )
                for hi, (a, b) in enumerate(((0, 0), (0, 1), (1, 1)))
            ], axis=1)
    if d_soa is not None:
        d_sum = np.sum(d_soa, axis=2)
        d_dot_y = np.sum(d_soa[:, 0, :] * y0[0] + d_soa[:, 1, :] * y0[1], axis=1)
        pot_s += sc * (
            -(d_sum[:, 0:1] * x0[0] + d_sum[:, 1:2] * x0[1]) + d_dot_y[:, None]
        )
        if grad_s is not None:
            grad_s -= sc * d_sum[:, :, None]
    return pot_s, grad_s, hess_s


def _add_coincident_dip_grad(
    src: np.ndarray, tgt: np.ndarray, d_soa: np.ndarray,
    grad_s: np.ndarray, sc: float,
) -> None:
    """Exclude coincident self-pair dipole linear term from biharmonic grad."""
    n_tgt = int(tgt.shape[1])
    for i0 in range(0, n_tgt, 128):
        i1 = min(n_tgt, i0 + 128)
        coinc = (
            (tgt[0, i0:i1, None] == src[0, None, :])
            & (tgt[1, i0:i1, None] == src[1, None, :])
        ).astype(np.float64)
        if np.any(coinc):
            for a in range(2):
                grad_s[:, a, i0:i1] += sc * (d_soa[:, a, :] @ coinc.T)


def _direct_bh2d_scalar_numpy(
    src: np.ndarray, tgt: np.ndarray, q: np.ndarray | None,
    dip: np.ndarray | None, *, scale: float, pg: int,
) -> tuple[np.ndarray, np.ndarray | None, np.ndarray | None]:
    """Exact pure-NumPy 2D scalar biharmonic via Laplace decomposition."""
    nd = int(q.shape[0]) if q is not None else int(dip.shape[0])  # type: ignore[union-attr]
    n_src = int(src.shape[1])
    c0 = np.mean(src, axis=1, keepdims=True) if n_src > 0 else np.zeros((2, 1))
    y0, x0 = src - c0, tgt - c0
    q_lap = _bh2d_scalar_pack(y0, q, dip)
    pl, gl, hl = direct_scalar_eval_numpy(
        2, src, tgt, q_lap.reshape(4 * nd, n_src), None,
        kernel="laplace", kappa=0.0, helmholtz_k=0.0, scale=1.0, pg=pg, chunk=256,
    )
    pot, grad, hess = _bh2d_scalar_unpack(
        nd, x0, y0, dip, pl, gl, hl, sc=scale, pg=pg
    )
    if dip is not None and grad is not None:
        _add_coincident_dip_grad(src, tgt, dip, grad, scale)
    return pot, grad, hess


def _goursat_hess_from_wirtinger(
    zz: np.ndarray, zb: np.ndarray, bb: np.ndarray
) -> np.ndarray:
    """Convert Wirtinger ``(u_zz, u_zzb, u_zbzb)`` to ``(u_xx, u_xy, u_yy)``."""
    return np.stack((zz + 2.0 * zb + bb, 1j * (zz - bb), -zz + 2.0 * zb - bb), 1)


def _norm_goursat_fields(
    n_src: int, fields: tuple[Any | None, ...], perm: np.ndarray | None = None
) -> tuple[list[np.ndarray | None], int, bool]:
    """Validate and optionally permute the 5 complex Goursat source densities."""
    names = ("charge1", "charge2", "dip1", "dip2", "dip3")
    normed = [
        _norm_scalar_field(v, n_src, is_complex=True, name=nm)
        for v, nm in zip(fields, names, strict=True)
    ]
    nd, squeezed = _check_nd_consistency(normed)
    arrs = [
        None if a is None else (
            np.ascontiguousarray(a[:, perm]) if perm is not None else a
        )
        for a, _, _ in normed
    ]
    return arrs, nd, squeezed


def _direct_bh2d_goursat_numpy(
    src: np.ndarray, tgt: np.ndarray, arrs: list[np.ndarray | None], *, pg: int
) -> tuple[np.ndarray, np.ndarray | None, np.ndarray | None]:
    """Vectorized pure-NumPy 2D Goursat biharmonic (``bhfmm2d`` + Hessian)."""
    c1, c2, d1, d2, d3 = arrs
    n_tgt, cdt = int(tgt.shape[1]), np.complex128
    nd = next(a.shape[0] for a in arrs if a is not None)
    pot = np.zeros((nd, n_tgt), cdt)
    grad = np.zeros((nd, 3, n_tgt), cdt) if pg >= 2 else None
    hess = np.zeros((nd, 3, n_tgt), cdt) if pg == 3 else None
    for i0 in range(0, n_tgt, 128):
        i1 = min(n_tgt, i0 + 128)
        dx, dy = (
            tgt[0, i0:i1, None] - src[0, None, :],
            tgt[1, i0:i1, None] - src[1, None, :],
        )
        z, r2 = dx + 1j * dy, dx * dx + dy * dy
        mask = r2 > 0.0
        z1 = np.where(mask, 1.0 / np.where(mask, z, 1.0 + 0.0j), 0.0 + 0.0j)
        zb1 = np.conj(z1)
        z2, zb2 = z1 * z1, zb1 * zb1
        z3, zb3, zb4 = z2 * z1, zb2 * zb1, zb2 * zb2
        w_h = [np.zeros((nd, i1 - i0), cdt) for _ in range(3)] if pg == 3 else None
        terms = (
            (c1, np.where(mask, np.log(np.where(mask, r2, 1.0)), 0.0),
             ((0, z1), (2, zb1)), ((0, -z2), (2, -zb2))),
            (c2, z * zb1, ((1, zb1), (2, -z * zb2)),
             ((1, -zb2), (2, 2.0 * z * zb3))),
            (d1, z1, ((0, -z2),), ((0, 2.0 * z3),)),
            (d2, z * zb2, ((1, zb2), (2, -2.0 * z * zb3)),
             ((1, -2.0 * zb3), (2, 6.0 * z * zb4))),
            (d3, zb1, ((2, -zb2),), ((2, 2.0 * zb3),)),
        )
        for src_v, p_k, g_ks, h_ks in terms:
            if src_v is None:
                continue
            pot[:, i0:i1] += src_v @ p_k.T
            if grad is not None:
                for slot, gk in g_ks:
                    grad[:, slot, i0:i1] += src_v @ gk.T
            if w_h is not None:
                for slot, hk in h_ks:
                    w_h[slot] += src_v @ hk.T
        if hess is not None and w_h is not None:
            hess[:, :, i0:i1] = _goursat_hess_from_wirtinger(w_h[0], w_h[1], w_h[2])
    return pot, grad, hess


class AdaptiveBiharmonic2DFMM:
    """Compiled 2D Biharmonic FMM (scalar :math:`r^2\\log r` & Goursat)."""

    def __init__(
        self, sources: Any, targets: Any | None = None, *, tol: float = 1.0e-6,
        normalization: KernelNormalization = "green",
        config: AdaptiveTreeConfig | None = None, layout: PointsLayout = "auto",
        precision_budget: Any | None = None,
    ) -> None:
        self.normalization: KernelNormalization = normalization
        self.scale: float = _INV_8PI if normalization == "green" else 1.0
        self._lap_fmm = AdaptiveClassicalFMM(
            sources, targets, kernel="laplace", tol=tol, normalization="raw",
            config=config, layout=layout, precision_budget=precision_budget,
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
        use_c = self.backend == "c"
        lap_res = self._lap_fmm.evaluate(
            charges=_bh2d_scalar_pack(y0, q_soa, d_soa).reshape(4 * nd, tree.n_src),
            dipoles=None, pg=pg, list3_p2p_threshold=list3_p2p_threshold,
            list4_p2p_threshold=list4_p2p_threshold, skip_list1=use_c,
            _pre_permuted=True,
        )
        pot_soa, grad_soa, hess_soa = _bh2d_scalar_unpack(
            nd, x0, y0, d_soa, lap_res.pot, lap_res.grad, lap_res.hess,
            sc=sc, pg=pg,
        )
        near_s = 0.0
        if use_c:
            tn0 = time.perf_counter()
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
            near_s = time.perf_counter() - tn0
        elif d_soa is not None and grad_soa is not None:
            _add_coincident_dip_grad(tree.src_soa, tree.tgt_soa, d_soa, grad_soa, sc)
        pot_out = _unpermute_opt(pot_soa, tree.tgt_inv_perm, squeezed)
        assert pot_out is not None
        return Biharmonic2DFMMResult(
            pot_out, _unpermute_opt(grad_soa, tree.tgt_inv_perm, squeezed),
            _unpermute_opt(hess_soa, tree.tgt_inv_perm, squeezed),
            _compose_timing(
                tree, self.backend, near_s, time.perf_counter() - t0,
                far=lap_res.timing,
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
        arrs_g, nd, squeezed = _norm_goursat_fields(
            tree.n_src, (charge1, charge2, dip1, dip2, dip3), perm=tree.src_perm
        )
        c1_s, c2_s, d1_s, d2_s, d3_s = arrs_g
        if self.backend == "numpy":
            pot_soa, grad_soa, hess_soa = _direct_bh2d_goursat_numpy(
                tree.src_soa, tree.tgt_soa, arrs_g, pg=pg
            )
            dt_s = time.perf_counter() - t0
            pot_out = _unpermute_opt(pot_soa, tree.tgt_inv_perm, squeezed)
            assert pot_out is not None
            return Biharmonic2DFMMResult(
                pot_out, _unpermute_opt(grad_soa, tree.tgt_inv_perm, squeezed),
                _unpermute_opt(hess_soa, tree.tgt_inv_perm, squeezed),
                _compose_timing(tree, self.backend, dt_s, dt_s),
            )

        c0, cdt = tree.root_center, np.complex128
        zs0 = (tree.src_soa[0] - c0[0]) + 1j * (tree.src_soa[1] - c0[1])
        zt0 = (tree.tgt_soa[0] - c0[0]) + 1j * (tree.tgt_soa[1] - c0[1])
        pot_soa = np.zeros((nd, tree.n_tgt), cdt)
        grad_soa = np.zeros((nd, 3, tree.n_tgt), cdt) if pg >= 2 else None
        zz_s, zb_s, bb_s = (
            np.zeros((nd, tree.n_tgt), cdt) if pg == 3 else None for _ in range(3)
        )
        order = _select_order_classical(
            2, "laplace", self.tol, has_dipoles=True, pg=pg
        )
        st = [0.0] * 7
        if c1_s is not None:
            lres = self._lap_fmm.evaluate(
                charges=np.ascontiguousarray(
                    np.concatenate([2.0 * np.real(c1_s), 2.0 * np.imag(c1_s)])
                ),
                dipoles=None, pg=pg, list3_p2p_threshold=list3_p2p_threshold,
                list4_p2p_threshold=list4_p2p_threshold, skip_list1=True,
                _pre_permuted=True,
            )
            lt = lres.timing
            st = [
                a + b for a, b in zip(
                    st, (lt.p2m_s, lt.m2m_s, lt.m2l_s, lt.list3_s, lt.list4_s,
                         lt.l2l_s, lt.l2p_s), strict=True,
                )
            ]
            pot_soa += lres.pot[:nd] + 1j * lres.pot[nd:]
            if grad_soa is not None:
                assert lres.grad is not None
                gx = lres.grad[:nd, 0, :] + 1j * lres.grad[nd:, 0, :]
                gy = lres.grad[:nd, 1, :] + 1j * lres.grad[nd:, 1, :]
                grad_soa[:, 0, :] += 0.5 * (gx - 1j * gy)
                grad_soa[:, 2, :] += 0.5 * (gx + 1j * gy)
            if zz_s is not None and bb_s is not None:
                assert lres.hess is not None
                hxx = lres.hess[:nd, 0, :] + 1j * lres.hess[nd:, 0, :]
                hxy = lres.hess[:nd, 1, :] + 1j * lres.hess[nd:, 1, :]
                zz_s += 0.5 * (hxx - 1j * hxy)
                bb_s += 0.5 * (hxx + 1j * hxy)

        if any(x is not None for x in (c2_s, d1_s, d2_s, d3_s)):
            a_c, b_c = (np.zeros((nd, 3, tree.n_src), cdt) for _ in range(2))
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
            f0_f, f1_f, f2_f, tc = _eval_cauchy2d_far_loopty(
                tree, a_c.reshape(3 * nd, tree.n_src),
                b_c.reshape(3 * nd, tree.n_src), order=order, pg=pg,
            )
            st = [a + b for a, b in zip(st, tc, strict=True)]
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
                f1 is not None and f2 is not None
                and zz_s is not None and zb_s is not None and bb_s is not None
            ):
                zz_s += f2[:, 0, :]
                zb_s += np.conj(f1[:, 1, :])
                bb_s += zt0[None, :] * np.conj(f2[:, 1, :]) + np.conj(f2[:, 2, :])

        hess_soa = (
            _goursat_hess_from_wirtinger(zz_s, zb_s, bb_s)
            if (zz_s is not None and zb_s is not None and bb_s is not None)
            else None
        )
        tn0 = time.perf_counter()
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
    arrs, nd, squeezed = _norm_goursat_fields(
        int(src_arr.shape[1]), (charge1, charge2, dip1, dip2, dip3)
    )
    if _resolve_backend(backend) == "numpy":
        pot, grad, hess = _direct_bh2d_goursat_numpy(src_arr, tgt_arr, arrs, pg=pg)
    else:
        er = [(s, np.real(a)) for s, a in enumerate(arrs) if a is not None]
        ei = [(s, np.imag(a)) for s, a in enumerate(arrs) if a is not None]
        fr, fi = _run_direct_cplx_tile(
            _get_classical_aot_lib().classical_direct_bh2d_goursat_f64, 2,
            src_arr, tgt_arr, nd, 5, 7, er, ei,
        )
        c = lambda s: np.ascontiguousarray(fr[:, s, :] + 1j * fi[:, s, :])  # noqa: E731
        pot = c(0)
        grad = c(slice(1, 4)) if pg >= 2 else None
        hess = c(slice(4, 7)) if pg == 3 else None
    return _squeeze_tuple((pot, grad, hess), squeezed)
