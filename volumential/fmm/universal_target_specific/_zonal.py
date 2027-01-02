# SPDX-License-Identifier: MIT
"""Automatic formula-free 1D meridian zonal extractor and radial tables."""

from __future__ import annotations

import math
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

import numpy as np
from numpy.polynomial.legendre import legvander

from volumential.fmm._bie_common.dispatch import as_f64, as_i32
from volumential.fmm._bie_common.quadrature import cached_leggauss
from volumential.fmm._bie_common.solvers import svd_truncate_matrix
from volumential.fmm._universal_ts_kernels import (
    load_universal_ts_aot_helpers as _load_uts_aot_helpers,
)
from volumential.fmm.universal_target_specific._backend import (
    _normalize_batched_inputs,
)
from volumential.fmm.universal_target_specific._specs import UniversalPDESpec
from volumential.kernels.special_functions import (
    cheb_diff_matrix as _cheb_diff_matrix,
    cheb_nodes_and_transform as _cheb_nodes_and_transform,
    eval_cheb_vander as _eval_cheb_vander,
)


def _choose_meridian_quadrature(order: int, r_max: float, r_min_src: float) -> int:
    """Select Gauss--Legendre meridian quadrature order for machine precision."""
    ratio = r_min_src / max(r_max, 1e-12)
    if ratio > 1.05:
        n_est = math.ceil(26.0 / math.log(ratio)) + 16
        return int(max(2 * order + 32, min(256, n_est)))
    return int(max(2 * order + 48, 128))


def _meridian_leg_proj(nq: int, order: int) -> tuple[np.ndarray, np.ndarray]:
    """Return ``(t_gl, m_leg)`` where ``m_leg`` has shape ``(p + 1, nq)``."""
    t_gl, w_gl = cached_leggauss(nq)
    sc = 0.5 * (2.0 * np.arange(order + 1, dtype=np.float64) + 1.0)
    return t_gl, (sc[:, None] * legvander(t_gl, order).T) * w_gl[None, :]


def _tensor_invariants_from_k(
    k_mat: np.ndarray, t_gl: np.ndarray, s_gl: np.ndarray
) -> np.ndarray:
    """Extract the 5 O(3)-equivariant invariants from ``k_mat`` on the meridian."""
    a0 = k_mat[..., 1, 1]
    a2 = (k_mat[..., 0, 0] - a0) / (s_gl * s_gl)
    a4, a3 = k_mat[..., 0, 2] / s_gl - t_gl * a2, k_mat[..., 2, 0] / s_gl - t_gl * a2
    a1 = k_mat[..., 2, 2] - a0 - (t_gl * t_gl) * a2 - t_gl * (a3 + a4)
    return np.stack([a0, a1, a2, a3, a4], axis=0)


def _adaptive_split_panels(
    ra0: float, rb0: float,
    eval_fn: Callable[[float, float], tuple[np.ndarray, Any]],
    tol: float, max_panels: int,
) -> tuple[np.ndarray, list[np.ndarray], list[Any]]:
    """Adaptively split ``[ra0, rb0]`` until trailing Chebyshev tail <= ``tol``."""
    queue: list[tuple[float, float]] = [(ra0, rb0)]
    edges: list[tuple[float, float]] = []
    coeffs: list[np.ndarray] = []
    extras: list[Any] = []
    while queue:
        ra, rb = queue.pop(0)
        cm, ex = eval_fn(ra, rb)
        peak = float(np.max(np.abs(cm))) + 1e-300
        tail = float(np.max(np.abs(cm[..., -2:]))) / peak
        if tail > tol and len(edges) + len(queue) + 2 <= max_panels:
            rm = 0.5 * (ra + rb)
            queue[0:0] = [(ra, rm), (rm, rb)]
        else:
            edges.append((ra, rb))
            coeffs.append(cm)
            extras.append(ex)
    return as_f64(edges), coeffs, extras


@dataclass(frozen=True)
class ScalarZonalTable:
    """Compressed piecewise-Chebyshev zonal table for a scalar radial kernel."""

    order: int
    r_max: float
    r_min_src: float
    r_max_src: float
    panel_edges: np.ndarray
    coeffs: np.ndarray
    dcoeffs_dr: np.ndarray
    svd_ranks: np.ndarray
    svd_u: np.ndarray
    svd_v: np.ndarray
    svd_dv: np.ndarray
    meridian_quad_order: int

    @property
    def n_panels(self) -> int:
        """Number of radial panels covering ``[R_min, R_max]``."""
        return int(self.panel_edges.shape[0])

    @property
    def max_svd_rank(self) -> int:
        """Maximum separable radial SVD rank across all modes :math:`\\ell`."""
        return int(self.svd_u.shape[1])


@dataclass(frozen=True)
class VectorZonalTable:
    """Compressed 5-invariant Chebyshev zonal table for a 3x3 isotropic kernel."""

    order: int
    r_max: float
    r_min_src: float
    r_max_src: float
    panel_edges: np.ndarray
    coeffs: np.ndarray
    meridian_quad_order: int


def _prep_zonal_grid(
    order: int, r_max: float, r_min_src: float, r_max_src: float,
    n_r: int | None, d_r_src: int, *, validate: bool = False,
) -> tuple[Any, ...]:
    """Build shared meridian Legendre + radial Chebyshev grids for zonal tables."""
    p, rm, ra0, rb0 = int(order), float(r_max), float(r_min_src), float(r_max_src)
    if validate:
        if p < 0 or p > 60:
            raise ValueError(f"order must lie in [0, 60], got {p}")
        if rm <= 0.0 or ra0 <= 0.0 or rb0 <= ra0:
            raise ValueError(f"Invalid radial domain: {(rm, ra0, rb0)}")
    nr, n_src = (int(n_r) if n_r is not None else max(p + 12, 24)), int(d_r_src) + 1
    nq = _choose_meridian_quadrature(p, rm, ra0)
    t_gl, m_leg = _meridian_leg_proj(nq, p)
    xr, wr = _cheb_nodes_and_transform(nr)
    xs, ws = _cheb_nodes_and_transform(n_src)
    return (
        p, rm, ra0, rb0, nr, n_src, nq, t_gl, m_leg,
        0.5 * rm * (xr + 1.0), wr, xs, ws,
    )


class AutomaticZonalExtractor:
    """Formula-free 1D meridian zonal extractor and radial Chebyshev compressor."""

    @staticmethod
    def extract_scalar_zonal_coeffs(
        kernel_fn: Callable[[np.ndarray], np.ndarray], r: float | np.ndarray,
        r_src: float | np.ndarray, order: int, *, n_quad: int | None = None,
    ) -> np.ndarray:
        """Extract Legendre zonal coeffs :math:`g_\\ell(r, R)` on a meridian."""
        ra, rsa = np.broadcast_arrays(
            np.asarray(r, dtype=np.float64), np.asarray(r_src, dtype=np.float64)
        )
        nq = (
            int(n_quad)
            if n_quad is not None
            else _choose_meridian_quadrature(
                order, float(np.max(ra)) if ra.size else 0.0,
                float(np.min(rsa)) if rsa.size else 1.0,
            )
        )
        t_gl, m_leg = _meridian_leg_proj(nq, order)
        rd = ra[..., None] - rsa[..., None]
        d2 = np.maximum(
            rd * rd + 2.0 * ra[..., None] * rsa[..., None] * (1.0 - t_gl), 0.0
        )
        return np.asarray(kernel_fn(np.sqrt(d2)) @ m_leg.T)

    @staticmethod
    def extract_vector_zonal_coeffs(
        tensor_kernel_fn: Callable[[np.ndarray], np.ndarray],
        r: float, r_src: float, order: int, *, n_quad: int | None = None,
    ) -> np.ndarray:
        """Extract 5-invariant Legendre zonal coefficients for a 3x3 kernel."""
        nq = (
            int(n_quad)
            if n_quad is not None
            else _choose_meridian_quadrature(order, float(r), float(r_src))
        )
        t_gl, m_leg = _meridian_leg_proj(nq, order)
        s_gl = np.sqrt(np.maximum(1.0 - t_gl * t_gl, 1e-30))
        disp = np.stack(
            [-float(r_src) * s_gl, np.zeros_like(t_gl),
             float(r) - float(r_src) * t_gl],
            axis=1,
        )
        invs = _tensor_invariants_from_k(
            np.asarray(tensor_kernel_fn(disp), dtype=np.float64), t_gl, s_gl
        )
        return as_f64(invs @ m_leg.T)

    @staticmethod
    def build_scalar_table(
        kernel_fn: Callable[[np.ndarray], np.ndarray], order: int, r_max: float,
        r_min_src: float, r_max_src: float, *, n_r: int | None = None,
        d_r_src: int = 11, max_panels: int = 32, tol: float = 1e-13,
        svd_tol: float = 1e-14,
    ) -> ScalarZonalTable:
        """Build a zero-runtime-quadrature piecewise-Chebyshev scalar zonal table."""
        (
            p, rm, ra0, rb0, nr, n_src, nq, t_gl, m_leg, r_n, wr, xs, ws
        ) = _prep_zonal_grid(
            order, r_max, r_min_src, r_max_src, n_r, d_r_src, validate=True
        )
        dc = _cheb_diff_matrix(n_src)

        def _ev(ra: float, rb: float) -> tuple[np.ndarray, np.ndarray]:
            sn = 0.5 * (rb - ra) * xs + 0.5 * (rb + ra)
            rr, rrs = r_n[:, None, None], sn[None, :, None]
            rd = rr - rrs
            d2 = np.maximum(
                rd * rd + 2.0 * rr * rrs * (1.0 - t_gl[None, None, :]), 0.0
            )
            kv = np.asarray(kernel_fn(np.sqrt(d2)), dtype=np.float64)
            g = np.einsum("lq,abq->lab", m_leg, kv)
            cm = np.einsum("ia,lab,jb->lij", wr, g, ws)
            return cm, (2.0 / (rb - ra)) * np.einsum("ij,laj->lai", dc, cm)

        pe, cl, dcl = _adaptive_split_panels(ra0, rb0, _ev, tol, max_panels)
        coeffs, dcoeffs = as_f64(np.stack(cl, 0)), as_f64(np.stack(dcl, 0))
        kc = pe.shape[0]
        ul, vl, dvl = [], [], []
        ranks = np.empty(p + 1, dtype=np.int32)
        sc_k = 2.0 / (pe[:, 1] - pe[:, 0])
        for ell in range(p + 1):
            u_k, sv_k, rk = svd_truncate_matrix(
                np.transpose(coeffs[:, ell], (1, 0, 2)).reshape(nr, kc * n_src),
                svd_tol,
            )
            if rk == 0:
                u_k, sv_k, rk = np.zeros((nr, 1)), np.zeros((1, kc * n_src)), 1
            ranks[ell] = rk
            vf = sv_k.reshape(rk, kc, n_src)
            ul.append(u_k.T)
            vl.append(vf)
            dvl.append(sc_k[None, :, None] * np.einsum("rka,ba->rkb", vf, dc))
        mrk = int(np.max(ranks))
        su = np.zeros((p + 1, mrk, nr))
        sv = np.zeros((p + 1, mrk, kc, n_src))
        sdv = np.zeros((p + 1, mrk, kc, n_src))
        for ell in range(p + 1):
            rk = int(ranks[ell])
            su[ell, :rk], sv[ell, :rk], sdv[ell, :rk] = ul[ell], vl[ell], dvl[ell]
        return ScalarZonalTable(
            p, rm, ra0, rb0, pe, coeffs, dcoeffs, ranks,
            as_f64(su), as_f64(sv), as_f64(sdv), nq,
        )

    @staticmethod
    def build_vector_table(
        tensor_kernel_fn: Callable[[np.ndarray], np.ndarray], order: int,
        r_max: float, r_min_src: float, r_max_src: float, *, n_r: int | None = None,
        d_r_src: int = 11, max_panels: int = 32, tol: float = 1e-13,
    ) -> VectorZonalTable:
        """Build a zero-quadrature 5-invariant table for a 3x3 isotropic kernel."""
        (
            p, rm, ra0, rb0, nr, n_src, nq, t_gl, m_leg, r_n, wr, xs, ws
        ) = _prep_zonal_grid(order, r_max, r_min_src, r_max_src, n_r, d_r_src)
        s_gl = np.sqrt(np.maximum(1.0 - t_gl * t_gl, 1e-30))

        def _ev(ra: float, rb: float) -> tuple[np.ndarray, None]:
            sn = 0.5 * (rb - ra) * xs + 0.5 * (rb + ra)
            disp = np.empty((nr, n_src, nq, 3), dtype=np.float64)
            disp[..., 0] = -sn[None, :, None] * s_gl[None, None, :]
            disp[..., 1] = 0.0
            disp[..., 2] = (
                r_n[:, None, None] - sn[None, :, None] * t_gl[None, None, :]
            )
            invs = _tensor_invariants_from_k(
                np.asarray(tensor_kernel_fn(disp), dtype=np.float64),
                t_gl[None, None, :], s_gl[None, None, :],
            )
            g_v = np.einsum("lq,vabq->vlab", m_leg, invs)
            return np.einsum("ia,vlab,jb->vlij", wr, g_v, ws), None

        pe, cl, _ = _adaptive_split_panels(ra0, rb0, _ev, tol, max_panels)
        coeffs = as_f64(np.transpose(np.stack(cl, 0), (1, 0, 2, 3, 4)))
        return VectorZonalTable(p, rm, ra0, rb0, pe, coeffs, nq)

    @staticmethod
    def _eval_scalar_common(
        table: ScalarZonalTable, sources: np.ndarray, charges: np.ndarray | None,
        targets: np.ndarray, centers: np.ndarray, *, normals: np.ndarray | None,
        dipoles: np.ndarray | None, src_offsets: np.ndarray | None,
        tgt_offsets: np.ndarray | None, n_threads: int, use_c: bool,
        shared_ball: bool,
    ) -> np.ndarray:
        """Shared dispatcher for O(p) TS and O(p^2) shared-ball scalar tables."""
        c_arr, s_arr, t_arr, s_off, t_off, nb, ns_s = _normalize_batched_inputs(
            sources, targets, centers, src_offsets, tgt_offsets
        )
        qa = None if charges is None else as_f64(charges).ravel()
        na = None if normals is None else as_f64(normals).reshape(-1, 3)
        da = None if dipoles is None else as_f64(dipoles).ravel()
        aot = _load_uts_aot_helpers() if use_c else None
        if aot is not None:
            out, pe = np.zeros(t_arr.shape[0]), as_f64(table.panel_edges)
            tail = (
                c_arr, s_arr, qa, na, da, s_off, ns_s, t_arr, t_off,
                max(1, int(n_threads)), out,
            )
            nr, nrr = int(table.coeffs.shape[2]), int(table.coeffs.shape[3])
            if shared_ball:
                aot["sb_auto_zonal_scalar_3d"](
                    nb, table.order, table.n_panels, nr, nrr, table.max_svd_rank,
                    float(table.r_max), pe, as_i32(table.svd_ranks),
                    as_f64(table.svd_u), as_f64(table.svd_v),
                    as_f64(table.svd_dv), *tail,
                )
            else:
                aot["ts_auto_zonal_scalar_3d"](
                    nb, table.order, table.n_panels, nr, nrr, float(table.r_max),
                    pe, as_f64(table.coeffs), as_f64(table.dcoeffs_dr), *tail,
                )
            return out
        return _numpy_auto_zonal_scalar(
            table, c_arr, s_arr, qa, na, da, s_off, t_arr, t_off
        )

    @staticmethod
    def evaluate_scalar(
        table: ScalarZonalTable, sources: np.ndarray, charges: np.ndarray | None,
        targets: np.ndarray, centers: np.ndarray, *,
        normals: np.ndarray | None = None, dipoles: np.ndarray | None = None,
        src_offsets: np.ndarray | None = None,
        tgt_offsets: np.ndarray | None = None,
        n_threads: int = 1, use_c: bool = True,
    ) -> np.ndarray:
        """Evaluate a precomputed :class:`ScalarZonalTable` in pure :math:`O(p)`."""
        return AutomaticZonalExtractor._eval_scalar_common(
            table, sources, charges, targets, centers, normals=normals,
            dipoles=dipoles, src_offsets=src_offsets, tgt_offsets=tgt_offsets,
            n_threads=n_threads, use_c=use_c, shared_ball=False,
        )

    @staticmethod
    def evaluate_scalar_shared_ball(
        table: ScalarZonalTable, sources: np.ndarray, charges: np.ndarray | None,
        targets: np.ndarray, centers: np.ndarray, *,
        normals: np.ndarray | None = None, dipoles: np.ndarray | None = None,
        src_offsets: np.ndarray | None = None,
        tgt_offsets: np.ndarray | None = None,
        n_threads: int = 1, use_c: bool = True,
    ) -> np.ndarray:
        """Evaluate :class:`ScalarZonalTable` via :math:`O(p^2)` sphere expansion."""
        return AutomaticZonalExtractor._eval_scalar_common(
            table, sources, charges, targets, centers, normals=normals,
            dipoles=dipoles, src_offsets=src_offsets, tgt_offsets=tgt_offsets,
            n_threads=n_threads, use_c=use_c, shared_ball=True,
        )

    @staticmethod
    def evaluate_vector(
        table: VectorZonalTable, sources: np.ndarray, forces: np.ndarray,
        targets: np.ndarray, centers: np.ndarray, *,
        src_offsets: np.ndarray | None = None,
        tgt_offsets: np.ndarray | None = None,
        n_threads: int = 1, use_c: bool = True,
    ) -> np.ndarray:
        """Evaluate a precomputed :class:`VectorZonalTable` in pure :math:`O(p)`."""
        c_arr, s_arr, t_arr, s_off, t_off, nb, ns_s = _normalize_batched_inputs(
            sources, targets, centers, src_offsets, tgt_offsets
        )
        fa = as_f64(forces).reshape(-1, 3)
        aot = _load_uts_aot_helpers() if use_c else None
        if aot is not None:
            out = np.zeros((t_arr.shape[0], 3), dtype=np.float64)
            aot["ts_auto_zonal_vector_3d"](
                nb, table.order, int(table.panel_edges.shape[0]),
                int(table.coeffs.shape[3]), int(table.coeffs.shape[4]),
                float(table.r_max), as_f64(table.panel_edges), as_f64(table.coeffs),
                c_arr, s_arr, fa, s_off, ns_s, t_arr, t_off,
                max(1, int(n_threads)), out,
            )
            return out
        return _numpy_auto_zonal_vector(table, c_arr, s_arr, fa, s_off, t_arr, t_off)


def _auto_build_table_for_data(
    spec: UniversalPDESpec, order: int, c_arr: np.ndarray, s_arr: np.ndarray,
    t_arr: np.ndarray, s_off: np.ndarray | None, t_off: np.ndarray,
) -> ScalarZonalTable:
    """Build a :class:`ScalarZonalTable` enclosing the given ball geometry."""
    r_max, r_min_s, r_max_s = 0.0, float("inf"), 0.0
    for b in range(c_arr.shape[0]):
        c, t0, t1 = c_arr[b], int(t_off[b]), int(t_off[b + 1])
        if t1 > t0:
            rt = float(np.max(np.linalg.norm(t_arr[t0:t1] - c, axis=1)))
            r_max = max(r_max, rt)
        s0, s1 = (
            (0, s_arr.shape[0])
            if s_off is None
            else (int(s_off[b]), int(s_off[b + 1]))
        )
        if s1 > s0:
            rs = np.linalg.norm(s_arr[s0:s1] - c, axis=1)
            r_min_s = min(r_min_s, float(np.min(rs)))
            r_max_s = max(r_max_s, float(np.max(rs)))
    rm, ra = max(r_max * 1.01, 1e-3), max(r_min_s * 0.99, 1e-6)
    return AutomaticZonalExtractor.build_scalar_table(
        spec.radial_kernel_scalar, order, rm, ra, max(r_max_s * 1.01, ra + 1e-3)
    )


def _iter_zonal_targets(
    panel_edges: np.ndarray, r_max: float, c_arr: np.ndarray, s_arr: np.ndarray,
    s_off: np.ndarray | None, t_arr: np.ndarray, t_off: np.ndarray,
    n_r: int, n_sc: int,
):
    """Yield per-target geometry and Chebyshev factors for scalar/vector paths."""
    for b in range(c_arr.shape[0]):
        c, t0, t1 = c_arr[b], int(t_off[b]), int(t_off[b + 1])
        s0, s1 = (
            (0, s_arr.shape[0])
            if s_off is None
            else (int(s_off[b]), int(s_off[b + 1]))
        )
        vs = s_arr[s0:s1] - c[None, :]
        rs = np.linalg.norm(vs, axis=1)
        vh = vs / rs[:, None]
        ki = np.clip(
            np.searchsorted(panel_edges[:, 1], rs, side="right"),
            0, len(panel_edges) - 1,
        )
        ra, rb = panel_edges[ki, 0], panel_edges[ki, 1]
        tr_s = _eval_cheb_vander((2.0 * rs - (ra + rb)) / (rb - ra), n_sc)
        for it in range(t0, t1):
            u = t_arr[it] - c
            r = float(np.linalg.norm(u))
            uh = u / r if r > 1e-15 else np.zeros(3)
            tr_t = _eval_cheb_vander(np.array([2.0 * r / r_max - 1.0]), n_r)[0]
            yield it, s0, s1, rs, vh, ki, tr_s, uh, tr_t


def _numpy_auto_zonal_scalar(
    table: ScalarZonalTable, c_arr: np.ndarray, s_arr: np.ndarray,
    q_arr: np.ndarray | None, n_arr: np.ndarray | None, d_arr: np.ndarray | None,
    s_off: np.ndarray | None, t_arr: np.ndarray, t_off: np.ndarray,
) -> np.ndarray:
    """Pure-NumPy fallback for :meth:`AutomaticZonalExtractor.evaluate_scalar`."""
    has_d, p = (n_arr is not None and d_arr is not None), table.order
    out = np.zeros(t_arr.shape[0])
    nr, nsc = int(table.coeffs.shape[2]), int(table.coeffs.shape[3])
    for it, s0, s1, rs, vh, ki, trs, uh, trt in _iter_zonal_targets(
        table.panel_edges, table.r_max, c_arr, s_arr, s_off, t_arr, t_off, nr, nsc
    ):
        at = np.einsum("klab,a->klb", table.coeffs, trt)
        tc = vh @ uh
        pm = legvander(tc, p)
        gl = np.einsum("jlb,jb->jl", at[ki], trs)
        val = (
            q_arr[s0:s1] * np.sum(gl * pm, axis=1)
            if q_arr is not None
            else np.zeros(rs.shape[0])
        )
        if has_d:
            assert n_arr is not None and d_arr is not None
            ns = n_arr[s0:s1]
            nv = np.sum(ns * vh, axis=1)
            nup = (ns @ uh - tc * nv) / rs
            pp = np.zeros_like(pm)
            if p >= 1:
                pp[:, 1] = 1.0
            for ell in range(2, p + 1):
                pp[:, ell] = tc * pp[:, ell - 1] + ell * pm[:, ell - 1]
            da_t = np.einsum("klab,a->klb", table.dcoeffs_dr, trt)[ki]
            dgl = np.einsum("jlb,jb->jl", da_t, trs)
            dip_t = np.sum(dgl * nv[:, None] * pm + gl * nup[:, None] * pp, axis=1)
            val = val + d_arr[s0:s1] * dip_t
        out[it] = float(np.sum(val))
    return out


def _numpy_auto_zonal_vector(
    table: VectorZonalTable, c_arr: np.ndarray, s_arr: np.ndarray, f_arr: np.ndarray,
    s_off: np.ndarray | None, t_arr: np.ndarray, t_off: np.ndarray,
) -> np.ndarray:
    """Pure-NumPy fallback for :meth:`AutomaticZonalExtractor.evaluate_vector`."""
    p, out = table.order, np.zeros((t_arr.shape[0], 3))
    nr, nsc = int(table.coeffs.shape[3]), int(table.coeffs.shape[4])
    for it, s0, s1, _rs, vh, ki, trs, uh, trt in _iter_zonal_targets(
        table.panel_edges, table.r_max, c_arr, s_arr, s_off, t_arr, t_off, nr, nsc
    ):
        fs = f_arr[s0:s1]
        at = np.einsum("vklab,a->vklb", table.coeffs, trt)
        al = np.einsum("vjlb,jb,jl->vj", at[:, ki], trs, legvander(vh @ uh, p))
        uf, vf = fs @ uh, np.sum(fs * vh, axis=1)
        out[it] = np.sum(
            al[0][:, None] * fs
            + (al[1] * uf + al[3] * vf)[:, None] * uh[None, :]
            + (al[4] * uf + al[2] * vf)[:, None] * vh,
            axis=0,
        )
    return out
