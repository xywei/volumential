# SPDX-License-Identifier: MIT
"""Automatic formula-free 1D meridian zonal extractor and radial tables."""

from __future__ import annotations

import math
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

import numpy as np
from numpy.polynomial.legendre import leggauss, legvander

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
        return int(
            max(2 * order + 32, min(256, math.ceil(26.0 / math.log(ratio)) + 16))
        )
    return int(max(2 * order + 48, 128))


def _meridian_leg_proj(nq: int, order: int) -> tuple[np.ndarray, np.ndarray]:
    """Return ``(t_gl, m_leg)`` where ``m_leg`` has shape ``(p + 1, nq)``."""
    t_gl, w_gl = leggauss(nq)
    scales = 0.5 * (2.0 * np.arange(order + 1, dtype=np.float64) + 1.0)
    return t_gl, (scales[:, None] * legvander(t_gl, order).T) * w_gl[None, :]


def _tensor_invariants_from_k(
    k_mat: np.ndarray, t_gl: np.ndarray, s_gl: np.ndarray
) -> np.ndarray:
    """Extract the 5 O(3)-equivariant invariants from ``k_mat`` on the meridian."""
    a0 = k_mat[..., 1, 1]
    a2 = (k_mat[..., 0, 0] - a0) / (s_gl * s_gl)
    a4 = k_mat[..., 0, 2] / s_gl - t_gl * a2
    a3 = k_mat[..., 2, 0] / s_gl - t_gl * a2
    a1 = k_mat[..., 2, 2] - a0 - (t_gl * t_gl) * a2 - t_gl * (a3 + a4)
    return np.stack([a0, a1, a2, a3, a4], axis=0)


def _adaptive_split_panels(
    ra0: float,
    rb0: float,
    eval_fn: Callable[[float, float], tuple[np.ndarray, Any]],
    tol: float,
    max_panels: int,
) -> tuple[np.ndarray, list[np.ndarray], list[Any]]:
    """Adaptively split ``[ra0, rb0]`` until trailing Chebyshev tail <= ``tol``."""
    queue: list[tuple[float, float]] = [(ra0, rb0)]
    edges: list[tuple[float, float]] = []
    coeffs: list[np.ndarray] = []
    extras: list[Any] = []
    while queue:
        ra, rb = queue.pop(0)
        c_mat, extra = eval_fn(ra, rb)
        tail = float(np.max(np.abs(c_mat[..., -2:]))) / (
            float(np.max(np.abs(c_mat))) + 1e-300
        )
        if tail > tol and len(edges) + len(queue) + 2 <= max_panels:
            rmid = 0.5 * (ra + rb)
            queue[0:0] = [(ra, rmid), (rmid, rb)]
        else:
            edges.append((ra, rb))
            coeffs.append(c_mat)
            extras.append(extra)
    return np.ascontiguousarray(edges, dtype=np.float64), coeffs, extras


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
    order: int,
    r_max: float,
    r_min_src: float,
    r_max_src: float,
    n_r: int | None,
    d_r_src: int,
    *,
    validate: bool = False,
) -> tuple[Any, ...]:
    """Build shared meridian Legendre + radial Chebyshev grids for zonal tables."""
    p, rm, ra0, rb0 = int(order), float(r_max), float(r_min_src), float(r_max_src)
    if validate:
        if p < 0 or p > 60:
            raise ValueError(f"order must lie in [0, 60], got {p}")
        if rm <= 0.0 or ra0 <= 0.0 or rb0 <= ra0:
            raise ValueError(
                f"Invalid radial domain: r_max={rm}, "
                f"r_min_src={ra0}, r_max_src={rb0}"
            )
    nr, n_src = (int(n_r) if n_r is not None else max(p + 12, 24)), int(d_r_src) + 1
    nq = _choose_meridian_quadrature(p, rm, ra0)
    t_gl, m_leg = _meridian_leg_proj(nq, p)
    xr_ref, w_r = _cheb_nodes_and_transform(nr)
    x_src_ref, w_src = _cheb_nodes_and_transform(n_src)
    return (
        p,
        rm,
        ra0,
        rb0,
        nr,
        n_src,
        nq,
        t_gl,
        m_leg,
        0.5 * rm * (xr_ref + 1.0),
        w_r,
        x_src_ref,
        w_src,
    )


class AutomaticZonalExtractor:
    """Formula-free 1D meridian zonal extractor and radial Chebyshev compressor."""

    @staticmethod
    def extract_scalar_zonal_coeffs(
        kernel_fn: Callable[[np.ndarray], np.ndarray],
        r: float | np.ndarray,
        r_src: float | np.ndarray,
        order: int,
        *,
        n_quad: int | None = None,
    ) -> np.ndarray:
        """Extract Legendre zonal coeffs :math:`g_\\ell(r, R)` on a meridian."""
        r_arr, r_src_arr = np.broadcast_arrays(
            np.asarray(r, dtype=np.float64), np.asarray(r_src, dtype=np.float64)
        )
        nq = (
            int(n_quad)
            if n_quad is not None
            else _choose_meridian_quadrature(
                order,
                float(np.max(r_arr)) if r_arr.size else 0.0,
                float(np.min(r_src_arr)) if r_src_arr.size else 1.0,
            )
        )
        t_gl, m_leg = _meridian_leg_proj(nq, order)
        r_diff = r_arr[..., None] - r_src_arr[..., None]
        # Cancellation-free distance formula: (r - R)^2 + 2 r R (1 - t)
        d2 = np.maximum(
            r_diff * r_diff
            + 2.0 * r_arr[..., None] * r_src_arr[..., None] * (1.0 - t_gl),
            0.0,
        )
        return np.asarray(kernel_fn(np.sqrt(d2)) @ m_leg.T)

    @staticmethod
    def extract_vector_zonal_coeffs(
        tensor_kernel_fn: Callable[[np.ndarray], np.ndarray],
        r: float,
        r_src: float,
        order: int,
        *,
        n_quad: int | None = None,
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
            [
                -float(r_src) * s_gl,
                np.zeros_like(t_gl),
                float(r) - float(r_src) * t_gl,
            ],
            axis=1,
        )
        invs = _tensor_invariants_from_k(
            np.asarray(tensor_kernel_fn(disp), dtype=np.float64), t_gl, s_gl
        )
        return np.ascontiguousarray(invs @ m_leg.T, dtype=np.float64)

    @staticmethod
    def build_scalar_table(
        kernel_fn: Callable[[np.ndarray], np.ndarray],
        order: int,
        r_max: float,
        r_min_src: float,
        r_max_src: float,
        *,
        n_r: int | None = None,
        d_r_src: int = 11,
        max_panels: int = 32,
        tol: float = 1e-13,
        svd_tol: float = 1e-14,
    ) -> ScalarZonalTable:
        """Build a zero-runtime-quadrature piecewise-Chebyshev scalar zonal table."""
        (
            p,
            rm,
            ra0,
            rb0,
            nr,
            n_src,
            nq,
            t_gl,
            m_leg,
            r_nodes,
            w_r,
            x_src_ref,
            w_src,
        ) = _prep_zonal_grid(
            order, r_max, r_min_src, r_max_src, n_r, d_r_src, validate=True
        )
        d_cheb = _cheb_diff_matrix(n_src)

        def _eval_panel(ra: float, rb: float) -> tuple[np.ndarray, np.ndarray]:
            src_nodes = 0.5 * (rb - ra) * x_src_ref + 0.5 * (rb + ra)
            rr, rr_s = r_nodes[:, None, None], src_nodes[None, :, None]
            r_diff = rr - rr_s
            d2 = np.maximum(
                r_diff * r_diff + 2.0 * rr * rr_s * (1.0 - t_gl[None, None, :]), 0.0
            )
            g = np.einsum(
                "lq,abq->lab",
                m_leg,
                np.asarray(kernel_fn(np.sqrt(d2)), dtype=np.float64),
            )
            c_mat = np.einsum("ia,lab,jb->lij", w_r, g, w_src)
            return c_mat, (2.0 / (rb - ra)) * np.einsum("ij,laj->lai", d_cheb, c_mat)

        panel_edges, c_list, dc_list = _adaptive_split_panels(
            ra0, rb0, _eval_panel, tol, max_panels
        )
        coeffs = np.ascontiguousarray(np.stack(c_list, axis=0), dtype=np.float64)
        dcoeffs = np.ascontiguousarray(np.stack(dc_list, axis=0), dtype=np.float64)
        k_cnt = panel_edges.shape[0]

        u_list: list[np.ndarray] = []
        v_list: list[np.ndarray] = []
        dv_list: list[np.ndarray] = []
        ranks = np.empty(p + 1, dtype=np.int32)
        scales_k = 2.0 / (panel_edges[:, 1] - panel_edges[:, 0])
        for ell in range(p + 1):
            u_s, s_s, vt_s = np.linalg.svd(
                np.transpose(coeffs[:, ell], (1, 0, 2)).reshape(nr, k_cnt * n_src),
                full_matrices=False,
            )
            rk = 1 if s_s[0] == 0.0 else max(1, int(np.sum(s_s > svd_tol * s_s[0])))
            ranks[ell] = rk
            v_fac = (s_s[:rk, None] * vt_s[:rk, :]).reshape(rk, k_cnt, n_src)
            u_list.append(u_s[:, :rk].T)
            v_list.append(v_fac)
            dv_list.append(
                scales_k[None, :, None] * np.einsum("rka,ba->rkb", v_fac, d_cheb)
            )

        max_rk = int(np.max(ranks))
        svd_u = np.zeros((p + 1, max_rk, nr), dtype=np.float64)
        svd_v = np.zeros((p + 1, max_rk, k_cnt, n_src), dtype=np.float64)
        svd_dv = np.zeros((p + 1, max_rk, k_cnt, n_src), dtype=np.float64)
        for ell in range(p + 1):
            rk = int(ranks[ell])
            svd_u[ell, :rk], svd_v[ell, :rk], svd_dv[ell, :rk] = (
                u_list[ell],
                v_list[ell],
                dv_list[ell],
            )

        return ScalarZonalTable(
            order=p,
            r_max=rm,
            r_min_src=ra0,
            r_max_src=rb0,
            panel_edges=panel_edges,
            coeffs=coeffs,
            dcoeffs_dr=dcoeffs,
            svd_ranks=ranks,
            svd_u=np.ascontiguousarray(svd_u),
            svd_v=np.ascontiguousarray(svd_v),
            svd_dv=np.ascontiguousarray(svd_dv),
            meridian_quad_order=nq,
        )

    @staticmethod
    def build_vector_table(
        tensor_kernel_fn: Callable[[np.ndarray], np.ndarray],
        order: int,
        r_max: float,
        r_min_src: float,
        r_max_src: float,
        *,
        n_r: int | None = None,
        d_r_src: int = 11,
        max_panels: int = 32,
        tol: float = 1e-13,
    ) -> VectorZonalTable:
        """Build a zero-quadrature 5-invariant table for a 3x3 isotropic kernel."""
        (
            p,
            rm,
            ra0,
            rb0,
            nr,
            n_src,
            nq,
            t_gl,
            m_leg,
            r_nodes,
            w_r,
            x_src_ref,
            w_src,
        ) = _prep_zonal_grid(order, r_max, r_min_src, r_max_src, n_r, d_r_src)
        s_gl = np.sqrt(np.maximum(1.0 - t_gl * t_gl, 1e-30))

        def _eval_panel(ra: float, rb: float) -> tuple[np.ndarray, None]:
            src_nodes = 0.5 * (rb - ra) * x_src_ref + 0.5 * (rb + ra)
            disp = np.empty((nr, n_src, nq, 3), dtype=np.float64)
            disp[..., 0] = -src_nodes[None, :, None] * s_gl[None, None, :]
            disp[..., 1] = 0.0
            disp[..., 2] = (
                r_nodes[:, None, None]
                - src_nodes[None, :, None] * t_gl[None, None, :]
            )
            invs = _tensor_invariants_from_k(
                np.asarray(tensor_kernel_fn(disp), dtype=np.float64),
                t_gl[None, None, :],
                s_gl[None, None, :],
            )
            return np.einsum(
                "ia,vlab,jb->vlij",
                w_r,
                np.einsum("lq,vabq->vlab", m_leg, invs),
                w_src,
            ), None

        panel_edges, c_list, _ = _adaptive_split_panels(
            ra0, rb0, _eval_panel, tol, max_panels
        )
        coeffs = np.ascontiguousarray(
            np.transpose(np.stack(c_list, axis=0), (1, 0, 2, 3, 4)), dtype=np.float64
        )
        return VectorZonalTable(
            order=p,
            r_max=rm,
            r_min_src=ra0,
            r_max_src=rb0,
            panel_edges=panel_edges,
            coeffs=coeffs,
            meridian_quad_order=nq,
        )

    @staticmethod
    def _eval_scalar_common(
        table: ScalarZonalTable,
        sources: np.ndarray,
        charges: np.ndarray | None,
        targets: np.ndarray,
        centers: np.ndarray,
        *,
        normals: np.ndarray | None,
        dipoles: np.ndarray | None,
        src_offsets: np.ndarray | None,
        tgt_offsets: np.ndarray | None,
        n_threads: int,
        use_c: bool,
        shared_ball: bool,
    ) -> np.ndarray:
        """Shared dispatcher for O(p) TS and O(p^2) shared-ball scalar tables."""
        c_arr, s_arr, t_arr, s_off, t_off, n_balls, n_src_shared = (
            _normalize_batched_inputs(
                sources, targets, centers, src_offsets, tgt_offsets
            )
        )
        q_arr = (
            None
            if charges is None
            else np.ascontiguousarray(charges, dtype=np.float64).ravel()
        )
        n_arr = (
            None
            if normals is None
            else np.ascontiguousarray(normals, dtype=np.float64).reshape(-1, 3)
        )
        d_arr = (
            None
            if dipoles is None
            else np.ascontiguousarray(dipoles, dtype=np.float64).ravel()
        )
        aot = _load_uts_aot_helpers() if use_c else None
        if aot is not None:
            out = np.zeros(t_arr.shape[0], dtype=np.float64)
            pe = np.ascontiguousarray(table.panel_edges, dtype=np.float64)
            if shared_ball:
                aot["sb_auto_zonal_scalar_3d"](
                    n_balls,
                    table.order,
                    table.n_panels,
                    int(table.coeffs.shape[2]),
                    int(table.coeffs.shape[3]),
                    table.max_svd_rank,
                    float(table.r_max),
                    pe,
                    np.ascontiguousarray(table.svd_ranks, dtype=np.int32),
                    np.ascontiguousarray(table.svd_u, dtype=np.float64),
                    np.ascontiguousarray(table.svd_v, dtype=np.float64),
                    np.ascontiguousarray(table.svd_dv, dtype=np.float64),
                    c_arr,
                    s_arr,
                    q_arr,
                    n_arr,
                    d_arr,
                    s_off,
                    n_src_shared,
                    t_arr,
                    t_off,
                    max(1, int(n_threads)),
                    out,
                )
            else:
                aot["ts_auto_zonal_scalar_3d"](
                    n_balls,
                    table.order,
                    table.n_panels,
                    int(table.coeffs.shape[2]),
                    int(table.coeffs.shape[3]),
                    float(table.r_max),
                    pe,
                    np.ascontiguousarray(table.coeffs, dtype=np.float64),
                    np.ascontiguousarray(table.dcoeffs_dr, dtype=np.float64),
                    c_arr,
                    s_arr,
                    q_arr,
                    n_arr,
                    d_arr,
                    s_off,
                    n_src_shared,
                    t_arr,
                    t_off,
                    max(1, int(n_threads)),
                    out,
                )
            return out
        return _numpy_auto_zonal_scalar(
            table, c_arr, s_arr, q_arr, n_arr, d_arr, s_off, t_arr, t_off
        )

    @staticmethod
    def evaluate_scalar(
        table: ScalarZonalTable,
        sources: np.ndarray,
        charges: np.ndarray | None,
        targets: np.ndarray,
        centers: np.ndarray,
        *,
        normals: np.ndarray | None = None,
        dipoles: np.ndarray | None = None,
        src_offsets: np.ndarray | None = None,
        tgt_offsets: np.ndarray | None = None,
        n_threads: int = 1,
        use_c: bool = True,
    ) -> np.ndarray:
        """Evaluate a precomputed :class:`ScalarZonalTable` in pure :math:`O(p)`."""
        return AutomaticZonalExtractor._eval_scalar_common(
            table,
            sources,
            charges,
            targets,
            centers,
            normals=normals,
            dipoles=dipoles,
            src_offsets=src_offsets,
            tgt_offsets=tgt_offsets,
            n_threads=n_threads,
            use_c=use_c,
            shared_ball=False,
        )

    @staticmethod
    def evaluate_scalar_shared_ball(
        table: ScalarZonalTable,
        sources: np.ndarray,
        charges: np.ndarray | None,
        targets: np.ndarray,
        centers: np.ndarray,
        *,
        normals: np.ndarray | None = None,
        dipoles: np.ndarray | None = None,
        src_offsets: np.ndarray | None = None,
        tgt_offsets: np.ndarray | None = None,
        n_threads: int = 1,
        use_c: bool = True,
    ) -> np.ndarray:
        """Evaluate :class:`ScalarZonalTable` via :math:`O(p^2)` sphere expansion."""
        return AutomaticZonalExtractor._eval_scalar_common(
            table,
            sources,
            charges,
            targets,
            centers,
            normals=normals,
            dipoles=dipoles,
            src_offsets=src_offsets,
            tgt_offsets=tgt_offsets,
            n_threads=n_threads,
            use_c=use_c,
            shared_ball=True,
        )

    @staticmethod
    def evaluate_vector(
        table: VectorZonalTable,
        sources: np.ndarray,
        forces: np.ndarray,
        targets: np.ndarray,
        centers: np.ndarray,
        *,
        src_offsets: np.ndarray | None = None,
        tgt_offsets: np.ndarray | None = None,
        n_threads: int = 1,
        use_c: bool = True,
    ) -> np.ndarray:
        """Evaluate a precomputed :class:`VectorZonalTable` in pure :math:`O(p)`."""
        c_arr, s_arr, t_arr, s_off, t_off, n_balls, n_src_shared = (
            _normalize_batched_inputs(
                sources, targets, centers, src_offsets, tgt_offsets
            )
        )
        f_arr = np.ascontiguousarray(forces, dtype=np.float64).reshape(-1, 3)
        aot = _load_uts_aot_helpers() if use_c else None
        if aot is not None:
            out = np.zeros((t_arr.shape[0], 3), dtype=np.float64)
            aot["ts_auto_zonal_vector_3d"](
                n_balls,
                table.order,
                int(table.panel_edges.shape[0]),
                int(table.coeffs.shape[3]),
                int(table.coeffs.shape[4]),
                float(table.r_max),
                np.ascontiguousarray(table.panel_edges, dtype=np.float64),
                np.ascontiguousarray(table.coeffs, dtype=np.float64),
                c_arr,
                s_arr,
                f_arr,
                s_off,
                n_src_shared,
                t_arr,
                t_off,
                max(1, int(n_threads)),
                out,
            )
            return out
        return _numpy_auto_zonal_vector(
            table, c_arr, s_arr, f_arr, s_off, t_arr, t_off
        )


def _auto_build_table_for_data(
    spec: UniversalPDESpec,
    order: int,
    c_arr: np.ndarray,
    s_arr: np.ndarray,
    t_arr: np.ndarray,
    s_off: np.ndarray | None,
    t_off: np.ndarray,
) -> ScalarZonalTable:
    """Build a :class:`ScalarZonalTable` enclosing the given ball geometry."""
    r_max, r_min_src, r_max_src = 0.0, float("inf"), 0.0
    for b in range(c_arr.shape[0]):
        c, t0, t1 = c_arr[b], int(t_off[b]), int(t_off[b + 1])
        if t1 > t0:
            r_max = max(
                r_max, float(np.max(np.linalg.norm(t_arr[t0:t1] - c, axis=1)))
            )
        s0 = 0 if s_off is None else int(s_off[b])
        s1 = s_arr.shape[0] if s_off is None else int(s_off[b + 1])
        if s1 > s0:
            rs = np.linalg.norm(s_arr[s0:s1] - c, axis=1)
            r_min_src, r_max_src = (
                min(r_min_src, float(np.min(rs))),
                max(r_max_src, float(np.max(rs))),
            )
    r_max = max(r_max * 1.01, 1e-3)
    r_min_src = max(r_min_src * 0.99, 1e-6)
    return AutomaticZonalExtractor.build_scalar_table(
        spec.radial_kernel_scalar,
        order,
        r_max,
        r_min_src,
        max(r_max_src * 1.01, r_min_src + 1e-3),
    )


def _panel_cheb_src(
    panel_edges: np.ndarray, rs_src: np.ndarray, n_src_cheb: int
) -> tuple[np.ndarray, np.ndarray]:
    """Return ``(k_idx, tr_src)`` Chebyshev Vandermonde on radial source panels."""
    k_idx = np.clip(
        np.searchsorted(panel_edges[:, 1], rs_src, side="right"),
        0,
        len(panel_edges) - 1,
    )
    ra, rb = panel_edges[k_idx, 0], panel_edges[k_idx, 1]
    return k_idx, _eval_cheb_vander(
        (2.0 * rs_src - (ra + rb)) / (rb - ra), n_src_cheb
    )


def _iter_zonal_targets(
    panel_edges: np.ndarray,
    r_max: float,
    c_arr: np.ndarray,
    s_arr: np.ndarray,
    s_off: np.ndarray | None,
    t_arr: np.ndarray,
    t_off: np.ndarray,
    n_r: int,
    n_src_cheb: int,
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
        v_hat = vs / rs[:, None]
        k_idx, tr_src = _panel_cheb_src(panel_edges, rs, n_src_cheb)
        for it in range(t0, t1):
            u = t_arr[it] - c
            r = float(np.linalg.norm(u))
            u_hat = u / r if r > 1e-15 else np.zeros(3)
            tr_t = _eval_cheb_vander(np.array([2.0 * r / r_max - 1.0]), n_r)[0]
            yield it, s0, s1, rs, v_hat, k_idx, tr_src, u_hat, tr_t


def _numpy_auto_zonal_scalar(
    table: ScalarZonalTable,
    c_arr: np.ndarray,
    s_arr: np.ndarray,
    q_arr: np.ndarray | None,
    n_arr: np.ndarray | None,
    d_arr: np.ndarray | None,
    s_off: np.ndarray | None,
    t_arr: np.ndarray,
    t_off: np.ndarray,
) -> np.ndarray:
    """Pure-NumPy fallback for :meth:`AutomaticZonalExtractor.evaluate_scalar`."""
    has_dip, p, out = (
        (n_arr is not None and d_arr is not None),
        table.order,
        np.zeros(t_arr.shape[0]),
    )
    n_r, n_src_cheb = int(table.coeffs.shape[2]), int(table.coeffs.shape[3])
    for it, s0, s1, rs, v_hat, k_idx, tr_src, u_hat, tr_t in _iter_zonal_targets(
        table.panel_edges,
        table.r_max,
        c_arr,
        s_arr,
        s_off,
        t_arr,
        t_off,
        n_r,
        n_src_cheb,
    ):
        a_tab = np.einsum("klab,a->klb", table.coeffs, tr_t)
        t_cos = v_hat @ u_hat
        p_mat = legvander(t_cos, p)
        gl = np.einsum("jlb,jb->jl", a_tab[k_idx], tr_src)
        val = (
            q_arr[s0:s1] * np.sum(gl * p_mat, axis=1)
            if q_arr is not None
            else np.zeros(rs.shape[0])
        )
        if has_dip:
            assert n_arr is not None and d_arr is not None
            ns = n_arr[s0:s1]
            nv = np.sum(ns * v_hat, axis=1)
            nu_perp = (ns @ u_hat - t_cos * nv) / rs
            pp = np.zeros_like(p_mat)
            if p >= 1:
                pp[:, 1] = 1.0
            for ell in range(2, p + 1):
                pp[:, ell] = t_cos * pp[:, ell - 1] + ell * p_mat[:, ell - 1]
            dgl = np.einsum(
                "jlb,jb->jl",
                np.einsum("klab,a->klb", table.dcoeffs_dr, tr_t)[k_idx],
                tr_src,
            )
            val = val + d_arr[s0:s1] * np.sum(
                dgl * nv[:, None] * p_mat + gl * nu_perp[:, None] * pp, axis=1
            )
        out[it] = float(np.sum(val))
    return out


def _numpy_auto_zonal_vector(
    table: VectorZonalTable,
    c_arr: np.ndarray,
    s_arr: np.ndarray,
    f_arr: np.ndarray,
    s_off: np.ndarray | None,
    t_arr: np.ndarray,
    t_off: np.ndarray,
) -> np.ndarray:
    """Pure-NumPy fallback for :meth:`AutomaticZonalExtractor.evaluate_vector`."""
    p, out = table.order, np.zeros((t_arr.shape[0], 3))
    n_r, n_src_cheb = int(table.coeffs.shape[3]), int(table.coeffs.shape[4])
    for it, s0, s1, _rs, v_hat, k_idx, tr_src, u_hat, tr_t in _iter_zonal_targets(
        table.panel_edges,
        table.r_max,
        c_arr,
        s_arr,
        s_off,
        t_arr,
        t_off,
        n_r,
        n_src_cheb,
    ):
        fs = f_arr[s0:s1]
        a_tab = np.einsum("vklab,a->vklb", table.coeffs, tr_t)
        al = np.einsum(
            "vjlb,jb,jl->vj", a_tab[:, k_idx], tr_src, legvander(v_hat @ u_hat, p)
        )
        uf, vf = fs @ u_hat, np.sum(fs * v_hat, axis=1)
        out[it] = np.sum(
            al[0][:, None] * fs
            + (al[1] * uf + al[3] * vf)[:, None] * u_hat[None, :]
            + (al[4] * uf + al[2] * vf)[:, None] * v_hat,
            axis=0,
        )
    return out
