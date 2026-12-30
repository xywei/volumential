# SPDX-License-Identifier: MIT
"""Automatic formula-free 1D meridian zonal extractor and radial tables."""

from __future__ import annotations

import math
from collections.abc import Callable
from dataclasses import dataclass

import numpy as np
from numpy.polynomial.legendre import leggauss, legvander

from volumential.fmm._universal_ts_kernels import (
    load_universal_ts_aot_helpers as _load_uts_aot_helpers,
)
from volumential.fmm.universal_target_specific._backend import (
    _normalize_batched_inputs,
)
from volumential.fmm.universal_target_specific._specs import (
    UniversalPDESpec,
)
from volumential.kernels.special_functions import (
    cheb_diff_matrix as _cheb_diff_matrix,
    cheb_nodes_and_transform as _cheb_nodes_and_transform,
    eval_cheb_vander as _eval_cheb_vander,
)


# ---------------------------------------------------------------------------
# 4. Automatic Formula-Free Zonal Extractor (Scalar & 3x3 Isotropic Vector)
# ---------------------------------------------------------------------------


def _choose_meridian_quadrature(order: int, r_max: float, r_min_src: float) -> int:
    """Select Gauss--Legendre meridian quadrature order for machine precision."""
    ratio = r_min_src / max(r_max, 1e-12)
    if ratio > 1.05:
        n_q = max(
            2 * order + 32,
            min(256, math.ceil(26.0 / math.log(ratio)) + 16),
        )
    else:
        n_q = max(2 * order + 48, 128)
    return int(n_q)


@dataclass(frozen=True)
class ScalarZonalTable:
    """Compressed piecewise-Chebyshev zonal table for a scalar radial kernel.

    Stores formula-free extracted Legendre coefficients :math:`g_\\ell(r, R)`
    and their spectral radial derivatives :math:`\\partial_R g_\\ell(r, R)` on
    ``[0, r_max] x [R_min, R_max]`` so runtime evaluation performs zero
    quadrature and runs in pure :math:`O(p)` per source--target pair.  Also
    carries separable SVD factors for exact :math:`O(p^2)` shared-ball
    orthonormal-sphere evaluation.
    """

    order: int
    r_max: float
    r_min_src: float
    r_max_src: float
    panel_edges: np.ndarray  # (K, 2)
    coeffs: np.ndarray  # (K, p+1, n_r, n_src)
    dcoeffs_dr: np.ndarray  # (K, p+1, n_r, n_src)
    svd_ranks: np.ndarray  # (p+1,) int32
    svd_u: np.ndarray  # (p+1, max_rank, n_r)
    svd_v: np.ndarray  # (p+1, max_rank, K, n_R)
    svd_dv: np.ndarray  # (p+1, max_rank, K, n_R)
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
    """Compressed 5-invariant Chebyshev zonal table for a 3x3 isotropic kernel.

    Stores the extracted Legendre coefficients of the five :math:`O(3)`-equivariant
    tensor invariants multiplying
    :math:`(I, \\hat{\\mathbf{u}}\\otimes\\hat{\\mathbf{u}},
    \\hat{\\mathbf{v}}\\otimes\\hat{\\mathbf{v}},
    \\hat{\\mathbf{u}}\\otimes\\hat{\\mathbf{v}},
    \\hat{\\mathbf{v}}\\otimes\\hat{\\mathbf{u}})`.
    """

    order: int
    r_max: float
    r_min_src: float
    r_max_src: float
    panel_edges: np.ndarray  # (K, 2)
    coeffs: np.ndarray  # (5, K, p+1, n_r, n_R)
    meridian_quad_order: int


class AutomaticZonalExtractor:
    """Formula-free 1D meridian zonal extractor and radial Chebyshev compressor.

    Given any :math:`O(3)`-invariant scalar kernel :math:`G(r)` or any
    :math:`O(3)`-equivariant :math:`3 \\times 3` vector kernel
    :math:`K(\\mathbf{r})`, pins the target on the north pole
    :math:`(0, 0, r)` and samples the source along the meridian
    :math:`(R\\sin\\theta_j, 0, R\\cos\\theta_j)` on Gauss--Legendre nodes
    :math:`t_j = \\cos\\theta_j` to extract exact Legendre zonal coefficients
    without hand-derived addition theorems.
    """

    @staticmethod
    def extract_scalar_zonal_coeffs(
        kernel_fn: Callable[[np.ndarray], np.ndarray],
        r: float | np.ndarray,
        r_src: float | np.ndarray,
        order: int,
        *,
        n_quad: int | None = None,
    ) -> np.ndarray:
        """Extract Legendre zonal coefficients :math:`g_\\ell(r, R)` on a meridian.

        Parameters
        ----------
        kernel_fn:
            Callable mapping scalar distance array ``d`` to kernel values ``G(d)``.
        r:
            Target radius or 1D array of target radii.
        r_src:
            Source radius or 1D array of source radii (broadcastable with ``r``).
        order:
            Maximum Legendre degree :math:`p`.
        n_quad:
            Optional Gauss--Legendre meridian quadrature order.

        Returns
        -------
        np.ndarray
            Extracted zonal coefficients of shape ``(*bcast_shape, p + 1)``.
        """
        r_arr, r_src_arr = np.broadcast_arrays(
            np.asarray(r, dtype=np.float64),
            np.asarray(r_src, dtype=np.float64),
        )
        r_max_v = float(np.max(r_arr)) if r_arr.size else 0.0
        r_min_v = float(np.min(r_src_arr)) if r_src_arr.size else 1.0
        nq = (
            int(n_quad)
            if n_quad is not None
            else _choose_meridian_quadrature(order, r_max_v, r_min_v)
        )
        t_gl, w_gl = leggauss(nq)
        v_leg = legvander(t_gl, order)  # (nq, p+1)
        scales = 0.5 * (2.0 * np.arange(order + 1, dtype=np.float64) + 1.0)
        m_leg = (w_gl[:, None] * v_leg) * scales[None, :]  # (nq, p+1)

        r_diff = r_arr[..., None] - r_src_arr[..., None]
        d2 = np.maximum(
            r_diff * r_diff
            + 2.0 * r_arr[..., None] * r_src_arr[..., None] * (1.0 - t_gl),
            0.0,
        )
        g_vals = kernel_fn(np.sqrt(d2))
        return np.asarray(g_vals @ m_leg)

    @staticmethod
    def extract_vector_zonal_coeffs(
        tensor_kernel_fn: Callable[[np.ndarray], np.ndarray],
        r: float,
        r_src: float,
        order: int,
        *,
        n_quad: int | None = None,
    ) -> np.ndarray:
        """Extract 5-invariant Legendre zonal coefficients for a 3x3 kernel.

        Returns an array of shape ``(5, order + 1)`` corresponding to the five
        :math:`O(3)`-equivariant tensor invariants
        :math:`(I, \\hat{\\mathbf{u}}\\otimes\\hat{\\mathbf{u}},
        \\hat{\\mathbf{v}}\\otimes\\hat{\\mathbf{v}},
        \\hat{\\mathbf{u}}\\otimes\\hat{\\mathbf{v}},
        \\hat{\\mathbf{v}}\\otimes\\hat{\\mathbf{u}})`.
        """
        nq = (
            int(n_quad)
            if n_quad is not None
            else _choose_meridian_quadrature(order, float(r), float(r_src))
        )
        t_gl, w_gl = leggauss(nq)
        s_gl = np.sqrt(np.maximum(1.0 - t_gl * t_gl, 1e-30))
        v_leg = legvander(t_gl, order)
        scales = 0.5 * (2.0 * np.arange(order + 1, dtype=np.float64) + 1.0)
        m_leg = (w_gl[:, None] * v_leg) * scales[None, :]  # (nq, p+1)

        # Target at north pole (0, 0, r), source on meridian (R sin, 0, R cos)
        disp = np.empty((nq, 3), dtype=np.float64)
        disp[:, 0] = -float(r_src) * s_gl
        disp[:, 1] = 0.0
        disp[:, 2] = float(r) - float(r_src) * t_gl

        k_mat = np.asarray(tensor_kernel_fn(disp), dtype=np.float64)  # (nq, 3, 3)
        a0 = k_mat[:, 1, 1]
        a2 = (k_mat[:, 0, 0] - a0) / (s_gl * s_gl)
        a4 = k_mat[:, 0, 2] / s_gl - t_gl * a2
        a3 = k_mat[:, 2, 0] / s_gl - t_gl * a2
        a1 = k_mat[:, 2, 2] - a0 - (t_gl * t_gl) * a2 - t_gl * (a3 + a4)
        invs = np.stack([a0, a1, a2, a3, a4], axis=0)  # (5, nq)
        return np.ascontiguousarray(invs @ m_leg, dtype=np.float64)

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
        """Build a zero-runtime-quadrature piecewise-Chebyshev scalar zonal table.

        Adaptively splits ``[r_min_src, r_max_src]`` into Chebyshev panels of
        degree ``d_r_src`` until the trailing Chebyshev coefficients drop below
        ``tol``, also precomputing spectral :math:`\\partial_R` derivative
        tables for automatic normal-dipole evaluation and separable radial SVD
        factors for exact :math:`O(p^2)` shared-ball evaluation.
        """
        p = int(order)
        if p < 0 or p > 60:
            raise ValueError(f"order must lie in [0, 60], got {p}")
        rm = float(r_max)
        ra0 = float(r_min_src)
        rb0 = float(r_max_src)
        if rm <= 0.0 or ra0 <= 0.0 or rb0 <= ra0:
            raise ValueError(
                f"Invalid radial domain: r_max={rm}, "
                f"r_min_src={ra0}, r_max_src={rb0}"
            )
        nr = int(n_r) if n_r is not None else max(p + 12, 24)
        n_src_nodes = int(d_r_src) + 1
        nq = _choose_meridian_quadrature(p, rm, ra0)

        t_gl, w_gl = leggauss(nq)
        v_leg = legvander(t_gl, p)
        scales = 0.5 * (2.0 * np.arange(p + 1, dtype=np.float64) + 1.0)
        m_leg = (scales[:, None] * v_leg.T) * w_gl[None, :]  # (p+1, nq)

        xr_ref, w_r = _cheb_nodes_and_transform(nr)
        r_nodes = 0.5 * rm * (xr_ref + 1.0)
        x_src_ref, w_src = _cheb_nodes_and_transform(n_src_nodes)
        d_cheb = _cheb_diff_matrix(n_src_nodes)

        def _eval_panel(ra: float, rb: float) -> tuple[np.ndarray, np.ndarray]:
            src_nodes = 0.5 * (rb - ra) * x_src_ref + 0.5 * (rb + ra)
            rr = r_nodes[:, None, None]
            rr_s = src_nodes[None, :, None]
            tt = t_gl[None, None, :]
            r_diff = rr - rr_s
            d2 = np.maximum(
                r_diff * r_diff + 2.0 * rr * rr_s * (1.0 - tt), 0.0
            )
            vals = np.asarray(kernel_fn(np.sqrt(d2)), dtype=np.float64)
            g = np.einsum("lq,abq->lab", m_leg, vals)  # (p+1, nr, n_src_nodes)
            c_mat = np.einsum("ia,lab,jb->lij", w_r, g, w_src)
            scale_d = 2.0 / (rb - ra)
            dc_mat = scale_d * np.einsum("ij,laj->lai", d_cheb, c_mat)
            return c_mat, dc_mat

        queue: list[tuple[float, float]] = [(ra0, rb0)]
        edges_list: list[tuple[float, float]] = []
        coeffs_list: list[np.ndarray] = []
        dcoeffs_list: list[np.ndarray] = []

        while queue:
            ra, rb = queue.pop(0)
            c_mat, dc_mat = _eval_panel(ra, rb)
            norm_all = float(np.max(np.abs(c_mat))) + 1e-300
            tail = float(np.max(np.abs(c_mat[:, :, -2:]))) / norm_all
            if tail > tol and len(edges_list) + len(queue) + 2 <= max_panels:
                rmid = 0.5 * (ra + rb)
                queue.insert(0, (rmid, rb))
                queue.insert(0, (ra, rmid))
            else:
                edges_list.append((ra, rb))
                coeffs_list.append(c_mat)
                dcoeffs_list.append(dc_mat)

        panel_edges = np.ascontiguousarray(edges_list, dtype=np.float64)
        coeffs = np.ascontiguousarray(
            np.stack(coeffs_list, axis=0), dtype=np.float64
        )
        dcoeffs = np.ascontiguousarray(
            np.stack(dcoeffs_list, axis=0), dtype=np.float64
        )
        k_cnt = panel_edges.shape[0]

        # Build separable SVD factors for each mode l across r and R nodes
        # in Chebyshev coefficient space: M_l has shape (nr, K * n_src_nodes).
        u_list: list[np.ndarray] = []
        v_list: list[np.ndarray] = []
        dv_list: list[np.ndarray] = []
        ranks = np.empty(p + 1, dtype=np.int32)
        for ell in range(p + 1):
            # Transpose (K, nr, n_src) -> (nr, K * n_src)
            mat_l = np.transpose(coeffs[:, ell, :, :], (1, 0, 2)).reshape(
                nr, k_cnt * n_src_nodes
            )
            u_svd, s_svd, vt_svd = np.linalg.svd(mat_l, full_matrices=False)
            if s_svd[0] == 0.0:
                rk = 1
            else:
                rk = int(np.sum(s_svd > svd_tol * s_svd[0]))
                rk = max(1, rk)
            ranks[ell] = rk
            u_fac = u_svd[:, :rk].T  # (rk, nr)
            v_fac = (s_svd[:rk, None] * vt_svd[:rk, :]).reshape(
                rk, k_cnt, n_src_nodes
            )
            # Spectral R-derivative of each panel of v_fac
            dv_fac = np.empty_like(v_fac)
            for kp in range(k_cnt):
                scale_d = 2.0 / (panel_edges[kp, 1] - panel_edges[kp, 0])
                dv_fac[:, kp, :] = scale_d * (v_fac[:, kp, :] @ d_cheb.T)
            u_list.append(u_fac)
            v_list.append(v_fac)
            dv_list.append(dv_fac)

        max_rk = int(np.max(ranks))
        svd_u = np.zeros((p + 1, max_rk, nr), dtype=np.float64)
        svd_v = np.zeros((p + 1, max_rk, k_cnt, n_src_nodes), dtype=np.float64)
        svd_dv = np.zeros((p + 1, max_rk, k_cnt, n_src_nodes), dtype=np.float64)
        for ell in range(p + 1):
            rk = int(ranks[ell])
            svd_u[ell, :rk, :] = u_list[ell]
            svd_v[ell, :rk, :, :] = v_list[ell]
            svd_dv[ell, :rk, :, :] = dv_list[ell]

        return ScalarZonalTable(
            order=p,
            r_max=rm,
            r_min_src=ra0,
            r_max_src=rb0,
            panel_edges=panel_edges,
            coeffs=coeffs,
            dcoeffs_dr=dcoeffs,
            svd_ranks=ranks,
            svd_u=np.ascontiguousarray(svd_u, dtype=np.float64),
            svd_v=np.ascontiguousarray(svd_v, dtype=np.float64),
            svd_dv=np.ascontiguousarray(svd_dv, dtype=np.float64),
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
        p = int(order)
        rm = float(r_max)
        ra0 = float(r_min_src)
        rb0 = float(r_max_src)
        nr = int(n_r) if n_r is not None else max(p + 12, 24)
        n_src_nodes = int(d_r_src) + 1
        nq = _choose_meridian_quadrature(p, rm, ra0)

        t_gl, w_gl = leggauss(nq)
        s_gl = np.sqrt(np.maximum(1.0 - t_gl * t_gl, 1e-30))
        v_leg = legvander(t_gl, p)
        scales = 0.5 * (2.0 * np.arange(p + 1, dtype=np.float64) + 1.0)
        m_leg = (scales[:, None] * v_leg.T) * w_gl[None, :]

        xr_ref, w_r = _cheb_nodes_and_transform(nr)
        r_nodes = 0.5 * rm * (xr_ref + 1.0)
        x_src_ref, w_src = _cheb_nodes_and_transform(n_src_nodes)

        def _eval_panel(ra: float, rb: float) -> np.ndarray:
            src_nodes = 0.5 * (rb - ra) * x_src_ref + 0.5 * (rb + ra)
            # disp shape (nr, n_src_nodes, nq, 3)
            rr = r_nodes[:, None, None]
            rr_s = src_nodes[None, :, None]
            disp = np.empty((nr, n_src_nodes, nq, 3), dtype=np.float64)
            disp[..., 0] = -rr_s * s_gl[None, None, :]
            disp[..., 1] = 0.0
            disp[..., 2] = rr - rr_s * t_gl[None, None, :]
            k_mat = np.asarray(tensor_kernel_fn(disp), dtype=np.float64)
            a0 = k_mat[..., 1, 1]
            a2 = (k_mat[..., 0, 0] - a0) / (s_gl[None, None, :] ** 2)
            a4 = k_mat[..., 0, 2] / s_gl[None, None, :] - t_gl[None, None, :] * a2
            a3 = k_mat[..., 2, 0] / s_gl[None, None, :] - t_gl[None, None, :] * a2
            a1 = (
                k_mat[..., 2, 2]
                - a0
                - (t_gl[None, None, :] ** 2) * a2
                - t_gl[None, None, :] * (a3 + a4)
            )
            invs = np.stack([a0, a1, a2, a3, a4], axis=0)  # (5, nr, n_src, nq)
            g = np.einsum("lq,vabq->vlab", m_leg, invs)
            return np.einsum("ia,vlab,jb->vlij", w_r, g, w_src)

        queue: list[tuple[float, float]] = [(ra0, rb0)]
        edges_list: list[tuple[float, float]] = []
        coeffs_list: list[np.ndarray] = []

        while queue:
            ra, rb = queue.pop(0)
            c_mat = _eval_panel(ra, rb)
            norm_all = float(np.max(np.abs(c_mat))) + 1e-300
            tail = float(np.max(np.abs(c_mat[:, :, :, -2:]))) / norm_all
            if tail > tol and len(edges_list) + len(queue) + 2 <= max_panels:
                rmid = 0.5 * (ra + rb)
                queue.insert(0, (rmid, rb))
                queue.insert(0, (ra, rmid))
            else:
                edges_list.append((ra, rb))
                coeffs_list.append(c_mat)

        panel_edges = np.ascontiguousarray(edges_list, dtype=np.float64)
        # Stack to (K, 5, p+1, nr, n_src) then transpose to (5, K, p+1, nr, n_src)
        coeffs = np.ascontiguousarray(
            np.transpose(np.stack(coeffs_list, axis=0), (1, 0, 2, 3, 4)),
            dtype=np.float64,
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
        out = np.zeros(t_arr.shape[0], dtype=np.float64)
        aot = _load_uts_aot_helpers() if use_c else None
        if aot is not None:
            aot["ts_auto_zonal_scalar_3d"](
                n_balls,
                table.order,
                table.n_panels,
                int(table.coeffs.shape[2]),
                int(table.coeffs.shape[3]),
                float(table.r_max),
                np.ascontiguousarray(table.panel_edges, dtype=np.float64),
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
        out = np.zeros(t_arr.shape[0], dtype=np.float64)
        aot = _load_uts_aot_helpers() if use_c else None
        if aot is not None:
            aot["sb_auto_zonal_scalar_3d"](
                n_balls,
                table.order,
                table.n_panels,
                int(table.coeffs.shape[2]),
                int(table.coeffs.shape[3]),
                table.max_svd_rank,
                float(table.r_max),
                np.ascontiguousarray(table.panel_edges, dtype=np.float64),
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
            return out

        return _numpy_auto_zonal_scalar(
            table, c_arr, s_arr, q_arr, n_arr, d_arr, s_off, t_arr, t_off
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
        out = np.zeros((t_arr.shape[0], 3), dtype=np.float64)
        aot = _load_uts_aot_helpers() if use_c else None
        if aot is not None:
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
    r_max = 0.0
    r_min_src = float("inf")
    r_max_src = 0.0
    for b in range(c_arr.shape[0]):
        c = c_arr[b]
        t0, t1 = int(t_off[b]), int(t_off[b + 1])
        if t1 > t0:
            rm = float(np.max(np.linalg.norm(t_arr[t0:t1] - c, axis=1)))
            r_max = max(r_max, rm)
        s0 = 0 if s_off is None else int(s_off[b])
        s1 = s_arr.shape[0] if s_off is None else int(s_off[b + 1])
        if s1 > s0:
            rs = np.linalg.norm(s_arr[s0:s1] - c, axis=1)
            r_min_src = min(r_min_src, float(np.min(rs)))
            r_max_src = max(r_max_src, float(np.max(rs)))
    r_max = max(r_max * 1.01, 1e-3)
    r_min_src = max(r_min_src * 0.99, 1e-6)
    r_max_src = max(r_max_src * 1.01, r_min_src + 1e-3)
    return AutomaticZonalExtractor.build_scalar_table(
        spec.radial_kernel_scalar, order, r_max, r_min_src, r_max_src
    )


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
    has_dip = n_arr is not None and d_arr is not None
    p = table.order
    out = np.zeros(t_arr.shape[0], dtype=np.float64)
    n_r = int(table.coeffs.shape[2])
    n_src_cheb = int(table.coeffs.shape[3])

    for b in range(c_arr.shape[0]):
        c = c_arr[b]
        s0 = 0 if s_off is None else int(s_off[b])
        s1 = s_arr.shape[0] if s_off is None else int(s_off[b + 1])
        t0, t1 = int(t_off[b]), int(t_off[b + 1])
        vs = s_arr[s0:s1] - c[None, :]
        rs_src = np.linalg.norm(vs, axis=1)
        v_hat = vs / rs_src[:, None]
        k_idx = np.clip(
            np.searchsorted(table.panel_edges[:, 1], rs_src, side="right"),
            0,
            table.n_panels - 1,
        )
        ra = table.panel_edges[k_idx, 0]
        rb = table.panel_edges[k_idx, 1]
        x_src = (2.0 * rs_src - (ra + rb)) / (rb - ra)
        tr_src = _eval_cheb_vander(x_src, n_src_cheb)

        for it in range(t0, t1):
            u = t_arr[it] - c
            r = float(np.linalg.norm(u))
            u_hat = u / r if r > 1e-15 else np.zeros(3)
            xr = np.array([2.0 * r / table.r_max - 1.0])
            tr_t = _eval_cheb_vander(xr, n_r)[0]
            a_tab = np.einsum("klab,a->klb", table.coeffs, tr_t)
            da_tab = (
                np.einsum("klab,a->klb", table.dcoeffs_dr, tr_t) if has_dip else None
            )

            t_cos = v_hat @ u_hat
            p_mat = legvander(t_cos, p)
            gl = np.einsum("jlb,jb->jl", a_tab[k_idx], tr_src)
            val = np.zeros(rs_src.shape[0], dtype=np.float64)
            if q_arr is not None:
                val += q_arr[s0:s1] * np.sum(gl * p_mat, axis=1)
            if has_dip:
                assert n_arr is not None and d_arr is not None and da_tab is not None
                ns = n_arr[s0:s1]
                nv = np.sum(ns * v_hat, axis=1)
                nu_perp = (ns @ u_hat - t_cos * nv) / rs_src
                pp = np.zeros_like(p_mat)
                if p >= 1:
                    pp[:, 1] = 1.0
                for ell in range(2, p + 1):
                    pp[:, ell] = t_cos * pp[:, ell - 1] + ell * p_mat[:, ell - 1]
                dgl = np.einsum("jlb,jb->jl", da_tab[k_idx], tr_src)
                dip_k = np.sum(
                    dgl * nv[:, None] * p_mat + gl * nu_perp[:, None] * pp, axis=1
                )
                val += d_arr[s0:s1] * dip_k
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
    p = table.order
    out = np.zeros((t_arr.shape[0], 3), dtype=np.float64)
    n_r = int(table.coeffs.shape[3])
    n_src_cheb = int(table.coeffs.shape[4])
    n_panels = int(table.panel_edges.shape[0])

    for b in range(c_arr.shape[0]):
        c = c_arr[b]
        s0 = 0 if s_off is None else int(s_off[b])
        s1 = s_arr.shape[0] if s_off is None else int(s_off[b + 1])
        t0, t1 = int(t_off[b]), int(t_off[b + 1])
        vs = s_arr[s0:s1] - c[None, :]
        fs = f_arr[s0:s1]
        rs_src = np.linalg.norm(vs, axis=1)
        v_hat = vs / rs_src[:, None]
        k_idx = np.clip(
            np.searchsorted(table.panel_edges[:, 1], rs_src, side="right"),
            0,
            n_panels - 1,
        )
        ra = table.panel_edges[k_idx, 0]
        rb = table.panel_edges[k_idx, 1]
        tr_src = _eval_cheb_vander(
            (2.0 * rs_src - (ra + rb)) / (rb - ra), n_src_cheb
        )

        for it in range(t0, t1):
            u = t_arr[it] - c
            r = float(np.linalg.norm(u))
            u_hat = u / r if r > 1e-15 else np.zeros(3)
            tr_t = _eval_cheb_vander(np.array([2.0 * r / table.r_max - 1.0]), n_r)[0]
            a_tab = np.einsum("vklab,a->vklb", table.coeffs, tr_t)
            t_cos = v_hat @ u_hat
            p_mat = legvander(t_cos, p)
            al = np.einsum(
                "vjlb,jb,jl->vj", a_tab[:, k_idx], tr_src, p_mat
            )  # (5, Ns)
            uf = fs @ u_hat
            vf = np.sum(fs * v_hat, axis=1)
            cu = al[1] * uf + al[3] * vf
            cv = al[4] * uf + al[2] * vf
            vec = (
                al[0][:, None] * fs
                + cu[:, None] * u_hat[None, :]
                + cv[:, None] * v_hat
            )
            out[it] = np.sum(vec, axis=0)
    return out

