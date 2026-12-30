# SPDX-License-Identifier: MIT
"""Cut-leaf piece quadrature, local least-squares fit, and degree selection.

Constructs quadrature rules on body-leaf intersections ``K = leaf & body``,
screens normal-aligned candidate boxes by noise amplification and a
48-direction test-function family, and selects the ordinary leaf truncation
degree subject to the interpolated noise-gain bound.
"""

from __future__ import annotations

import math
from collections.abc import Callable
from dataclasses import dataclass

import numpy as np
from scipy import linalg as sla

from volumential.fmm.cutcell_local_fit._local_fit_linalg import (
    _DTPSV,
    _DTRCON,  # noqa: F401
    _double_zero_potential_scale,  # noqa: F401
    _dsyrk_gram,
    _eval_test_family,
    _factor_design_fast,
    _family_error_from_sq,
    _gram_cholesky_or_qr,
    _pack_upper_tri,
    _qr_factor_design,
    _solve_corrected_node_offsets,
    _sym_largest_eig,
    _tril_indices_cached,  # noqa: F401
    _unpack_upper_tri,
)
from volumential.fmm.cutcell_local_fit._local_fit_sampling import (
    CutPieceGeometry,
    _candidate_box_bounds,
    _certify_simple_connectivity,  # noqa: F401
    _vectorized_line_intervals,  # noqa: F401
    compute_cut_piece,  # noqa: F401
    filter_connected_samples,  # noqa: F401
)
from volumential.fmm.cutcell_local_fit.basis import (
    _CANDIDATE_SCHEDULE,
    _DEG_N_L,
    _DEG_NB,
    _DEG_OFFS,
    _FIT_TOLERANCE,
    _FULL_LEAF_NOISE_UNIT,
    _MAX_NOISE_GAIN,
    _MIN_FIT_NODES,
    _OVERSAMPLED_CANDIDATE_SCHEDULE,
    _OVERSAMPLED_SLACK,
    _OVERSAMPLED_TEST_KH,
    _TEST_DIRECTIONS,
    _TEST_DIRECTIONS_12,
    _basis_exponents,
    _eval_interpolated_basis_on_leaf,
    _eval_poly_on_leaf_nodes,
    _interp_leaf_nodes_to_points,
    _leaf_interpolation_matrix,
    candidate_box_schedule,
    eval_legendre_product_basis,
)
from volumential.mesh._uniform_boxes import BOX_NODES as _BOX_NODES


@dataclass
class CutCellFitRecord:
    """Geometry-only stored least-squares fit for a single cut leaf.

    Stores only compact factors (packed upper-triangular ``R`` and per-degree
    QR factors of the interpolated quadrature basis) so multi-worker setups at
    fine resolutions remain memory-bounded; dense ``r_tri``, ``design_v``,
    ``phi_interp_weighted``, and ``phi_alias_weighted`` are available on demand
    as properties.
    """

    leaf_index: int
    degree: int
    candidate_index: int
    box_lower: np.ndarray
    box_upper: np.ndarray
    node_indices: np.ndarray  # global node indices into flattened (n_leaves * 512,)
    node_coords: np.ndarray  # (m, 3)
    _r_tri_packed: np.ndarray  # (nb * (nb + 1) // 2,) LAPACK upper-packed R
    singular_ratio: float
    noise_gain_s: float
    s_prime_by_deg: np.ndarray  # (degree + 1,) interpolated noise gain S'(n)
    fam_error: float
    leaf_geo: bool
    tail_multipliers: tuple[float, float, float]  # (g_N, g_{N-1}, g_r)
    w_k: float
    volume: float
    share: float
    piece: CutPieceGeometry
    # Compact per-degree QR R-factors of sqrt(W_K) * I_K Phi_l(Y_K)
    phi_interp_degree_r: tuple[np.ndarray, ...]
    s_n_by_deg: np.ndarray  # (degree + 1,) ordinary leaf noise gain s_n
    g_n_outside_by_deg: (
        np.ndarray
    )  # (degree + 1,) max ||Phi_{<=n}(y)||_2 on outside nodes of leaf
    node_correction_high: np.ndarray | None = None
    oversampled_quotient: float | None = None
    phi_top_r: np.ndarray | None = None
    phi_sub_r: np.ndarray | None = None

    @property
    def corrected(self) -> bool:
        """Whether stored 512 leaf node values use the ``K``-fitted correction."""
        return self.node_correction_high is not None

    @property
    def high_axis_mask(self) -> np.ndarray:
        """Boolean mask of basis modes with max axis degree ``>= 8``."""
        ijk, _, _ = _basis_exponents(self.degree)
        return np.asarray((ijk >= 8).any(axis=1), dtype=bool)

    @property
    def n_basis(self) -> int:
        """Total number of Legendre product basis functions."""
        return int(_DEG_NB[self.degree])

    @property
    def r_tri(self) -> np.ndarray:
        """Dense ``(nb, nb)`` upper-triangular QR factor ``R``."""
        return _unpack_upper_tri(self._r_tri_packed, self.n_basis)

    @property
    def design_v(self) -> np.ndarray:
        """Legendre design matrix ``(m, nb)`` evaluated on demand."""
        return eval_legendre_product_basis(
            self.node_coords, self.box_lower, self.box_upper, self.degree
        )

    def eval_stored_leaf_nodes(
        self, coeffs: np.ndarray, *, apply_correction: bool = True
    ) -> np.ndarray:
        """Evaluate stored ``512`` Gauss node values on this cut leaf.

        When *apply_correction* is ``True`` and this fit uses the Fryklund and
        Greengard (2023) corrected storage projection on ``K``, adds the
        high-axis-degree nodal correction to the polynomial nodal values.
        """
        vals = _eval_poly_on_leaf_nodes(
            coeffs,
            self.degree,
            self.box_lower,
            self.box_upper,
            self.piece.leaf_lower,
            self.piece.leaf_h,
        )
        if apply_correction and self.node_correction_high is not None:
            nb = self.n_basis
            c_use = np.asarray(coeffs[:nb], dtype=np.float64)
            vals = vals + self.node_correction_high @ c_use[self.high_axis_mask]
        return vals

    @property
    def phi_interp_weighted(self) -> np.ndarray:
        """Weighted interpolated orthonormal basis ``sqrt(W_K) * I_K Phi(Y_K)``."""
        iey = _eval_interpolated_basis_on_leaf(
            self.piece.points,
            self.piece.leaf_lower,
            self.piece.leaf_h,
            self.box_lower,
            self.box_upper,
            self.degree,
        )
        if self.node_correction_high is not None and len(self.piece.points) > 0:
            a_mat = _leaf_interpolation_matrix(
                self.piece.leaf_lower, self.piece.leaf_h, self.piece.points
            )
            iey = iey.copy()
            iey[:, self.high_axis_mask] += a_mat @ self.node_correction_high
        r_mat = self.r_tri
        iphi = sla.solve_triangular(r_mat.T, iey.T, lower=True, check_finite=False).T
        return iphi * np.sqrt(self.piece.weights)[:, None]

    @property
    def phi_alias_weighted(self) -> np.ndarray:
        """Weighted aliasing block ``sqrt(W_K) * (I_K E_hi - E_hi)``."""
        hi_start = int(_DEG_OFFS[8])
        if self.degree < 8:
            return np.zeros((len(self.piece.points), 0), dtype=np.float64)
        ey = eval_legendre_product_basis(
            self.piece.points, self.box_lower, self.box_upper, self.degree
        )
        iey = _eval_interpolated_basis_on_leaf(
            self.piece.points,
            self.piece.leaf_lower,
            self.piece.leaf_h,
            self.box_lower,
            self.box_upper,
            self.degree,
        )
        if self.node_correction_high is not None and len(self.piece.points) > 0:
            a_mat = _leaf_interpolation_matrix(
                self.piece.leaf_lower, self.piece.leaf_h, self.piece.points
            )
            iey = iey.copy()
            iey[:, self.high_axis_mask] += a_mat @ self.node_correction_high
        return (iey[:, hi_start:] - ey[:, hi_start:]) * np.sqrt(self.piece.weights)[
            :, None
        ]

    def solve_source(
        self, f_flat: np.ndarray, *, passes: int = 3
    ) -> tuple[np.ndarray, np.ndarray, float, float, np.ndarray, float]:
        """Apply the stored QR triangle to nodal data with iterative refinement.

        Returns ``(c_full, d_full, sig, sw, a_l, rms)`` where ``c_full`` are
        the Legendre basis coefficients, ``d_full = R @ c_full`` are the
        orthonormal coefficients, ``sig`` is the unbiased residual std, ``sw``
        is the white-noise residual estimate, ``a_l`` is the per-degree mean
        squared energy, and ``rms`` is the root-mean-square residual.
        """
        y_data = f_flat[self.node_indices]
        nb = self.n_basis
        m = len(y_data)
        v_mat = eval_legendre_product_basis(
            self.node_coords, self.box_lower, self.box_upper, self.degree
        )
        c = np.zeros(nb, dtype=np.float64)
        d = np.zeros(nb, dtype=np.float64)
        res = y_data.copy()
        rms = 0.0
        n_passes = max(1, int(passes))
        for it in range(n_passes):
            if it > 0:
                res = y_data - v_mat @ c
            rms = math.sqrt(float(np.dot(res, res)) / float(max(m, 1)))
            rhs = v_mat.T @ res
            y_step = _DTPSV(nb, self._r_tri_packed, rhs, lower=0, trans=1, diag=0)
            d += y_step
            c += _DTPSV(nb, self._r_tri_packed, y_step, lower=0, trans=0, diag=0)
            if (
                it >= 1
                and it < n_passes - 1
                and float(np.dot(y_step, y_step))
                <= 1.0e-26 * max(float(np.dot(d, d)), 1.0e-30)
            ):
                break
        res_final = y_data - v_mat @ c
        del v_mat
        dof = max(m - nb, 1)
        sig2 = float(np.dot(res_final, res_final)) / float(dof)
        sig = math.sqrt(max(sig2, 0.0))

        # Degree energies a_l = ||d_l||^2 / N_l and white-noise residual sw
        deg = self.degree
        a_l = np.zeros(deg + 1, dtype=np.float64)
        for ell in range(deg + 1):
            s0 = int(_DEG_OFFS[ell])
            s1 = int(_DEG_NB[ell])
            a_l[ell] = float(np.dot(d[s0:s1], d[s0:s1])) / float(_DEG_N_L[ell])

        top = max(a_l[deg], a_l[max(deg - 1, 0)])
        bot = max(a_l[max(deg - 2, 0)], a_l[max(deg - 3, 0)])
        ratio = math.sqrt(min(top / max(bot, 1.0e-300), 1.0))
        tail_x = sum(
            ((deg + j + 1) * (deg + j + 2) / 2.0) * top * (ratio**j)
            for j in range(1, 5)
        )
        sw2 = max(sig2 - 0.1 * tail_x / float(dof), 0.0)
        return c, d, sig, math.sqrt(sw2), a_l, rms

    def truncated_coefficients(self, d_full: np.ndarray, degree: int) -> np.ndarray:
        """Return basis coefficients for the polynomial truncated to *degree*."""
        nb_n = int(_DEG_NB[degree])
        out = np.zeros(self.n_basis, dtype=np.float64)
        out[:nb_n] = _DTPSV(
            nb_n,
            self._r_tri_packed[: nb_n * (nb_n + 1) // 2],
            d_full[:nb_n],
            lower=0,
            trans=0,
            diag=0,
        )
        return out

    def compute_eta(
        self, c_full: np.ndarray, d_full: np.ndarray, rms: float
    ) -> float:
        """Compute the Section 2 Step 8 leaf error estimate ``eta`` in potential
        units.
        """
        if self.volume <= 0.0 or len(self.piece.points) == 0:
            return 0.0
        deg = self.degree
        s_n0, s_n1 = int(_DEG_OFFS[deg]), int(_DEG_NB[deg])
        s_m0, s_m1 = int(_DEG_OFFS[deg - 1]), int(_DEG_NB[deg - 1])
        sw = np.sqrt(self.piece.weights)
        hi_start = int(_DEG_OFFS[8])
        ey_full: np.ndarray | None = None

        if self.phi_top_r is not None and self.phi_sub_r is not None:
            norm_n = float(np.linalg.norm(self.phi_top_r @ d_full[s_n0:s_n1]))
            norm_nm1 = float(np.linalg.norm(self.phi_sub_r @ d_full[s_m0:s_m1]))
        else:
            ey_full = eval_legendre_product_basis(
                self.piece.points, self.box_lower, self.box_upper, deg
            )
            r_mat = self.r_tri
            phi_y = sla.solve_triangular(
                r_mat.T, ey_full.T, lower=True, check_finite=False
            ).T
            norm_n = float(
                np.linalg.norm(sw * (phi_y[:, s_n0:s_n1] @ d_full[s_n0:s_n1]))
            )
            norm_nm1 = float(
                np.linalg.norm(sw * (phi_y[:, s_m0:s_m1] @ d_full[s_m0:s_m1]))
            )

        g_n, g_nm1, g_r = self.tail_multipliers
        if deg >= 8 and hi_start < len(c_full):
            c_hi = np.zeros_like(c_full)
            c_hi[hi_start:] = c_full[hi_start:]
            hi_nodes = _eval_poly_on_leaf_nodes(
                c_hi,
                deg,
                self.box_lower,
                self.box_upper,
                self.piece.leaf_lower,
                self.piece.leaf_h,
            )
            if self.node_correction_high is not None:
                hi_nodes = (
                    hi_nodes
                    + self.node_correction_high
                    @ c_full[: self.n_basis][self.high_axis_mask]
                )
            iey_c = _interp_leaf_nodes_to_points(
                hi_nodes,
                self.piece.leaf_lower,
                self.piece.leaf_h,
                self.piece.points,
            )
            if ey_full is not None:
                ey_c = ey_full[:, hi_start:] @ c_full[hi_start:]
            else:
                # Evaluate only degree >= 8 modes via 1D legvander without full
                # basis matrix or triangular solve
                from numpy.polynomial.legendre import legvander

                ijk, norms, _ = _basis_exponents(deg)
                ijk_hi = ijk[hi_start:]
                c_scaled = c_full[hi_start : self.n_basis] * norms[hi_start:]
                span = self.box_upper - self.box_lower
                xi = (
                    2.0 * self.piece.points
                    - (self.box_lower + self.box_upper)[None, :]
                ) / span[None, :]
                vx = legvander(xi[:, 0], deg)
                vy = legvander(xi[:, 1], deg)
                vz = legvander(xi[:, 2], deg)
                ey_hi = np.array(vx[:, ijk_hi[:, 0]], dtype=np.float64, copy=True)
                ey_hi *= vy[:, ijk_hi[:, 1]]
                ey_hi *= vz[:, ijk_hi[:, 2]]
                ey_c = ey_hi @ c_scaled
            alias_norm = float(np.linalg.norm(sw * (iey_c - ey_c)))
        else:
            alias_norm = 0.0
        return self.w_k * (
            1.5 * max(g_n * norm_n, g_nm1 * norm_nm1, g_r * rms) + alias_norm
        )


def _fit_single_cut_leaf_oversampled(
    leaf_idx: int,
    piece: CutPieceGeometry,
    node_query_fn: Callable[[np.ndarray, np.ndarray], tuple[np.ndarray, np.ndarray]],
    outside_leaf_nodes: np.ndarray,
    body_scale: float,
    *,
    max_degree: int | None = None,
    allow_nodal_correction: bool = True,
    fast_test_directions: bool = True,
    target_tol: float | None = None,
) -> CutCellFitRecord | None:
    """Select and factor the oversampled cut-cell fit (Fryklund & Greengard 2023).

    Screens the oversampled candidate schedule (starting at a ``1.25 h`` cube
    at ``max_degree`` or total degree 11) against the **stored** ``8^3`` nodal
    interpolant on ``K``: noise gain at most 10 whole cells, and error on the
    compact 12-direction icosahedral (or 48-direction) ``k h = 1.5`` test
    family at most 3 times that of exact nodal values. When uncorrected nodal
    evaluation of a degree ``>= 8`` polynomial fails a test and
    *allow_nodal_correction* is ``True``, lazily materializes the ``512 x 512``
    Cholesky storage projection before advancing to the next candidate window.
    """
    if len(piece.points) == 0 or piece.volume <= 0.0:
        return None
    w_sqrt = np.sqrt(piece.weights)
    dirs = _TEST_DIRECTIONS_12 if fast_test_directions else _TEST_DIRECTIONS
    nd = len(dirs)
    if max_degree is not None and int(max_degree) <= 7:
        k_test = 1.0 / piece.leaf_h
    elif max_degree is not None and int(max_degree) <= 9:
        k_test = 1.25 / piece.leaf_h
    else:
        k_test = _OVERSAMPLED_TEST_KH / piece.leaf_h

    leaf_nodes_xyz = piece.leaf_lower[None, :] + piece.leaf_h * _BOX_NODES
    f1_y, f2_y = _eval_test_family(piece, piece.points, k_test, body_scale, dirs)
    fy_all = np.concatenate([f1_y, f2_y], axis=1)
    del f1_y, f2_y
    f1_n, f2_n = _eval_test_family(piece, leaf_nodes_xyz, k_test, body_scale, dirs)
    fn_all = np.concatenate([f1_n, f2_n], axis=1)
    del f1_n, f2_n

    # Use BLAS DGEMM on a_mat for exact_err (6x faster than 4D einsum)
    a_mat_lazy = _leaf_interpolation_matrix(
        piece.leaf_lower, piece.leaf_h, piece.points
    )
    err_ex = a_mat_lazy @ fn_all - fy_all
    sq_ex = piece.weights @ (err_ex * err_ex)
    del err_ex, fn_all
    e1_ex_sq, e2_ex_sq = _family_error_from_sq(sq_ex[: 4 * nd], sq_ex[4 * nd :], nd)
    exact_err = piece.w_k * np.sqrt(
        np.maximum(np.concatenate([e1_ex_sq, e2_ex_sq]), 0.0)
    )
    abs_floor = (
        1.0e-10 if target_tol is None else max(50.0 * float(target_tol), 1.0e-10)
    )
    err_limit = np.maximum(_OVERSAMPLED_SLACK * exact_err + 1.0e-12, abs_floor)

    cho_storage: tuple[np.ndarray, bool] | None = None
    schedule = (
        _OVERSAMPLED_CANDIDATE_SCHEDULE
        if max_degree is None
        else candidate_box_schedule(oversampled=True, max_degree=max_degree)
    )
    best_fallback: (
        tuple[
            tuple[int, float],
            int,
            int,
            np.ndarray,
            np.ndarray,
            np.ndarray,
            np.ndarray,
            np.ndarray | None,
            np.ndarray,
            float,
            float,
            float,
            float,
            np.ndarray,
            np.ndarray,
            np.ndarray,
            np.ndarray,
            np.ndarray,
            np.ndarray,
            np.ndarray | None,
        ]
        | None
    ) = None
    seen_sets: set[tuple[int, int, int, int, int]] = set()
    noise_denom = _FULL_LEAF_NOISE_UNIT * piece.leaf_h * piece.leaf_h

    def _build_record(
        *,
        cand_idx: int,
        deg: int,
        bl: np.ndarray,
        bh: np.ndarray,
        node_idx: np.ndarray,
        node_xyz: np.ndarray,
        q_mat: np.ndarray | None,
        r_mat: np.ndarray,
        s_ratio: float,
        noise_stored: float,
        fam_err_max: float,
        quotient: float,
        fx_all: np.ndarray,
        c_fam: np.ndarray,
        d_fam: np.ndarray,
        at_piece: np.ndarray,
        ip_w: np.ndarray,
        igram: np.ndarray,
        corr_high: np.ndarray | None,
        leaf_geo: bool,
    ) -> CutCellFitRecord:
        # Per-degree stored noise gains S'(n) reusing igram and noise_stored at deg
        sp_arr = np.full(deg + 1, noise_stored, dtype=np.float64)
        for d_cut in range(8, deg):
            nb_d = int(_DEG_NB[d_cut])
            ev_d = _sym_largest_eig(igram[:nb_d, :nb_d])
            sp_arr[d_cut] = piece.w_k * math.sqrt(ev_d) / noise_denom

        # Tail multipliers (g_N, g_{N-1}, g_r) for compute_eta on un-interpolated phi
        phi_y = sla.solve_triangular(
            r_mat.T, at_piece.T, lower=True, check_finite=False
        ).T
        p_w = phi_y * w_sqrt[:, None]
        err_p = at_piece @ c_fam - fy_all
        sq_p = piece.weights @ (err_p * err_p)
        e1_p_sq, e2_p_sq = _family_error_from_sq(sq_p[: 4 * nd], sq_p[4 * nd :], nd)
        e1_p = np.sqrt(np.maximum(e1_p_sq, 0.0))
        e2_p = np.sqrt(np.maximum(e2_p_sq, 0.0))

        s0_top, s1_top = int(_DEG_OFFS[deg]), int(_DEG_NB[deg])
        s0_sub, s1_sub = int(_DEG_OFFS[deg - 1]), int(_DEG_NB[deg - 1])
        p_top = p_w[:, s0_top:s1_top]
        p_sub = p_w[:, s0_sub:s1_sub]
        gram_top = p_top.T @ p_top
        gram_sub = p_sub.T @ p_sub
        dt_top = d_fam[s0_top:s1_top]
        qt_sq = np.sum(dt_top * (gram_top @ dt_top), axis=0)
        q1_top, q2_top = _family_error_from_sq(qt_sq[: 4 * nd], qt_sq[4 * nd :], nd)
        g_top = max(
            float(np.max(e1_p / np.sqrt(np.maximum(q1_top, 1.0e-300)))),
            float(np.max(e2_p / np.sqrt(np.maximum(q2_top, 1.0e-300)))),
        )
        dt_sub = d_fam[s0_sub:s1_sub]
        qs_sq = np.sum(dt_sub * (gram_sub @ dt_sub), axis=0)
        q1_sub, q2_sub = _family_error_from_sq(qs_sq[: 4 * nd], qs_sq[4 * nd :], nd)
        g_sub = max(
            float(np.max(e1_p / np.sqrt(np.maximum(q1_sub, 1.0e-300)))),
            float(np.max(e2_p / np.sqrt(np.maximum(q2_sub, 1.0e-300)))),
        )
        if q_mat is not None:
            res_tmp = q_mat @ d_fam - fx_all
        else:
            v_win = eval_legendre_product_basis(node_xyz, bl, bh, deg)
            res_tmp = v_win @ c_fam - fx_all
            del v_win
        res_sq = np.mean(res_tmp * res_tmp, axis=0)
        r1_all, r2_all = _family_error_from_sq(
            res_sq[: 4 * nd], res_sq[4 * nd :], nd
        )
        g_r = max(
            float(np.max(e1_p / np.sqrt(np.maximum(r1_all, 1.0e-300)))),
            float(np.max(e2_p / np.sqrt(np.maximum(r2_all, 1.0e-300)))),
        )

        phi_top_r = _gram_cholesky_or_qr(p_top, gram_top)
        phi_sub_r = _gram_cholesky_or_qr(p_sub, gram_sub)

        return _finalize_fit_record(
            leaf_idx=leaf_idx,
            deg=deg,
            cand_idx=cand_idx,
            bl=bl,
            bh=bh,
            node_idx=node_idx,
            node_xyz=node_xyz,
            r_mat=r_mat,
            s_ratio=s_ratio,
            noise_s=noise_stored,
            s_prime=sp_arr,
            fam_err=fam_err_max,
            leaf_geo=leaf_geo,
            g_mults=(g_top, g_sub, g_r),
            piece=piece,
            ip_w=ip_w,
            outside_leaf_nodes=outside_leaf_nodes,
            node_correction_high=corr_high,
            oversampled_quotient=quotient,
            phi_top_r=phi_top_r,
            phi_sub_r=phi_sub_r,
            igram=igram,
        )

    for cand_idx, (sides, deg) in enumerate(schedule):
        # Once the compact highest-degree cube is well-conditioned (noise <= 5)
        # or any compact oversampled cube (cand_idx < 4) satisfies noise <= 10,
        # larger boxes at the same/lower degree cannot lower polynomial error.
        if best_fallback is not None and best_fallback[0][0] == 1:
            if (
                cand_idx >= 1
                and best_fallback[1] == 0
                and best_fallback[10] <= 5.0
            ):
                break
            if cand_idx >= 4:
                break
        nb = int(_DEG_NB[deg])
        box_lo, box_hi = _candidate_box_bounds(piece, sides)
        node_idx, node_xyz = node_query_fn(box_lo, box_hi)
        m = len(node_idx)
        min_req = (
            min(_MIN_FIT_NODES, nb + 20)
            if deg <= 7
            else max(_MIN_FIT_NODES, nb + 20)
        )
        if m < min_req:
            continue
        # Cap giant fallback windows so QR never factors 20,000+ oversampled rows
        max_cap = max(6 * nb, 2560)
        if cand_idx >= 8 and m > max_cap:
            pick = np.linspace(0, m - 1, max_cap, dtype=np.int64)
            node_idx = node_idx[pick]
            node_xyz = node_xyz[pick]
            m = max_cap
        sig_key = (
            deg,
            m,
            int(node_idx[0]),
            int(node_idx[-1]),
            int(node_idx.sum()),
        )
        if sig_key in seen_sets:
            continue
        seen_sets.add(sig_key)

        bl = node_xyz.min(axis=0)
        bh = node_xyz.max(axis=0)
        if (bh <= bl).any():
            continue

        v_mat = eval_legendre_product_basis(node_xyz, bl, bh, deg)
        factored = _factor_design_fast(v_mat)
        if factored is None:
            del v_mat
            continue
        q_mat, r_mat, s_ratio = factored

        f1_x, f2_x = _eval_test_family(piece, node_xyz, k_test, body_scale, dirs)
        fx_all = np.concatenate([f1_x, f2_x], axis=1)
        del f1_x, f2_x

        if q_mat is not None:
            del v_mat
            d_fam = q_mat.T @ fx_all
            c_fam = sla.solve_triangular(
                r_mat, d_fam, lower=False, check_finite=False
            )
        else:
            # 1-pass Cholesky + 1 iterative refinement step (exact to ~1e-15!)
            rhs0 = v_mat.T @ fx_all
            c_fam = sla.cho_solve((r_mat, False), rhs0, check_finite=False)
            rhs1 = v_mat.T @ (fx_all - v_mat @ c_fam)
            c_fam += sla.cho_solve((r_mat, False), rhs1, check_finite=False)
            del v_mat
            d_fam = r_mat @ c_fam

        # Separable interpolated basis avoids O(n_q * 512 * nb) GEMM!
        iey_plain = _eval_interpolated_basis_on_leaf(
            piece.points, piece.leaf_lower, piece.leaf_h, bl, bh, deg
        )
        at_piece: np.ndarray | None = None
        at_nodes: np.ndarray | None = None
        ijk, _, _ = _basis_exponents(deg)
        high_mask = np.asarray((ijk >= 8).any(axis=1), dtype=bool)
        corr_options = (
            (False, True)
            if (allow_nodal_correction and high_mask.any())
            else (False,)
        )

        for corrected in corr_options:
            if not corrected:
                iey_use = iey_plain
                corr_high: np.ndarray | None = None
            else:
                if at_nodes is None:
                    at_nodes = eval_legendre_product_basis(
                        leaf_nodes_xyz, bl, bh, deg
                    )
                if at_piece is None:
                    at_piece = eval_legendre_product_basis(piece.points, bl, bh, deg)
                move, cho_storage = _solve_corrected_node_offsets(
                    a_mat_lazy,
                    piece.weights,
                    at_nodes[:, high_mask],
                    at_piece[:, high_mask],
                    cho_factor_pair=cho_storage,
                )
                iey_use = iey_plain.copy()
                iey_use[:, high_mask] += a_mat_lazy @ move
                corr_high = move

            # Fast family error check FIRST using c_fam (3 ms) before paying
            # ~60 ms for solve_triangular(nb, n_q) + igram + eig!
            err_mat = iey_use @ c_fam - fy_all
            sq_err = piece.weights @ (err_mat * err_mat)
            del err_mat
            e1_sq, e2_sq = _family_error_from_sq(
                sq_err[: 4 * nd], sq_err[4 * nd :], nd
            )
            err_vec = piece.w_k * np.sqrt(
                np.maximum(np.concatenate([e1_sq, e2_sq]), 0.0)
            )
            fam_err_max = float(err_vec.max())
            quotient = float(np.max(err_vec / err_limit))

            # Skip expensive noise-gain eig on uncorrected pass when it fails
            # quotient and corrected=True is about to run next!
            if (not corrected) and (quotient > 1.0) and (len(corr_options) > 1):
                continue

            iphi = sla.solve_triangular(
                r_mat.T, iey_use.T, lower=True, check_finite=False
            ).T
            ip_w = iphi * w_sqrt[:, None]
            igram = ip_w.T @ ip_w
            ev_full = _sym_largest_eig(igram)
            noise_stored = piece.w_k * math.sqrt(ev_full) / noise_denom

            ok = (noise_stored <= _MAX_NOISE_GAIN) and (quotient <= 1.0)
            if ok:
                if at_piece is None:
                    at_piece = eval_legendre_product_basis(piece.points, bl, bh, deg)
                return _build_record(
                    cand_idx=cand_idx,
                    deg=deg,
                    bl=bl,
                    bh=bh,
                    node_idx=node_idx,
                    node_xyz=node_xyz,
                    q_mat=q_mat,
                    r_mat=r_mat,
                    s_ratio=s_ratio,
                    noise_stored=noise_stored,
                    fam_err_max=fam_err_max,
                    quotient=quotient,
                    fx_all=fx_all,
                    c_fam=c_fam,
                    d_fam=d_fam,
                    at_piece=at_piece,
                    ip_w=ip_w,
                    igram=igram,
                    corr_high=corr_high,
                    leaf_geo=False,
                )

            key = (
                (1, fam_err_max)
                if noise_stored <= _MAX_NOISE_GAIN
                else (2, noise_stored)
            )
            if best_fallback is None or key < best_fallback[0]:
                if at_piece is None:
                    at_piece = eval_legendre_product_basis(piece.points, bl, bh, deg)
                best_fallback = (
                    key,
                    cand_idx,
                    deg,
                    bl,
                    bh,
                    node_idx,
                    node_xyz,
                    q_mat,
                    r_mat,
                    s_ratio,
                    noise_stored,
                    fam_err_max,
                    quotient,
                    fx_all,
                    c_fam,
                    d_fam,
                    at_piece,
                    ip_w,
                    igram,
                    corr_high,
                )

    if best_fallback is None:
        return None
    (
        _,
        cand_idx,
        deg,
        bl,
        bh,
        node_idx,
        node_xyz,
        q_mat,
        r_mat,
        s_ratio,
        noise_stored,
        fam_err_max,
        quotient,
        fx_all,
        c_fam,
        d_fam,
        at_piece,
        ip_w,
        igram,
        corr_high,
    ) = best_fallback
    return _build_record(
        cand_idx=cand_idx,
        deg=deg,
        bl=bl,
        bh=bh,
        node_idx=node_idx,
        node_xyz=node_xyz,
        q_mat=q_mat,
        r_mat=r_mat,
        s_ratio=s_ratio,
        noise_stored=noise_stored,
        fam_err_max=fam_err_max,
        quotient=quotient,
        fx_all=fx_all,
        c_fam=c_fam,
        d_fam=d_fam,
        at_piece=at_piece,
        ip_w=ip_w,
        igram=igram,
        corr_high=corr_high,
        leaf_geo=True,
    )


def _fit_single_cut_leaf(
    leaf_idx: int,
    piece: CutPieceGeometry,
    node_query_fn: Callable[[np.ndarray, np.ndarray], tuple[np.ndarray, np.ndarray]],
    outside_leaf_nodes: np.ndarray,
    body_scale: float,
    *,
    enforce_sprime_on_select: bool = False,
    oversampled: bool = False,
    max_degree: int | None = None,
    allow_nodal_correction: bool = True,
    fast_test_directions: bool = True,
    target_tol: float | None = None,
) -> CutCellFitRecord | None:
    """Select and factor the best candidate box for one cut leaf (Section 2)."""
    if oversampled:
        return _fit_single_cut_leaf_oversampled(
            leaf_idx,
            piece,
            node_query_fn,
            outside_leaf_nodes,
            body_scale,
            max_degree=max_degree,
            allow_nodal_correction=allow_nodal_correction,
            fast_test_directions=fast_test_directions,
            target_tol=target_tol,
        )
    if len(piece.points) == 0 or piece.volume <= 0.0:
        return None
    w_sqrt = np.sqrt(piece.weights)
    witness_dirs: list[int] = []
    best_fallback: (
        tuple[
            float,
            int,
            int,
            np.ndarray,
            np.ndarray,
            np.ndarray,
            np.ndarray,
            np.ndarray,
            float,
            float,
            tuple[float, float, float] | None,
        ]
        | None
    ) = None
    seen_sets: set[tuple[int, int, int]] = set()

    def _compute_s_prime(
        r_m: np.ndarray,
        bl_m: np.ndarray,
        bh_m: np.ndarray,
        d_m: int,
        iey_m: np.ndarray | None,
        ip_w_m: np.ndarray | None,
        ns_m: float,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Compute interpolated noise-gain array ``S'(n)`` for degrees ``>= 8``."""
        if iey_m is None or ip_w_m is None:
            iey_arr = _eval_interpolated_basis_on_leaf(
                piece.points, piece.leaf_lower, piece.leaf_h, bl_m, bh_m, d_m
            )
            iphi_m = sla.solve_triangular(
                r_m.T, iey_arr.T, lower=True, check_finite=False
            ).T
            del iey_arr
            ip_w_arr = iphi_m * w_sqrt[:, None]
        else:
            ip_w_arr = ip_w_m
        igram_m = _dsyrk_gram(ip_w_arr)
        sp_arr = np.full(d_m + 1, ns_m, dtype=np.float64)
        # Only degrees >= 8 experience aliasing on an 8^3 Gauss leaf
        for d_cut in range(8, d_m + 1):
            nb_d = int(_DEG_NB[d_cut])
            ev_d = _sym_largest_eig(igram_m[:nb_d, :nb_d])
            sp_arr[d_cut] = (
                piece.w_k
                * math.sqrt(ev_d)
                / (_FULL_LEAF_NOISE_UNIT * piece.leaf_h * piece.leaf_h)
            )
        return sp_arr, ip_w_arr

    def _eval_full_48_family(
        q_m: np.ndarray,
        phi_y_m: np.ndarray,
        gram_m: np.ndarray,
        node_xyz_m: np.ndarray,
        d_m: int,
    ) -> tuple[float, np.ndarray, np.ndarray, tuple[float, float, float]]:
        """Evaluate the full 48-direction test family and tail multipliers."""
        nd = len(_TEST_DIRECTIONS)
        dir_chunk = 16
        e1_chunks: list[np.ndarray] = []
        e1_exp_chunks: list[np.ndarray] = []
        e2_chunks: list[np.ndarray] = []
        q_tail_top_1: list[np.ndarray] = []
        q_tail_top_1e: list[np.ndarray] = []
        q_tail_top_2: list[np.ndarray] = []
        q_tail_sub_1: list[np.ndarray] = []
        q_tail_sub_1e: list[np.ndarray] = []
        q_tail_sub_2: list[np.ndarray] = []
        res_r1_chunks: list[np.ndarray] = []
        res_r1e_chunks: list[np.ndarray] = []
        res_r2_chunks: list[np.ndarray] = []

        s0_top, s1_top = int(_DEG_OFFS[d_m]), int(_DEG_NB[d_m])
        s0_sub, s1_sub = int(_DEG_OFFS[d_m - 1]), int(_DEG_NB[d_m - 1])
        gram_top = gram_m[s0_top:s1_top, s0_top:s1_top]
        gram_sub = gram_m[s0_sub:s1_sub, s0_sub:s1_sub]

        for d_start in range(0, nd, dir_chunk):
            dirs_c = _TEST_DIRECTIONS[d_start : d_start + dir_chunk]
            nc = len(dirs_c)
            f1_x, f2_x = _eval_test_family(
                piece, node_xyz_m, 1.0 / piece.leaf_h, body_scale, dirs_c
            )
            f1_y, f2_y = _eval_test_family(
                piece, piece.points, 1.0 / piece.leaf_h, body_scale, dirs_c
            )
            fx_c = np.concatenate([f1_x, f2_x], axis=1)
            del f1_x, f2_x
            fy_c = np.concatenate([f1_y, f2_y], axis=1)
            del f1_y, f2_y
            d_c = q_m.T @ fx_c
            err_c = phi_y_m @ d_c
            err_c -= fy_c
            err_c *= err_c
            sq_c = piece.weights @ err_c
            del err_c, fy_c
            e1_sq_c, e2_sq_c = _family_error_from_sq(
                sq_c[: 4 * nc], sq_c[4 * nc :], nc
            )
            e1_c = np.sqrt(np.maximum(e1_sq_c, 0.0))
            e2_c = np.sqrt(np.maximum(e2_sq_c, 0.0))
            e1_chunks.append(e1_c[:nc])
            e1_exp_chunks.append(e1_c[nc:])
            e2_chunks.append(e2_c)

            dt_top = d_c[s0_top:s1_top]
            qt_sq = np.sum(dt_top * (gram_top @ dt_top), axis=0)
            qt1, qt2 = _family_error_from_sq(qt_sq[: 4 * nc], qt_sq[4 * nc :], nc)
            q_tail_top_1.append(qt1[:nc])
            q_tail_top_1e.append(qt1[nc:])
            q_tail_top_2.append(qt2)

            dt_sub = d_c[s0_sub:s1_sub]
            qs_sq = np.sum(dt_sub * (gram_sub @ dt_sub), axis=0)
            qs1, qs2 = _family_error_from_sq(qs_sq[: 4 * nc], qs_sq[4 * nc :], nc)
            q_tail_sub_1.append(qs1[:nc])
            q_tail_sub_1e.append(qs1[nc:])
            q_tail_sub_2.append(qs2)

            res_tmp = q_m @ d_c
            res_tmp -= fx_c
            del fx_c
            res_tmp *= res_tmp
            res_sq_c = np.mean(res_tmp, axis=0)
            del res_tmp, d_c
            r1_c, r2_c = _family_error_from_sq(
                res_sq_c[: 4 * nc], res_sq_c[4 * nc :], nc
            )
            res_r1_chunks.append(r1_c[:nc])
            res_r1e_chunks.append(r1_c[nc:])
            res_r2_chunks.append(r2_c)

        e1_all = np.concatenate(e1_chunks + e1_exp_chunks)
        e2_all = np.concatenate(e2_chunks)
        fam_e = piece.w_k * max(float(e1_all.max()), float(e2_all.max()))
        q1_top = np.concatenate(q_tail_top_1 + q_tail_top_1e)
        q2_top = np.concatenate(q_tail_top_2)
        g_top = max(
            float(np.max(e1_all / np.sqrt(np.maximum(q1_top, 1.0e-300)))),
            float(np.max(e2_all / np.sqrt(np.maximum(q2_top, 1.0e-300)))),
        )
        q1_sub = np.concatenate(q_tail_sub_1 + q_tail_sub_1e)
        q2_sub = np.concatenate(q_tail_sub_2)
        g_sub = max(
            float(np.max(e1_all / np.sqrt(np.maximum(q1_sub, 1.0e-300)))),
            float(np.max(e2_all / np.sqrt(np.maximum(q2_sub, 1.0e-300)))),
        )
        r1_all = np.concatenate(res_r1_chunks + res_r1e_chunks)
        r2_all = np.concatenate(res_r2_chunks)
        g_r = max(
            float(np.max(e1_all / np.sqrt(np.maximum(r1_all, 1.0e-300)))),
            float(np.max(e2_all / np.sqrt(np.maximum(r2_all, 1.0e-300)))),
        )
        return fam_e, e1_all, e2_all, (g_top, g_sub, g_r)

    n_sched = len(_CANDIDATE_SCHEDULE)
    first_hi_idx = next(
        (i for i, (_, d) in enumerate(_CANDIDATE_SCHEDULE) if d >= 11), n_sched
    )
    cand_queue = list(range(n_sched))
    jumped_to_hi = False

    while cand_queue:
        cand_idx = cand_queue.pop(0)
        sides, deg = _CANDIDATE_SCHEDULE[cand_idx]
        nb = int(_DEG_NB[deg])
        box_lo, box_hi = _candidate_box_bounds(piece, sides)
        node_idx, node_xyz = node_query_fn(box_lo, box_hi)
        m = len(node_idx)
        if m < max(_MIN_FIT_NODES, nb + 20):
            continue
        sig_key = (deg, m, int(node_idx[0]) * 1315423911 ^ int(node_idx[-1]))
        if sig_key in seen_sets:
            continue
        seen_sets.add(sig_key)

        bl = node_xyz.min(axis=0)
        bh = node_xyz.max(axis=0)
        if (bh <= bl).any():
            continue

        v_mat = eval_legendre_product_basis(node_xyz, bl, bh, deg)
        # Quick witness refusal before full QR if we already saw failing directions
        if witness_dirs:
            try:
                g_norm = v_mat.T @ v_mat
                r_cho = sla.cholesky(g_norm, lower=False, check_finite=False)
                dr = np.abs(np.diag(r_cho))
                if float(dr.min()) > 3.0e-7 * float(dr.max()):
                    d_w = _TEST_DIRECTIONS[witness_dirs]
                    f1_x, f2_x = _eval_test_family(
                        piece, node_xyz, 1.0 / piece.leaf_h, body_scale, d_w
                    )
                    f1_y, f2_y = _eval_test_family(
                        piece, piece.points, 1.0 / piece.leaf_h, body_scale, d_w
                    )
                    fx_all = np.concatenate([f1_x, f2_x], axis=1)
                    fy_all = np.concatenate([f1_y, f2_y], axis=1)
                    c_w = sla.cho_solve(
                        (r_cho, False), v_mat.T @ fx_all, check_finite=False
                    )
                    # One refinement step
                    c_w += sla.cho_solve(
                        (r_cho, False),
                        v_mat.T @ (fx_all - v_mat @ c_w),
                        check_finite=False,
                    )
                    ey_w = eval_legendre_product_basis(piece.points, bl, bh, deg)
                    err_w = ey_w @ c_w - fy_all
                    sq_w = piece.weights @ (err_w * err_w)
                    nw = len(d_w)
                    e1_w, e2_w = _family_error_from_sq(
                        sq_w[: 4 * nw], sq_w[4 * nw :], nw
                    )
                    if (
                        piece.w_k
                        * math.sqrt(max(float(e1_w.max()), float(e2_w.max())))
                        > _FIT_TOLERANCE * 1.001
                    ):
                        continue
            except np.linalg.LinAlgError:
                pass

        factored = _qr_factor_design(v_mat)
        del v_mat
        if factored is None:
            continue
        q_mat, r_mat, s_ratio = factored

        ey = eval_legendre_product_basis(piece.points, bl, bh, deg)
        phi_y = sla.solve_triangular(r_mat.T, ey.T, lower=True, check_finite=False).T
        p_w = phi_y * w_sqrt[:, None]
        gram = _dsyrk_gram(p_w)
        max_eig = _sym_largest_eig(gram)
        noise_s = (
            piece.w_k
            * math.sqrt(max_eig)
            / (_FULL_LEAF_NOISE_UNIT * piece.leaf_h * piece.leaf_h)
        )
        if noise_s > _MAX_NOISE_GAIN:
            continue

        # Only compute interpolated S'(deg) during selection if explicitly requested
        iey_cached: np.ndarray | None = None
        ip_w_cached: np.ndarray | None = None
        if enforce_sprime_on_select:
            iey_loc = _eval_interpolated_basis_on_leaf(
                piece.points, piece.leaf_lower, piece.leaf_h, bl, bh, deg
            )
            iphi_y = sla.solve_triangular(
                r_mat.T, iey_loc.T, lower=True, check_finite=False
            ).T
            ip_w_loc = iphi_y * w_sqrt[:, None]
            iey_cached = iey_loc
            ip_w_cached = ip_w_loc
            igram_full = _dsyrk_gram(ip_w_loc)
            ev_full = _sym_largest_eig(igram_full)
            sp_deg = (
                piece.w_k
                * math.sqrt(ev_full)
                / (_FULL_LEAF_NOISE_UNIT * piece.leaf_h * piece.leaf_h)
            )
            if sp_deg > _MAX_NOISE_GAIN:
                continue

        # Fast 8-direction screening before full 48-direction family evaluation
        screen_dirs = _TEST_DIRECTIONS[::6]
        ns = len(screen_dirs)
        s1_x, s2_x = _eval_test_family(
            piece, node_xyz, 1.0 / piece.leaf_h, body_scale, screen_dirs
        )
        s1_y, s2_y = _eval_test_family(
            piece, piece.points, 1.0 / piece.leaf_h, body_scale, screen_dirs
        )
        sx_all = np.concatenate([s1_x, s2_x], axis=1)
        sy_all = np.concatenate([s1_y, s2_y], axis=1)
        ds_fam = q_mat.T @ sx_all
        es_fam = phi_y @ ds_fam - sy_all
        sqs = piece.weights @ (es_fam * es_fam)
        es1_sq, es2_sq = _family_error_from_sq(sqs[: 4 * ns], sqs[4 * ns :], ns)
        screen_err = piece.w_k * math.sqrt(
            max(float(es1_sq.max()), float(es2_sq.max()), 0.0)
        )
        if screen_err > _FIT_TOLERANCE:
            w_loc = (
                int(np.argmax(es1_sq)) % ns
                if float(es1_sq.max()) >= float(es2_sq.max())
                else int(np.argmax(es2_sq))
            )
            w_dir = 6 * w_loc
            witness_dirs = [w for w in witness_dirs if w != w_dir] + [w_dir]
            witness_dirs = witness_dirs[-3:]
            if best_fallback is None or screen_err < best_fallback[0]:
                best_fallback = (
                    screen_err,
                    cand_idx,
                    deg,
                    bl,
                    bh,
                    node_idx,
                    node_xyz,
                    r_mat,
                    s_ratio,
                    noise_s,
                    None,
                )
            # Box 0 well-conditioned but degree-9 approximation failed: try
            # degree-11/12 candidates before larger degree-9 boxes.
            if cand_idx == 0 and not jumped_to_hi and first_hi_idx < n_sched:
                jumped_to_hi = True
                hi_part = [i for i in cand_queue if i >= first_hi_idx]
                lo_part = [i for i in cand_queue if i < first_hi_idx]
                cand_queue = hi_part + lo_part
            continue

        # Full 48-direction family error test (only for candidates passing screen)
        fam_err, e1, e2, g_mults = _eval_full_48_family(
            q_mat, phi_y, gram, node_xyz, deg
        )
        if fam_err <= _FIT_TOLERANCE:
            s_prime, ip_w = _compute_s_prime(
                r_mat, bl, bh, deg, iey_cached, ip_w_cached, noise_s
            )
            return _finalize_fit_record(
                leaf_idx=leaf_idx,
                deg=deg,
                cand_idx=cand_idx,
                bl=bl,
                bh=bh,
                node_idx=node_idx,
                node_xyz=node_xyz,
                r_mat=r_mat,
                s_ratio=s_ratio,
                noise_s=noise_s,
                s_prime=s_prime,
                fam_err=fam_err,
                leaf_geo=False,
                g_mults=g_mults,
                piece=piece,
                ip_w=ip_w,
                outside_leaf_nodes=outside_leaf_nodes,
            )

        if best_fallback is None or fam_err < best_fallback[0]:
            best_fallback = (
                fam_err,
                cand_idx,
                deg,
                bl,
                bh,
                node_idx,
                node_xyz,
                r_mat,
                s_ratio,
                noise_s,
                g_mults,
            )
        # Box 0 well-conditioned but degree-9 approximation failed: jump to deg 11+
        if cand_idx == 0 and not jumped_to_hi and first_hi_idx < n_sched:
            jumped_to_hi = True
            hi_part = [i for i in cand_queue if i >= first_hi_idx]
            lo_part = [i for i in cand_queue if i < first_hi_idx]
            cand_queue = hi_part + lo_part
        # Update 3-direction witness list
        nd = len(_TEST_DIRECTIONS)
        worst_d = (
            int(np.argmax(e1)) % nd
            if float(e1.max()) >= float(e2.max())
            else int(np.argmax(e2))
        )
        witness_dirs = [w for w in witness_dirs if w != worst_d] + [worst_d]
        witness_dirs = witness_dirs[-3:]

    if best_fallback is None:
        return None
    (
        fam_err,
        cand_idx,
        deg,
        bl,
        bh,
        node_idx,
        node_xyz,
        r_mat,
        s_ratio,
        noise_s,
        g_mults_opt,
    ) = best_fallback
    if g_mults_opt is None:
        v_fb = eval_legendre_product_basis(node_xyz, bl, bh, deg)
        q_fb = sla.solve_triangular(
            r_mat.T, v_fb.T, lower=True, check_finite=False
        ).T
        del v_fb
        ey_fb = eval_legendre_product_basis(piece.points, bl, bh, deg)
        phi_y_fb = sla.solve_triangular(
            r_mat.T, ey_fb.T, lower=True, check_finite=False
        ).T
        gram_fb = _dsyrk_gram(phi_y_fb * w_sqrt[:, None])
        fam_err, _, _, g_mults = _eval_full_48_family(
            q_fb, phi_y_fb, gram_fb, node_xyz, deg
        )
    else:
        g_mults = g_mults_opt
    s_prime, ip_w = _compute_s_prime(r_mat, bl, bh, deg, None, None, noise_s)
    return _finalize_fit_record(
        leaf_idx=leaf_idx,
        deg=deg,
        cand_idx=cand_idx,
        bl=bl,
        bh=bh,
        node_idx=node_idx,
        node_xyz=node_xyz,
        r_mat=r_mat,
        s_ratio=s_ratio,
        noise_s=noise_s,
        s_prime=s_prime,
        fam_err=fam_err,
        leaf_geo=True,
        g_mults=g_mults,
        piece=piece,
        ip_w=ip_w,
        outside_leaf_nodes=outside_leaf_nodes,
    )


def _finalize_fit_record(
    *,
    leaf_idx: int,
    deg: int,
    cand_idx: int,
    bl: np.ndarray,
    bh: np.ndarray,
    node_idx: np.ndarray,
    node_xyz: np.ndarray,
    r_mat: np.ndarray,
    s_ratio: float,
    noise_s: float,
    s_prime: np.ndarray,
    fam_err: float,
    leaf_geo: bool,
    g_mults: tuple[float, float, float],
    piece: CutPieceGeometry,
    ip_w: np.ndarray,
    outside_leaf_nodes: np.ndarray,
    node_correction_high: np.ndarray | None = None,
    oversampled_quotient: float | None = None,
    phi_top_r: np.ndarray | None = None,
    phi_sub_r: np.ndarray | None = None,
    igram: np.ndarray | None = None,
) -> CutCellFitRecord:
    """Precompute compact per-degree QR factors, noise gains, and exterior growth."""
    # Compact per-degree R-factors: ||R_l d_l||_2 == ||ip_w[:, s0:s1] d_l||_2
    deg_r: list[np.ndarray] = []
    for ell in range(deg + 1):
        s0, s1 = int(_DEG_OFFS[ell]), int(_DEG_NB[ell])
        blk = ip_w[:, s0:s1]
        g_blk = None if igram is None else igram[s0:s1, s0:s1]
        deg_r.append(_gram_cholesky_or_qr(blk, g_blk))

    # s_n = (sum_{l<=n} w_K^2 ||W^{1/2} I Phi_l||_F^2)^{1/2}
    col_sq = np.sum(ip_w * ip_w, axis=0)
    deg_sq = np.array(
        [
            float(np.sum(col_sq[int(_DEG_OFFS[ell]) : int(_DEG_NB[ell])]))
            for ell in range(deg + 1)
        ],
        dtype=np.float64,
    )
    s_n = piece.w_k * np.sqrt(np.cumsum(deg_sq))

    # g_n = max_{y in outside nodes of leaf} ||Phi_{<=n}(y)||_2
    g_n = np.zeros(deg + 1, dtype=np.float64)
    if len(outside_leaf_nodes) > 0:
        eo = eval_legendre_product_basis(outside_leaf_nodes, bl, bh, deg)
        phi_o = sla.solve_triangular(r_mat.T, eo.T, lower=True, check_finite=False).T
        phi_o_sq = phi_o * phi_o
        offs = _DEG_OFFS[: deg + 1]
        deg_o_sq = np.add.reduceat(phi_o_sq, offs, axis=1)
        g_n = np.sqrt(np.cumsum(deg_o_sq, axis=1)).max(axis=0)

    r_packed = _pack_upper_tri(r_mat)

    return CutCellFitRecord(
        leaf_index=leaf_idx,
        degree=deg,
        candidate_index=cand_idx,
        box_lower=bl,
        box_upper=bh,
        node_indices=node_idx,
        node_coords=node_xyz,
        _r_tri_packed=r_packed,
        singular_ratio=s_ratio,
        noise_gain_s=noise_s,
        s_prime_by_deg=s_prime,
        fam_error=fam_err,
        leaf_geo=leaf_geo,
        tail_multipliers=g_mults,
        w_k=piece.w_k,
        volume=piece.volume,
        share=piece.share,
        piece=piece,
        phi_interp_degree_r=tuple(deg_r),
        s_n_by_deg=s_n,
        g_n_outside_by_deg=g_n,
        node_correction_high=node_correction_high,
        oversampled_quotient=oversampled_quotient,
        phi_top_r=phi_top_r,
        phi_sub_r=phi_sub_r,
    )


def select_ordinary_leaf_degree(
    fit: CutCellFitRecord,
    d_full: np.ndarray,
    a_l: np.ndarray,
    sig: float,
    sw: float,
    *,
    min_degree: int = 3,
    max_sprime: float = _MAX_NOISE_GAIN,
) -> tuple[int, float, float]:
    """Select truncation degree ``n in [min_degree, N]`` for an ordinary cut leaf.

    Implements Section 3:

    .. math::

       \\operatorname{cost}(n) = \\sum_{\\ell > n} t_\\ell P_\\ell
       + \\sigma s_n + 1.5 \\times 10^{-6} h^2 \\sigma_w g_n,

    where :math:`t_\\ell = 0` for :math:`a_\\ell \\le 4\\sigma^2` else
    :math:`\\sqrt{1 - \\sigma^2 / a_\\ell}`,
    :math:`P_\\ell = w_K \\|W^{1/2} I \\Phi_\\ell d_\\ell\\|_2`, and degrees
    :math:`n \\ge 8` are admissible only if :math:`S'(n) \\le 10`. Ties prefer
    the larger degree.

    Returns ``(chosen_degree, best_cost, dropped_signal)``.
    """
    deg = fit.degree
    sig2 = sig * sig
    t_factor = np.where(
        a_l <= 4.0 * sig2,
        0.0,
        np.sqrt(np.maximum(1.0 - sig2 / np.maximum(a_l, 1.0e-300), 0.0)),
    )
    p_l = np.zeros(deg + 1, dtype=np.float64)
    for ell in range(deg + 1):
        s0, s1 = int(_DEG_OFFS[ell]), int(_DEG_NB[ell])
        p_l[ell] = fit.w_k * float(
            np.linalg.norm(fit.phi_interp_degree_r[ell] @ d_full[s0:s1])
        )
    weighted_p = t_factor * p_l
    dropped = np.cumsum(weighted_p[::-1])[::-1] - weighted_p
    h2 = fit.piece.leaf_h * fit.piece.leaf_h

    best_n = min_degree
    best_cost = math.inf
    for n in range(deg, min_degree - 1, -1):
        if n >= 8 and fit.s_prime_by_deg[n] > max_sprime:
            continue
        cost = (
            float(dropped[n])
            + sig * float(fit.s_n_by_deg[n])
            + 1.5e-6 * h2 * sw * float(fit.g_n_outside_by_deg[n])
        )
        if cost < best_cost:
            best_cost = cost
            best_n = n
    return best_n, best_cost, float(dropped[best_n])
