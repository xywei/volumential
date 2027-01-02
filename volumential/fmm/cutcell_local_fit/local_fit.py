# SPDX-License-Identifier: MIT
"""Cut-leaf piece quadrature, local least-squares fit, and degree selection."""

from __future__ import annotations

import math
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

import numpy as np
from scipy import linalg as sla

from volumential.fmm._cutcell_core.basis import (
    _CANDIDATE_SCHEDULE,
    _DEG_N_L,
    _DEG_NB,
    _DEG_OFFS,
    _DTPSV,
    _DTRCON,  # noqa: F401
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
    _double_zero_potential_scale,  # noqa: F401
    _dsyrk_gram,
    _eval_interpolated_basis_on_leaf,
    _eval_poly_on_leaf_nodes,
    _eval_test_family,
    _factor_design_fast,
    _family_error_from_sq,
    _gram_cholesky_or_qr,
    _interp_leaf_nodes_to_points,
    _leaf_interpolation_matrix,
    _pack_upper_tri,
    _qr_factor_design,
    _solve_corrected_node_offsets,
    _sym_largest_eig,
    _tril_indices_cached,  # noqa: F401
    _unpack_upper_tri,
    candidate_box_schedule,
    eval_legendre_product_basis,
)
from volumential.fmm.cutcell_local_fit._local_fit_sampling import (
    CutPieceGeometry,
    _candidate_box_bounds,
    _certify_simple_connectivity,  # noqa: F401
    _vectorized_line_intervals,  # noqa: F401
    compute_cut_piece,  # noqa: F401
    filter_connected_samples,  # noqa: F401
)
from volumential.mesh._uniform_boxes import BOX_NODES as _BOX_NODES


def _r_solve_t(r_mat: np.ndarray, mat: np.ndarray) -> np.ndarray:
    return sla.solve_triangular(r_mat.T, mat.T, lower=True, check_finite=False).T


@dataclass
class CutCellFitRecord:
    """Geometry-only stored least-squares fit for a single cut leaf."""

    leaf_index: int
    degree: int
    candidate_index: int
    box_lower: np.ndarray
    box_upper: np.ndarray
    node_indices: np.ndarray
    node_coords: np.ndarray
    _r_tri_packed: np.ndarray
    singular_ratio: float
    noise_gain_s: float
    s_prime_by_deg: np.ndarray
    fam_error: float
    leaf_geo: bool
    tail_multipliers: tuple[float, float, float]
    w_k: float
    volume: float
    share: float
    piece: CutPieceGeometry
    phi_interp_degree_r: tuple[np.ndarray, ...]
    s_n_by_deg: np.ndarray
    g_n_outside_by_deg: np.ndarray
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
        return np.asarray((_basis_exponents(self.degree)[0] >= 8).any(1), bool)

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
        """Evaluate stored ``512`` Gauss node values on this cut leaf."""
        vals = _eval_poly_on_leaf_nodes(
            coeffs, self.degree, self.box_lower, self.box_upper,
            self.piece.leaf_lower, self.piece.leaf_h,
        )
        if apply_correction and self.node_correction_high is not None:
            c_hi = np.asarray(coeffs[: self.n_basis], float)[self.high_axis_mask]
            vals = vals + self.node_correction_high @ c_hi
        return vals

    def _interpolated_basis_on_piece(self) -> np.ndarray:
        iey = _eval_interpolated_basis_on_leaf(
            self.piece.points, self.piece.leaf_lower, self.piece.leaf_h,
            self.box_lower, self.box_upper, self.degree,
        )
        if self.node_correction_high is not None and len(self.piece.points) > 0:
            iey = iey.copy()
            iey[:, self.high_axis_mask] += (
                _leaf_interpolation_matrix(
                    self.piece.leaf_lower, self.piece.leaf_h, self.piece.points
                )
                @ self.node_correction_high
            )
        return iey

    @property
    def phi_interp_weighted(self) -> np.ndarray:
        """Weighted interpolated orthonormal basis ``sqrt(W_K) I_K Phi(Y_K)``."""
        return _r_solve_t(
            self.r_tri, self._interpolated_basis_on_piece()
        ) * np.sqrt(self.piece.weights)[:, None]

    @property
    def phi_alias_weighted(self) -> np.ndarray:
        """Weighted aliasing block ``sqrt(W_K) (I_K E_hi - E_hi)``."""
        hi = int(_DEG_OFFS[8])
        if self.degree < 8:
            return np.zeros((len(self.piece.points), 0), dtype=np.float64)
        ey = eval_legendre_product_basis(
            self.piece.points, self.box_lower, self.box_upper, self.degree
        )
        return (
            self._interpolated_basis_on_piece()[:, hi:] - ey[:, hi:]
        ) * np.sqrt(self.piece.weights)[:, None]

    def solve_source(self, f_flat: np.ndarray, *, passes: int = 3) -> tuple[
        np.ndarray, np.ndarray, float, float, np.ndarray, float
    ]:
        """Apply the stored QR triangle to nodal data with iterative refinement."""
        y_data, nb = f_flat[self.node_indices], self.n_basis
        m, v_mat = len(y_data), self.design_v
        c, d, res, rms = np.zeros(nb), np.zeros(nb), y_data.copy(), 0.0
        n_p = max(1, int(passes))
        for it in range(n_p):
            if it > 0:
                res = y_data - v_mat @ c
            rms = math.sqrt(float(np.dot(res, res)) / float(max(m, 1)))
            ys = _DTPSV(
                nb, self._r_tri_packed, v_mat.T @ res, lower=0, trans=1, diag=0
            )
            d += ys
            c += _DTPSV(nb, self._r_tri_packed, ys, lower=0, trans=0, diag=0)
            if 1 <= it < n_p - 1 and float(np.dot(ys, ys)) <= 1e-26 * max(
                float(np.dot(d, d)), 1e-30
            ):
                break
        res_f = y_data - v_mat @ c
        dof = max(m - nb, 1)
        sig2, deg = float(np.dot(res_f, res_f)) / float(dof), self.degree
        a_l = (
            np.add.reduceat(d * d, _DEG_OFFS[: deg + 1])
            / _DEG_N_L[: deg + 1].astype(np.float64)
        )
        top = max(float(a_l[deg]), float(a_l[max(deg - 1, 0)]))
        bot = max(float(a_l[max(deg - 2, 0)]), float(a_l[max(deg - 3, 0)]))
        rat = math.sqrt(min(top / max(bot, 1e-300), 1.0))
        tail_x = sum(
            ((deg + j + 1) * (deg + j + 2) / 2.0) * top * (rat**j)
            for j in range(1, 5)
        )
        return (
            c, d, math.sqrt(max(sig2, 0.0)),
            math.sqrt(max(sig2 - 0.1 * tail_x / float(dof), 0.0)), a_l, rms,
        )

    def truncated_coefficients(self, d_full: np.ndarray, degree: int) -> np.ndarray:
        """Return basis coefficients for the polynomial truncated to *degree*."""
        nb_n = int(_DEG_NB[degree])
        out = np.zeros(self.n_basis, dtype=np.float64)
        out[:nb_n] = _DTPSV(
            nb_n, self._r_tri_packed[: nb_n * (nb_n + 1) // 2], d_full[:nb_n],
            lower=0, trans=0, diag=0,
        )
        return out

    def compute_eta(
        self, c_full: np.ndarray, d_full: np.ndarray, rms: float
    ) -> float:
        """Compute the Section 2 Step 8 leaf error estimate ``eta``."""
        if self.volume <= 0.0 or len(self.piece.points) == 0:
            return 0.0
        deg, sw = self.degree, np.sqrt(self.piece.weights)
        s0, s1 = int(_DEG_OFFS[deg]), int(_DEG_NB[deg])
        m0, m1 = int(_DEG_OFFS[deg - 1]), int(_DEG_NB[deg - 1])
        hi, ey_full = int(_DEG_OFFS[8]), None
        if self.phi_top_r is not None and self.phi_sub_r is not None:
            norm_n = float(np.linalg.norm(self.phi_top_r @ d_full[s0:s1]))
            norm_nm1 = float(np.linalg.norm(self.phi_sub_r @ d_full[m0:m1]))
        else:
            ey_full = eval_legendre_product_basis(
                self.piece.points, self.box_lower, self.box_upper, deg
            )
            phi_y = _r_solve_t(self.r_tri, ey_full)
            norm_n = float(np.linalg.norm(sw * (phi_y[:, s0:s1] @ d_full[s0:s1])))
            norm_nm1 = float(
                np.linalg.norm(sw * (phi_y[:, m0:m1] @ d_full[m0:m1]))
            )
        g_n, g_nm1, g_r = self.tail_multipliers
        alias = 0.0
        if deg >= 8 and hi < len(c_full):
            c_hi = np.zeros_like(c_full)
            c_hi[hi:] = c_full[hi:]
            hi_nodes = _eval_poly_on_leaf_nodes(
                c_hi, deg, self.box_lower, self.box_upper,
                self.piece.leaf_lower, self.piece.leaf_h,
            )
            if self.node_correction_high is not None:
                hi_nodes = (
                    hi_nodes + self.node_correction_high
                    @ c_full[: self.n_basis][self.high_axis_mask]
                )
            iey_c = _interp_leaf_nodes_to_points(
                hi_nodes, self.piece.leaf_lower, self.piece.leaf_h,
                self.piece.points,
            )
            if ey_full is None:
                ey_full = eval_legendre_product_basis(
                    self.piece.points, self.box_lower, self.box_upper, deg
                )
            diff_a = iey_c - ey_full[:, hi:] @ c_full[hi:]
            alias = float(np.linalg.norm(sw * diff_a))
        return self.w_k * (
            1.5 * max(g_n * norm_n, g_nm1 * norm_nm1, g_r * rms) + alias
        )


def _max_tail_ratio(
    e1: np.ndarray, e2: np.ndarray, q1: np.ndarray, q2: np.ndarray
) -> float:
    return max(
        float(np.max(e1 / np.sqrt(np.maximum(q1, 1e-300)))),
        float(np.max(e2 / np.sqrt(np.maximum(q2, 1e-300)))),
    )


def _eval_fam_cat(
    piece: CutPieceGeometry, pts: np.ndarray, k_val: float, body_scale: float,
    dirs: np.ndarray,
) -> np.ndarray:
    return np.concatenate(_eval_test_family(piece, pts, k_val, body_scale, dirs), 1)


def _s_prime_from_igram(
    igram: np.ndarray, deg: int, w_k: float, noise_denom: float, base_s: float,
    *, include_top: bool = True,
) -> np.ndarray:
    sp = np.full(deg + 1, base_s, dtype=np.float64)
    for d in range(8, deg + int(include_top)):
        nb_d = int(_DEG_NB[d])
        sp[d] = w_k * math.sqrt(_sym_largest_eig(igram[:nb_d, :nb_d])) / noise_denom
    return sp


def _fam_err_vecs(sq: np.ndarray, nd: int) -> tuple[np.ndarray, np.ndarray]:
    e1, e2 = _family_error_from_sq(sq[: 4 * nd], sq[4 * nd :], nd)
    return np.sqrt(np.maximum(e1, 0.0)), np.sqrt(np.maximum(e2, 0.0))


def _cho_refine(
    r_u: np.ndarray, v_mat: np.ndarray, rhs: np.ndarray
) -> np.ndarray:
    c = sla.cho_solve((r_u, False), v_mat.T @ rhs, check_finite=False)
    return c + sla.cho_solve(
        (r_u, False), v_mat.T @ (rhs - v_mat @ c), check_finite=False
    )


def _query_cand_nodes(
    piece: CutPieceGeometry, sides: tuple[float, float, float], deg: int,
    node_query_fn: Callable[
        [np.ndarray, np.ndarray], tuple[np.ndarray, np.ndarray]
    ],
    seen: set[tuple[Any, ...]], *, min_m: int, cap_m: int | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray] | None:
    node_idx, node_xyz = node_query_fn(*_candidate_box_bounds(piece, sides))
    m = len(node_idx)
    if m < min_m:
        return None
    if cap_m is not None and m > cap_m:
        pick = np.linspace(0, m - 1, cap_m, dtype=np.int64)
        node_idx, node_xyz, m = node_idx[pick], node_xyz[pick], cap_m
    sk = (deg, m, int(node_idx[0]), int(node_idx[-1]), int(node_idx.sum()))
    if sk in seen:
        return None
    seen.add(sk)
    bl, bh = node_xyz.min(axis=0), node_xyz.max(axis=0)
    if (bh <= bl).any():
        return None
    return (
        node_idx, node_xyz, bl, bh,
        eval_legendre_product_basis(node_xyz, bl, bh, deg),
    )


def _fit_single_cut_leaf_oversampled(
    leaf_idx: int, piece: CutPieceGeometry,
    node_query_fn: Callable[
        [np.ndarray, np.ndarray], tuple[np.ndarray, np.ndarray]
    ],
    outside_leaf_nodes: np.ndarray, body_scale: float, *,
    max_degree: int | None = None, allow_nodal_correction: bool = True,
    fast_test_directions: bool = True, target_tol: float | None = None,
) -> CutCellFitRecord | None:
    if len(piece.points) == 0 or piece.volume <= 0.0:
        return None
    w_sqrt = np.sqrt(piece.weights)
    dirs = _TEST_DIRECTIONS_12 if fast_test_directions else _TEST_DIRECTIONS
    nd, md = len(dirs), (12 if max_degree is None else int(max_degree))
    k_h = 1.0 if md <= 7 else (1.25 if md <= 9 else _OVERSAMPLED_TEST_KH)
    k_test = k_h / piece.leaf_h
    leaf_xyz = piece.leaf_lower[None, :] + piece.leaf_h * _BOX_NODES
    fy_all = _eval_fam_cat(piece, piece.points, k_test, body_scale, dirs)
    fn_all = _eval_fam_cat(piece, leaf_xyz, k_test, body_scale, dirs)
    a_mat = _leaf_interpolation_matrix(
        piece.leaf_lower, piece.leaf_h, piece.points
    )
    e1_x, e2_x = _fam_err_vecs(piece.weights @ ((a_mat @ fn_all - fy_all) ** 2), nd)
    del fn_all
    floor = 1e-10 if target_tol is None else max(50.0 * float(target_tol), 1e-10)
    err_lim = np.maximum(
        _OVERSAMPLED_SLACK * piece.w_k * np.concatenate([e1_x, e2_x]) + 1e-12, floor
    )
    cho_st: tuple[np.ndarray, bool] | None = None
    sched = (
        _OVERSAMPLED_CANDIDATE_SCHEDULE if max_degree is None
        else candidate_box_schedule(oversampled=True, max_degree=max_degree)
    )
    best_fb: tuple[tuple[int, float], dict[str, Any]] | None = None
    seen: set[tuple[Any, ...]] = set()
    noise_denom = _FULL_LEAF_NOISE_UNIT * piece.leaf_h * piece.leaf_h

    def _build_rec(st: dict[str, Any], *, leaf_geo: bool) -> CutCellFitRecord:
        deg, bl, bh = int(st["deg"]), st["bl"], st["bh"]
        r_m, igram, at_p = st["r_mat"], st["igram"], st["at_piece"]
        c_f, d_f, ns = st["c_fam"], st["d_fam"], float(st["ns"])
        sp = _s_prime_from_igram(
            igram, deg, piece.w_k, noise_denom, ns, include_top=False
        )
        p_w = _r_solve_t(r_m, at_p) * w_sqrt[:, None]
        e1_p, e2_p = _fam_err_vecs(
            piece.weights @ ((at_p @ c_f - fy_all) ** 2), nd
        )
        s0_t, s1_t = int(_DEG_OFFS[deg]), int(_DEG_NB[deg])
        s0_s, s1_s = int(_DEG_OFFS[deg - 1]), int(_DEG_NB[deg - 1])
        p_top, p_sub = p_w[:, s0_t:s1_t], p_w[:, s0_s:s1_s]
        g_tm, g_sm = p_top.T @ p_top, p_sub.T @ p_sub
        q_m, fx_a, n_xyz = st["q_mat"], st["fx_all"], st["node_xyz"]
        res_t = (
            (q_m @ d_f - fx_a) if q_m is not None
            else (eval_legendre_product_basis(n_xyz, bl, bh, deg) @ c_f - fx_a)
        )
        g_m = tuple(
            _max_tail_ratio(
                e1_p, e2_p, *_family_error_from_sq(arr[: 4 * nd], arr[4 * nd :], nd)
            )
            for arr in (
                np.sum(d_f[s0_t:s1_t] * (g_tm @ d_f[s0_t:s1_t]), axis=0),
                np.sum(d_f[s0_s:s1_s] * (g_sm @ d_f[s0_s:s1_s]), axis=0),
                np.mean(res_t * res_t, axis=0),
            )
        )
        return _finalize_fit_record(
            leaf_idx=leaf_idx, deg=deg, cand_idx=int(st["cand_idx"]), bl=bl, bh=bh,
            node_idx=st["node_idx"], node_xyz=n_xyz, r_mat=r_m,
            s_ratio=float(st["s_ratio"]), noise_s=ns, s_prime=sp,
            fam_err=float(st["fam_err_max"]), leaf_geo=leaf_geo,
            g_mults=(g_m[0], g_m[1], g_m[2]), piece=piece, ip_w=st["ip_w"],
            outside_leaf_nodes=outside_leaf_nodes,
            node_correction_high=st["corr_high"],
            oversampled_quotient=float(st["quotient"]),
            phi_top_r=_gram_cholesky_or_qr(p_top, g_tm),
            phi_sub_r=_gram_cholesky_or_qr(p_sub, g_sm), igram=igram,
        )

    for ci, (sides, deg) in enumerate(sched):
        if best_fb is not None and best_fb[0][0] == 1 and (
            (
                ci >= 1 and best_fb[1]["cand_idx"] == 0
                and float(best_fb[1]["ns"]) <= 5.0
            )
            or ci >= 4
        ):
            break
        nb = int(_DEG_NB[deg])
        min_m = (
            min(_MIN_FIT_NODES, nb + 20) if deg <= 7
            else max(_MIN_FIT_NODES, nb + 20)
        )
        cand = _query_cand_nodes(
            piece, sides, deg, node_query_fn, seen,
            min_m=min_m, cap_m=(max(6 * nb, 2560) if ci >= 8 else None),
        )
        if cand is None:
            continue
        node_idx, node_xyz, bl, bh, v_mat = cand
        if (fac := _factor_design_fast(v_mat)) is None:
            continue
        q_mat, r_mat, s_ratio = fac
        fx_all = _eval_fam_cat(piece, node_xyz, k_test, body_scale, dirs)
        if q_mat is not None:
            d_fam = q_mat.T @ fx_all
            c_fam = sla.solve_triangular(
                r_mat, d_fam, lower=False, check_finite=False
            )
        else:
            c_fam = _cho_refine(r_mat, v_mat, fx_all)
            d_fam = r_mat @ c_fam
        del v_mat
        iey_p = _eval_interpolated_basis_on_leaf(
            piece.points, piece.leaf_lower, piece.leaf_h, bl, bh, deg
        )
        at_piece = at_nodes = None
        hi_m = np.asarray((_basis_exponents(deg)[0] >= 8).any(axis=1), dtype=bool)
        opts = (False, True) if (allow_nodal_correction and hi_m.any()) else (False,)
        for corr in opts:
            if not corr:
                iey_u, corr_h = iey_p, None
            else:
                if at_nodes is None:
                    at_nodes = eval_legendre_product_basis(leaf_xyz, bl, bh, deg)
                if at_piece is None:
                    at_piece = eval_legendre_product_basis(
                        piece.points, bl, bh, deg
                    )
                corr_h, cho_st = _solve_corrected_node_offsets(
                    a_mat, piece.weights, at_nodes[:, hi_m], at_piece[:, hi_m],
                    cho_factor_pair=cho_st,
                )
                iey_u = iey_p.copy()
                iey_u[:, hi_m] += a_mat @ corr_h
            e1_s, e2_s = _fam_err_vecs(
                piece.weights @ ((iey_u @ c_fam - fy_all) ** 2), nd
            )
            ev = piece.w_k * np.concatenate([e1_s, e2_s])
            fam_max, quot = float(ev.max()), float(np.max(ev / err_lim))
            if (not corr) and quot > 1.0 and len(opts) > 1:
                continue
            ip_w = _r_solve_t(r_mat, iey_u) * w_sqrt[:, None]
            igram = ip_w.T @ ip_w
            ns = piece.w_k * math.sqrt(_sym_largest_eig(igram)) / noise_denom
            ok = ns <= _MAX_NOISE_GAIN and quot <= 1.0
            key = (1, fam_max) if ns <= _MAX_NOISE_GAIN else (2, ns)
            if ok or best_fb is None or key < best_fb[0]:
                if at_piece is None:
                    at_piece = eval_legendre_product_basis(
                        piece.points, bl, bh, deg
                    )
                st = {
                    "cand_idx": ci, "deg": deg, "bl": bl, "bh": bh,
                    "node_idx": node_idx, "node_xyz": node_xyz, "q_mat": q_mat,
                    "r_mat": r_mat, "s_ratio": s_ratio, "ns": ns,
                    "fam_err_max": fam_max, "quotient": quot, "fx_all": fx_all,
                    "c_fam": c_fam, "d_fam": d_fam, "at_piece": at_piece,
                    "ip_w": ip_w, "igram": igram, "corr_high": corr_h,
                }
                if ok:
                    return _build_rec(st, leaf_geo=False)
                best_fb = (key, st)
    return None if best_fb is None else _build_rec(best_fb[1], leaf_geo=True)


def _fit_single_cut_leaf(
    leaf_idx: int, piece: CutPieceGeometry,
    node_query_fn: Callable[
        [np.ndarray, np.ndarray], tuple[np.ndarray, np.ndarray]
    ],
    outside_leaf_nodes: np.ndarray, body_scale: float, *,
    enforce_sprime_on_select: bool = False, oversampled: bool = False,
    max_degree: int | None = None, allow_nodal_correction: bool = True,
    fast_test_directions: bool = True, target_tol: float | None = None,
) -> CutCellFitRecord | None:
    """Select and factor the best candidate box for one cut leaf (Section 2)."""
    if oversampled:
        return _fit_single_cut_leaf_oversampled(
            leaf_idx, piece, node_query_fn, outside_leaf_nodes, body_scale,
            max_degree=max_degree, allow_nodal_correction=allow_nodal_correction,
            fast_test_directions=fast_test_directions, target_tol=target_tol,
        )
    if len(piece.points) == 0 or piece.volume <= 0.0:
        return None
    w_sqrt = np.sqrt(piece.weights)
    noise_denom = _FULL_LEAF_NOISE_UNIT * piece.leaf_h * piece.leaf_h
    witness: list[int] = []
    best_fb: tuple[Any, ...] | None = None
    seen: set[tuple[Any, ...]] = set()
    k_inv = 1.0 / piece.leaf_h

    def _compute_sp(r_m, bl_m, bh_m, d_m, ip_c, ns_m):
        if ip_c is None:
            iey = _eval_interpolated_basis_on_leaf(
                piece.points, piece.leaf_lower, piece.leaf_h, bl_m, bh_m, d_m
            )
            ip_a = _r_solve_t(r_m, iey) * w_sqrt[:, None]
        else:
            ip_a = ip_c
        sp = _s_prime_from_igram(
            _dsyrk_gram(ip_a), d_m, piece.w_k, noise_denom, ns_m, include_top=True
        )
        return sp, ip_a

    def _eval_48(q_m, phi_y, gram, n_xyz, d_m):
        s0_t, s1_t = int(_DEG_OFFS[d_m]), int(_DEG_NB[d_m])
        s0_s, s1_s = int(_DEG_OFFS[d_m - 1]), int(_DEG_NB[d_m - 1])
        gt, gs = gram[s0_t:s1_t, s0_t:s1_t], gram[s0_s:s1_s, s0_s:s1_s]
        bks: list[list[np.ndarray]] = [[] for _ in range(12)]
        for ds in range(0, len(_TEST_DIRECTIONS), 16):
            dc = _TEST_DIRECTIONS[ds : ds + 16]
            nc = len(dc)
            fx_c = _eval_fam_cat(piece, n_xyz, k_inv, body_scale, dc)
            fy_c = _eval_fam_cat(piece, piece.points, k_inv, body_scale, dc)
            d_c = q_m.T @ fx_c
            e1_c, e2_c = _fam_err_vecs(
                piece.weights @ ((phi_y @ d_c - fy_c) ** 2), nc
            )
            qt = np.sum(d_c[s0_t:s1_t] * (gt @ d_c[s0_t:s1_t]), axis=0)
            qs = np.sum(d_c[s0_s:s1_s] * (gs @ d_c[s0_s:s1_s]), axis=0)
            rs = np.mean((q_m @ d_c - fx_c) ** 2, axis=0)
            qt1, qt2 = _family_error_from_sq(qt[: 4 * nc], qt[4 * nc :], nc)
            qs1, qs2 = _family_error_from_sq(qs[: 4 * nc], qs[4 * nc :], nc)
            r1, r2 = _family_error_from_sq(rs[: 4 * nc], rs[4 * nc :], nc)
            for bi, arr in enumerate((
                e1_c[:nc], e1_c[nc:], e2_c, qt1[:nc], qt1[nc:], qt2,
                qs1[:nc], qs1[nc:], qs2, r1[:nc], r1[nc:], r2,
            )):
                bks[bi].append(arr)
        e1_a, e2_a = np.concatenate(bks[0] + bks[1]), np.concatenate(bks[2])
        mults = tuple(
            _max_tail_ratio(
                e1_a, e2_a, np.concatenate(bks[j] + bks[j + 1]),
                np.concatenate(bks[j + 2]),
            )
            for j in (3, 6, 9)
        )
        return (
            piece.w_k * max(float(e1_a.max()), float(e2_a.max())), e1_a, e2_a,
            (mults[0], mults[1], mults[2]),
        )

    n_sched = len(_CANDIDATE_SCHEDULE)
    first_hi = next(
        (i for i, (_, d) in enumerate(_CANDIDATE_SCHEDULE) if d >= 11), n_sched
    )
    queue, jumped = list(range(n_sched)), False
    while queue:
        ci = queue.pop(0)
        sides, deg = _CANDIDATE_SCHEDULE[ci]
        nb = int(_DEG_NB[deg])
        cand = _query_cand_nodes(
            piece, sides, deg, node_query_fn, seen,
            min_m=max(_MIN_FIT_NODES, nb + 20),
        )
        if cand is None:
            continue
        node_idx, node_xyz, bl, bh, v_mat = cand
        if witness:
            try:
                rc = sla.cholesky(v_mat.T @ v_mat, lower=False, check_finite=False)
                dr = np.abs(np.diag(rc))
                if float(dr.min()) > 3e-7 * float(dr.max()):
                    dw = _TEST_DIRECTIONS[witness]
                    fxw = _eval_fam_cat(piece, node_xyz, k_inv, body_scale, dw)
                    cw = _cho_refine(rc, v_mat, fxw)
                    fyw = _eval_fam_cat(piece, piece.points, k_inv, body_scale, dw)
                    vp = eval_legendre_product_basis(piece.points, bl, bh, deg)
                    e1w, e2w = _fam_err_vecs(
                        piece.weights @ ((vp @ cw - fyw) ** 2), len(dw)
                    )
                    if piece.w_k * max(float(e1w.max()), float(e2w.max())) > (
                        _FIT_TOLERANCE * 1.001
                    ):
                        continue
            except np.linalg.LinAlgError:
                pass
        fac = _qr_factor_design(v_mat)
        del v_mat
        if fac is None:
            continue
        q_mat, r_mat, s_ratio = fac
        ey_p = eval_legendre_product_basis(piece.points, bl, bh, deg)
        phi_y = _r_solve_t(r_mat, ey_p)
        gram = _dsyrk_gram(phi_y * w_sqrt[:, None])
        noise_s = piece.w_k * math.sqrt(_sym_largest_eig(gram)) / noise_denom
        if noise_s > _MAX_NOISE_GAIN:
            continue
        ip_c: np.ndarray | None = None
        if enforce_sprime_on_select:
            iey_s = _eval_interpolated_basis_on_leaf(
                piece.points, piece.leaf_lower, piece.leaf_h, bl, bh, deg
            )
            ip_c = _r_solve_t(r_mat, iey_s) * w_sqrt[:, None]
            sp_top = (
                piece.w_k * math.sqrt(_sym_largest_eig(_dsyrk_gram(ip_c)))
                / noise_denom
            )
            if sp_top > _MAX_NOISE_GAIN:
                continue
        s_dirs = _TEST_DIRECTIONS[::6]
        sx = _eval_fam_cat(piece, node_xyz, k_inv, body_scale, s_dirs)
        sy = _eval_fam_cat(piece, piece.points, k_inv, body_scale, s_dirs)
        es1, es2 = _fam_err_vecs(
            piece.weights @ ((phi_y @ (q_mat.T @ sx) - sy) ** 2), len(s_dirs)
        )
        s_err = piece.w_k * max(float(es1.max()), float(es2.max()))
        if s_err > _FIT_TOLERANCE and best_fb is not None and s_err >= best_fb[0]:
            wd_i = (
                int(np.argmax(es1)) % len(s_dirs)
                if float(es1.max()) >= float(es2.max())
                else int(np.argmax(es2))
            )
            wd = 6 * wd_i
            witness = ([w for w in witness if w != wd] + [wd])[-3:]
            continue
        fam_err, e1, e2, g_mults = _eval_48(q_mat, phi_y, gram, node_xyz, deg)
        if fam_err <= _FIT_TOLERANCE:
            sp, ip_w = _compute_sp(r_mat, bl, bh, deg, ip_c, noise_s)
            return _finalize_fit_record(
                leaf_idx=leaf_idx, deg=deg, cand_idx=ci, bl=bl, bh=bh,
                node_idx=node_idx, node_xyz=node_xyz, r_mat=r_mat,
                s_ratio=s_ratio, noise_s=noise_s, s_prime=sp, fam_err=fam_err,
                leaf_geo=False, g_mults=g_mults, piece=piece, ip_w=ip_w,
                outside_leaf_nodes=outside_leaf_nodes,
            )
        if best_fb is None or fam_err < best_fb[0]:
            best_fb = (
                fam_err, ci, deg, bl, bh, node_idx, node_xyz, r_mat, s_ratio,
                noise_s, g_mults,
            )
        if ci == 0 and not jumped and first_hi < n_sched:
            jumped = True
            queue = (
                [i for i in queue if i >= first_hi]
                + [i for i in queue if i < first_hi]
            )
        nd = len(_TEST_DIRECTIONS)
        wd = (
            int(np.argmax(e1)) % nd if float(e1.max()) >= float(e2.max())
            else int(np.argmax(e2))
        )
        witness = ([w for w in witness if w != wd] + [wd])[-3:]

    if best_fb is None:
        return None
    (
        fam_err, ci, deg, bl, bh, node_idx, node_xyz, r_mat, s_ratio,
        noise_s, g_mults,
    ) = best_fb
    sp, ip_w = _compute_sp(r_mat, bl, bh, deg, None, noise_s)
    return _finalize_fit_record(
        leaf_idx=leaf_idx, deg=deg, cand_idx=ci, bl=bl, bh=bh, node_idx=node_idx,
        node_xyz=node_xyz, r_mat=r_mat, s_ratio=s_ratio, noise_s=noise_s,
        s_prime=sp, fam_err=fam_err, leaf_geo=True, g_mults=g_mults, piece=piece,
        ip_w=ip_w, outside_leaf_nodes=outside_leaf_nodes,
    )


def _finalize_fit_record(
    *, leaf_idx: int, deg: int, cand_idx: int, bl: np.ndarray, bh: np.ndarray,
    node_idx: np.ndarray, node_xyz: np.ndarray, r_mat: np.ndarray, s_ratio: float,
    noise_s: float, s_prime: np.ndarray, fam_err: float, leaf_geo: bool,
    g_mults: tuple[float, float, float], piece: CutPieceGeometry, ip_w: np.ndarray,
    outside_leaf_nodes: np.ndarray, node_correction_high: np.ndarray | None = None,
    oversampled_quotient: float | None = None, phi_top_r: np.ndarray | None = None,
    phi_sub_r: np.ndarray | None = None, igram: np.ndarray | None = None,
) -> CutCellFitRecord:
    deg_r = tuple(
        _gram_cholesky_or_qr(
            ip_w[:, int(_DEG_OFFS[e]) : int(_DEG_NB[e])],
            None if igram is None else igram[
                int(_DEG_OFFS[e]) : int(_DEG_NB[e]),
                int(_DEG_OFFS[e]) : int(_DEG_NB[e]),
            ],
        )
        for e in range(deg + 1)
    )
    col_sq = np.sum(ip_w * ip_w, axis=0)
    s_n = piece.w_k * np.sqrt(
        np.cumsum(np.add.reduceat(col_sq, _DEG_OFFS[: deg + 1]))
    )
    g_n = np.zeros(deg + 1, dtype=np.float64)
    if len(outside_leaf_nodes) > 0:
        phi_o = _r_solve_t(
            r_mat, eval_legendre_product_basis(outside_leaf_nodes, bl, bh, deg)
        )
        g_n = np.sqrt(np.cumsum(
            np.add.reduceat(phi_o * phi_o, _DEG_OFFS[: deg + 1], axis=1), axis=1
        )).max(axis=0)
    return CutCellFitRecord(
        leaf_idx, deg, cand_idx, bl, bh, node_idx, node_xyz,
        _pack_upper_tri(r_mat), s_ratio, noise_s, s_prime, fam_err, leaf_geo,
        g_mults, piece.w_k, piece.volume, piece.share, piece, deg_r, s_n, g_n,
        node_correction_high, oversampled_quotient, phi_top_r, phi_sub_r,
    )


def select_ordinary_leaf_degree(
    fit: CutCellFitRecord, d_full: np.ndarray, a_l: np.ndarray, sig: float,
    sw: float, *, min_degree: int = 3, max_sprime: float = _MAX_NOISE_GAIN,
) -> tuple[int, float, float]:
    """Select truncation degree ``n in [min_degree, N]`` for an ordinary leaf."""
    deg, sig2 = fit.degree, sig * sig
    t_fac = np.where(
        a_l <= 4.0 * sig2, 0.0,
        np.sqrt(np.maximum(1.0 - sig2 / np.maximum(a_l, 1e-300), 0.0)),
    )
    p_l = np.array([
        fit.w_k * float(np.linalg.norm(
            fit.phi_interp_degree_r[e]
            @ d_full[int(_DEG_OFFS[e]) : int(_DEG_NB[e])]
        ))
        for e in range(deg + 1)
    ])
    wp = t_fac * p_l
    dropped = np.cumsum(wp[::-1])[::-1] - wp
    h2, best_n, best_cost = fit.piece.leaf_h**2, min_degree, math.inf
    for n in range(deg, min_degree - 1, -1):
        if n >= 8 and fit.s_prime_by_deg[n] > max_sprime:
            continue
        cost = (
            float(dropped[n]) + sig * float(fit.s_n_by_deg[n])
            + 1.5e-6 * h2 * sw * float(fit.g_n_outside_by_deg[n])
        )
        if cost < best_cost:
            best_cost, best_n = cost, n
    return best_n, best_cost, float(dropped[best_n])
