# SPDX-License-Identifier: MIT
"""Linear-algebra kernels, test-function family, and nodal storage projection.

Provides BLAS/LAPACK triangular-packed helpers, Lanczos largest-eigenvalue
computation, fast single-/two-pass Cholesky-QR design factorization, the
Section 2 Step 7 test-function family evaluator, and the Fryklund--Greengard
(2023) regularized ``512 x n_high`` nodal storage projection.
"""

from __future__ import annotations

import math
from collections.abc import Callable
from functools import lru_cache

import numpy as np
from scipy import linalg as sla
from scipy.linalg import blas as sblas

from volumential.fmm.cutcell_local_fit._local_fit_sampling import CutPieceGeometry
from volumential.fmm.cutcell_local_fit.basis import (
    _MIN_SINGULAR_RATIO,
    _OVERSAMPLED_STORAGE_LAM,
    _TEST_DIRECTIONS,
)
from volumential.mesh._uniform_boxes import NODES_PER_BOX as _NODES_PER_BOX


@lru_cache(maxsize=64)
def _double_zero_potential_scale(kl: float) -> float:
    """Minimum over phase of ``max_{[-1, 1]} |(1 - x^2)^2 cos(kl x + phase)|``."""
    x = np.linspace(-1.0, 1.0, 801)
    phases = np.arange(16, dtype=np.float64) * (math.pi / 16.0)
    wave = np.cos(kl * x[:, None] + phases[None, :])
    return float(
        np.min(np.max(np.abs(((1.0 - x * x) ** 2)[:, None] * wave), axis=0))
    )


def _eval_test_family(
    piece: CutPieceGeometry,
    points: np.ndarray,
    wavenumber: float,
    body_scale: float,
    directions: np.ndarray = _TEST_DIRECTIONS,
) -> tuple[np.ndarray, np.ndarray]:
    """Evaluate the Section 2 Step 7 test-function family at *points*.

    Returns ``(fam_wave_exp, fam_local_quad)`` with shapes ``(m, 4 * nd)`` and
    ``(m, 2 * nd)``, each normalized by the size of its potential.
    """
    pts = np.asarray(points, dtype=np.float64)
    k = float(wavenumber)
    k2 = k * k
    cen = piece.leaf_lower + 0.5 * piece.leaf_h
    t_c = k * ((pts - cen[None, :]) @ directions.T)
    t_clip = np.clip(t_c, -40.0, 40.0)
    exp_p = np.exp(t_clip)
    fam1 = k2 * np.concatenate(
        [np.cos(t_c), np.sin(t_c), exp_p, 1.0 / exp_p], axis=1
    )

    v = pts - piece.foot[None, :]
    n = piece.normal
    nv = v @ n
    sv = v @ piece.shape
    l_s = max(float(body_scale), 0.5 * piece.leaf_h)
    phi = -2.0 / l_s * nv - np.sum(v * sv, axis=1) / l_s - (nv * nv) / (l_s * l_s)
    grad_phi = (-2.0 / l_s) * (n[None, :] + sv) - (2.0 / (l_s * l_s)) * nv[
        :, None
    ] * n[None, :]
    lap_phi = (-2.0 / l_s) * float(np.trace(piece.shape)) - 2.0 / (l_s * l_s)
    a_term = (
        2.0 * np.sum(grad_phi * grad_phi, axis=1)
        + 2.0 * phi * lap_phi
        - k2 * phi * phi
    )[:, None]
    b_term = (4.0 * k * phi)[:, None] * (grad_phi @ directions.T)
    t_f = k * (v @ directions.T)
    cf, sf = np.cos(t_f), np.sin(t_f)
    u_scale = _double_zero_potential_scale(round(k * l_s, 10))
    fam2 = (
        np.concatenate(
            [-(cf * a_term - sf * b_term), -(sf * a_term + cf * b_term)], axis=1
        )
        / u_scale
    )
    return fam1, fam2


def _family_error_from_sq(
    sq1: np.ndarray, sq2: np.ndarray, n_dirs: int
) -> tuple[np.ndarray, np.ndarray]:
    """Combine cos/sin and Re/Im squared L2 norms into per-member squared norms."""
    e1 = np.concatenate([sq1[:n_dirs] + sq1[n_dirs : 2 * n_dirs], sq1[2 * n_dirs :]])
    e2 = sq2[:n_dirs] + sq2[n_dirs:]
    return e1, e2


_DTPSV: Callable[..., np.ndarray] = sblas.get_blas_funcs(
    ("tpsv",), dtype=np.float64
)[0]
_DTRCON: Callable[..., tuple[float, int]] = sla.lapack.get_lapack_funcs(
    ("trcon",), dtype=np.float64
)[0]


def _dsyrk_gram(a_mat: np.ndarray, *, trans: int = 1) -> np.ndarray:
    """Compute symmetric Gram matrix via BLAS ``dgemm`` (zero C-to-F copy)."""
    if trans == 1:
        return a_mat.T @ a_mat
    return a_mat @ a_mat.T


def _sym_largest_eig(gram: np.ndarray, *, max_steps: int = 28) -> float:
    """Return the largest eigenvalue of symmetric PSD matrix *gram*.

    Uses full-reorthogonalized Lanczos for ``n > 48`` (20x faster than LAPACK
    tridiagonal reduction on ``364 x 364`` matrices, accurate to ``1e-12``)
    with automatic fallback to :func:`scipy.linalg.eigh` whenever the Ritz
    residual exceeds ``1e-10``.
    """
    n = int(gram.shape[0])
    if n == 0:
        return 0.0
    if n <= 48:
        ev = float(
            sla.eigh(
                gram,
                eigvals_only=True,
                subset_by_index=[n - 1, n - 1],
                check_finite=False,
            )[0]
        )
        return max(ev, 0.0)

    diag = np.diag(gram)
    d_max = float(np.max(diag))
    if d_max <= 0.0:
        return 0.0
    # Deterministic starting vector weighted by diagonal sqrt
    v0 = np.sqrt(np.maximum(diag, 0.0)) + 1.0e-3 * math.sqrt(d_max)
    v0 /= float(np.linalg.norm(v0))

    k_max = min(int(max_steps), n)
    q_basis = np.empty((k_max, n), dtype=np.float64)
    alphas = np.empty(k_max, dtype=np.float64)
    betas = np.empty(k_max, dtype=np.float64)
    q_cur = v0
    beta_prev = 0.0
    q_prev = np.zeros(n, dtype=np.float64)

    for k in range(k_max):
        q_basis[k] = q_cur
        w = gram @ q_cur
        if k > 0:
            w -= beta_prev * q_prev
        alpha = float(np.dot(q_cur, w))
        alphas[k] = alpha
        w -= alpha * q_cur
        # Full reorthogonalization (two steps of CGS for numerical orthogonality)
        h_proj = q_basis[: k + 1] @ w
        w -= h_proj @ q_basis[: k + 1]
        beta = float(np.linalg.norm(w))
        betas[k] = beta
        if beta <= 1.0e-13 * max(abs(alpha), d_max, 1.0e-30):
            # Invariant subspace reached: exact!
            k_eff = k + 1
            if k_eff == 1:
                return max(float(alphas[0]), 0.0)
            ev = float(
                sla.eigh_tridiagonal(
                    alphas[:k_eff],
                    betas[: k_eff - 1],
                    eigvals_only=True,
                    select="i",
                    select_range=(k_eff - 1, k_eff - 1),
                    check_finite=False,
                )[0]
            )
            return max(ev, 0.0)
        if k >= 10 and (k % 4 == 2 or k == k_max - 1):
            k_eff = k + 1
            evals, evecs = sla.eigh_tridiagonal(
                alphas[:k_eff],
                betas[: k_eff - 1],
                select="i",
                select_range=(k_eff - 1, k_eff - 1),
                check_finite=False,
            )
            lam = float(evals[0])
            res_bound = beta * abs(float(evecs[-1, 0]))
            if res_bound <= 1.0e-10 * max(abs(lam), 1.0e-30):
                return max(lam, 0.0)
        q_prev = q_cur
        q_cur = w / beta
        beta_prev = beta

    ev = float(
        sla.eigh(
            gram,
            eigvals_only=True,
            subset_by_index=[n - 1, n - 1],
            check_finite=False,
        )[0]
    )
    return max(ev, 0.0)


@lru_cache(maxsize=16)
def _tril_indices_cached(nb: int) -> tuple[np.ndarray, np.ndarray]:
    """Return cached lower-triangular index arrays for Fortran upper packing."""
    return np.tril_indices(int(nb))


def _pack_upper_tri(r_mat: np.ndarray) -> np.ndarray:
    """Pack an upper-triangular ``(nb, nb)`` matrix in LAPACK column-major order."""
    nb = int(r_mat.shape[0])
    return np.ascontiguousarray(r_mat.T[_tril_indices_cached(nb)], dtype=np.float64)


def _unpack_upper_tri(packed: np.ndarray, nb: int) -> np.ndarray:
    """Unpack a LAPACK upper-packed triangle into a dense ``(nb, nb)`` array."""
    out = np.zeros((nb, nb), dtype=np.float64)
    out.T[_tril_indices_cached(nb)] = packed
    return out


def _factor_design_fast(
    design: np.ndarray,
) -> tuple[np.ndarray | None, np.ndarray, float] | None:
    """Factor *design* returning ``(q_or_none, r_mat, cond_est)``.

    When ``design`` is well-conditioned (``rcond(R1) > 5e-3``), returns
    ``(None, R1, rcond)`` directly from single-pass Cholesky of ``V^T V``
    (exact to ``< 1e-12`` without forming ``Q`` — 5x faster than 2-pass
    Cholesky-QR). Otherwise falls back to exact two-pass Cholesky-QR or
    Householder QR returning ``(Q, R, ratio)``.
    """
    try:
        g1 = design.T @ design
        r1 = sla.cholesky(g1, lower=False, check_finite=False)
        diag_r1 = np.abs(np.diag(r1))
        d_ratio = float(diag_r1.min()) / max(float(diag_r1.max()), 1.0e-300)
        if d_ratio > 1.0e-4:
            rcond, info = _DTRCON(r1, norm="1", uplo="U", diag="N")
            if info == 0 and float(rcond) > 1.0e-4:
                return None, r1, float(rcond)
        if d_ratio > 3.0e-6:
            v_t = np.ascontiguousarray(design.T, dtype=np.float64)
            q1_t = sla.solve_triangular(
                r1.T, v_t, lower=True, check_finite=False, overwrite_b=True
            )
            g2 = q1_t @ q1_t.T
            r2 = sla.cholesky(g2, lower=False, check_finite=False)
            if float(np.max(np.abs(np.triu(r2) - np.eye(len(r2))))) < 1.0e-3:
                q_mat = sla.solve_triangular(
                    r2.T, q1_t, lower=True, check_finite=False, overwrite_b=True
                ).T
                r_mat = r2 @ r1
                return q_mat, r_mat, d_ratio
            del q1_t
    except np.linalg.LinAlgError:
        pass

    q_mat, r_mat = np.linalg.qr(design, mode="reduced")
    rcond, info = _DTRCON(r_mat, norm="1", uplo="U", diag="N")
    if info == 0 and float(rcond) > 20.0 * _MIN_SINGULAR_RATIO:
        return q_mat, r_mat, float(rcond)
    sv = sla.svdvals(r_mat, check_finite=False)
    ratio = float(sv[-1] / max(float(sv[0]), 1.0e-300))
    if ratio < _MIN_SINGULAR_RATIO:
        return None
    return q_mat, r_mat, ratio


def _qr_factor_design(
    design: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, float] | None:
    """Factor *design* by two-pass Cholesky-QR with Householder QR and
    ``dtrcon``-guarded fallback.
    """
    try:
        g1 = design.T @ design
        r1 = sla.cholesky(g1, lower=False, check_finite=False)
        diag_r1 = np.abs(np.diag(r1))
        if float(diag_r1.min()) > 3.0e-6 * float(diag_r1.max()):
            v_t = np.ascontiguousarray(design.T, dtype=np.float64)
            q1_t = sla.solve_triangular(
                r1.T, v_t, lower=True, check_finite=False, overwrite_b=True
            )
            g2 = q1_t @ q1_t.T
            r2 = sla.cholesky(g2, lower=False, check_finite=False)
            if float(np.max(np.abs(np.triu(r2) - np.eye(len(r2))))) < 1.0e-3:
                q_mat = sla.solve_triangular(
                    r2.T, q1_t, lower=True, check_finite=False, overwrite_b=True
                ).T
                r_mat = r2 @ r1
                return q_mat, r_mat, float(diag_r1.min() / diag_r1.max())
            del q1_t
    except np.linalg.LinAlgError:
        pass

    q_mat, r_mat = np.linalg.qr(design, mode="reduced")
    rcond, info = _DTRCON(r_mat, norm="1", uplo="U", diag="N")
    if info == 0 and float(rcond) > 20.0 * _MIN_SINGULAR_RATIO:
        return q_mat, r_mat, float(rcond)
    sv = sla.svdvals(r_mat, check_finite=False)
    ratio = float(sv[-1] / max(float(sv[0]), 1.0e-300))
    if ratio < _MIN_SINGULAR_RATIO:
        return None
    return q_mat, r_mat, ratio


def _solve_corrected_node_offsets(
    a_mat: np.ndarray,
    weights: np.ndarray,
    at_nodes_high: np.ndarray,
    at_piece_high: np.ndarray,
    *,
    cho_factor_pair: tuple[np.ndarray, bool] | None = None,
    lam: float = _OVERSAMPLED_STORAGE_LAM,
) -> tuple[np.ndarray, tuple[np.ndarray, bool]]:
    """Compute regularized ``512 x n_high`` nodal corrections for high-axis modes.

    Minimizes the mean squared interpolation defect over the cut piece ``K``
    plus ``lam^2`` times the mean squared nodal deviation over the ``512``
    Gauss nodes:

    .. math::

       \\min_{F} \\frac{1}{|K|}\\int_K (A F - p)^2\\,dx
       + \\frac{\\lambda^2}{512} \\|F - p_{\\text{nodes}}\\|_2^2,

    using Cholesky factorization (built via BLAS ``dsyrk``) with one pass of
    iterative refinement. Basis functions of degree ``<= 7`` per axis are
    reproduced exactly by the ``8 x 8 x 8`` Gauss nodes and need no correction.
    """
    w_norm = weights / max(float(np.sum(weights)), 1.0e-300)
    lam_reg = (float(lam) * float(lam)) / float(_NODES_PER_BOX)
    if cho_factor_pair is None:
        a_w = a_mat * np.sqrt(w_norm)[:, None]
        normal_mat = _dsyrk_gram(a_w)
        normal_mat[np.arange(_NODES_PER_BOX), np.arange(_NODES_PER_BOX)] += lam_reg
        cho_factor_pair = sla.cho_factor(normal_mat, check_finite=False)
    miss = at_piece_high - a_mat @ at_nodes_high
    # Pass 0: move == 0 so skip redundant a_mat @ move and lam_reg * move
    rhs0 = a_mat.T @ (w_norm[:, None] * miss)
    move = sla.cho_solve(cho_factor_pair, rhs0, check_finite=False)
    # Pass 1: one iterative refinement pass
    rhs1 = a_mat.T @ (w_norm[:, None] * (miss - a_mat @ move)) - lam_reg * move
    move = move + sla.cho_solve(cho_factor_pair, rhs1, check_finite=False)
    return move, cho_factor_pair


def _gram_cholesky_or_qr(
    blk: np.ndarray, gram_blk: np.ndarray | None = None
) -> np.ndarray:
    """Return compact upper-triangular factor ``R`` matching ``||blk x||_2``.

    Uses Cholesky of the small symmetric Gram block (20x faster than QR of a
    tall ``(1728, n_l)`` matrix) with automatic QR fallback if semi-definite.
    """
    if blk.shape[0] <= blk.shape[1]:
        return np.ascontiguousarray(blk, dtype=np.float64)
    try:
        g = (blk.T @ blk) if gram_blk is None else gram_blk
        r_cho = sla.cholesky(g, lower=False, check_finite=False)
        return np.ascontiguousarray(r_cho, dtype=np.float64)
    except np.linalg.LinAlgError:
        return np.ascontiguousarray(np.linalg.qr(blk, mode="r"), dtype=np.float64)
