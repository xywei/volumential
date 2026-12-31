# SPDX-License-Identifier: MIT
"""Exact Redheffer star-product doubling, fixed-point, and Schur RCIP steps."""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
from scipy.linalg import lu_factor, lu_solve


# ---------------------------------------------------------------------------
# Upgrade 1: Exact Redheffer Star-Product Doubling & Fixed-Point Acceleration
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class RedhefferScattering:
    """Two-port Redheffer scattering representation of a buffered-shell RCIP map.

    Represents the exact matrix Möbius transformation

    .. math::

        \\mathcal{T}_Q(R) = Q_{11} + Q_{12} R (I - Q_{22} R)^{-1} Q_{21}.

    Parameters:
        q11: Output-to-output block of shape ``(n, n)``.
        q12: Inner-to-outer transmission block of shape ``(n, n)``.
        q21: Outer-to-inner transmission block of shape ``(n, n)``.
        q22: Inner feedback reflection block of shape ``(n, n)``.
    """

    q11: np.ndarray
    q12: np.ndarray
    q21: np.ndarray
    q22: np.ndarray


def build_rcip_redheffer_step(
    k_cb_o: np.ndarray,
    k_o_cb: np.ndarray,
    m_oo: np.ndarray,
    prolong: np.ndarray,
    restrict: np.ndarray,
) -> RedhefferScattering:
    """Convert one buffered-shell RCIP step into an exact Redheffer scattering map.

    Given the scale-invariant blocks ``A = k_cb_o``, ``B = k_o_cb``,
    ``D = m_oo``, prolongation ``P = prolong``, and weighted restriction
    ``W = restrict``, builds :class:`RedhefferScattering` whose application
    :func:`redheffer_apply` equals one buffered-shell RCIP step identically.

    Parameters:
        k_cb_o: Coupling matrix from outer shell ``O`` to ``(C, B)`` of shape
            ``(n_cb, n_o)``.
        k_o_cb: Coupling matrix from ``(C, B)`` to outer shell ``O`` of shape
            ``(n_o, n_cb)``.
        m_oo: Self-shell operator ``I + K_{OO}`` of shape ``(n_o, n_o)``.
        prolong: Step prolongation matrix of shape ``(n_cb, n_c)``.
        restrict: Step restriction matrix of shape ``(n_c, n_cb)``.

    Returns:
        :class:`RedhefferScattering` representing one dyadic shell step.
    """
    dtype = np.result_type(k_cb_o.dtype, k_o_cb.dtype, m_oo.dtype)
    n_cb, n_o = k_cb_o.shape
    n_c = prolong.shape[1]
    if n_c + n_o != n_cb:
        raise ValueError(
            f"Incompatible buffered-shell dimensions: n_c={n_c}, n_o={n_o}, "
            f"n_cb={n_cb}"
        )
    lu_d = lu_factor(m_oo.astype(dtype, copy=False))
    eye_o = np.eye(n_o, dtype=dtype)
    d_inv = lu_solve(lu_d, eye_o)
    d_inv_b = lu_solve(lu_d, k_o_cb.astype(dtype, copy=False))
    a_d_inv = k_cb_o @ d_inv

    q11 = np.zeros((n_cb, n_cb), dtype=dtype)
    q11[n_c:, n_c:] = d_inv
    q12 = np.vstack([restrict.astype(dtype, copy=False), -d_inv_b])
    q21 = np.hstack([prolong.astype(dtype, copy=False), -a_d_inv])
    q22 = k_cb_o @ d_inv_b
    return RedhefferScattering(q11=q11, q12=q12, q21=q21, q22=q22)


def redheffer_star(
    left: RedhefferScattering,
    right: RedhefferScattering,
) -> RedhefferScattering:
    """Compute the exact Redheffer star product ``left * right`` via a single LU.

    Satisfies ``redheffer_apply(redheffer_star(P, Q), R) ==
    redheffer_apply(P, redheffer_apply(Q, R))`` to machine precision while
    using the push-through identity
    :math:`(I - Q_{11} P_{22})^{-1} = I + Q_{11}(I - P_{22} Q_{11})^{-1} P_{22}`
    so only one LU factorization is required per composition.

    Parameters:
        left: Outer scattering map ``P``.
        right: Inner scattering map ``Q``.

    Returns:
        Composite :class:`RedhefferScattering` map ``P * Q``.
    """
    n = left.q11.shape[0]
    dtype = np.result_type(left.q11.dtype, right.q11.dtype)
    eye = np.eye(n, dtype=dtype)
    lu_m1 = lu_factor(eye - left.q22 @ right.q11)
    p22_q12 = left.q22 @ right.q12
    rhs = np.hstack([left.q21, p22_q12])
    sol = lu_solve(lu_m1, rhs)
    m1_p21 = sol[:, :n]
    m1_p22_q12 = sol[:, n:]

    r11 = left.q11 + left.q12 @ (right.q11 @ m1_p21)
    r12 = left.q12 @ (right.q12 + right.q11 @ m1_p22_q12)
    r21 = right.q21 @ m1_p21
    r22 = right.q22 + right.q21 @ m1_p22_q12
    return RedhefferScattering(q11=r11, q12=r12, q21=r21, q22=r22)


def redheffer_power_table(
    step: RedhefferScattering,
    n_levels: int,
) -> tuple[list[RedhefferScattering], RedhefferScattering, int]:
    """Build dyadic powers of ``step`` and their composed product for ``n_levels``.

    Parameters:
        step: Single-level :class:`RedhefferScattering` map.
        n_levels: Positive integer number of dyadic levels to compose.

    Returns:
        Tuple ``(q_pows, q_acc, n_stars)`` where ``q_pows[b] = step**(2**b)``,
        ``q_acc = step**n_levels``, and ``n_stars`` counts star products used.
    """
    if n_levels < 1:
        raise ValueError(f"n_levels must be >= 1, got {n_levels}")
    q_pows = [step]
    n_stars = 0
    for _ in range(math.floor(math.log2(n_levels))):
        q_pows.append(redheffer_star(q_pows[-1], q_pows[-1]))
        n_stars += 1
    q_acc: RedhefferScattering | None = None
    kk = int(n_levels)
    bb = 0
    while kk > 0:
        if kk & 1:
            if q_acc is None:
                q_acc = q_pows[bb]
            else:
                q_acc = redheffer_star(q_acc, q_pows[bb])
                n_stars += 1
        kk >>= 1
        bb += 1
    assert q_acc is not None
    return q_pows, q_acc, n_stars


def redheffer_apply_level(
    m_lvl: int,
    r_base: np.ndarray,
    q_pows: Sequence[RedhefferScattering],
) -> np.ndarray:
    """Apply ``m_lvl`` Redheffer steps to ``r_base`` using precomputed ``q_pows``.

    Parameters:
        m_lvl: Non-negative dyadic level count.
        r_base: Base compressed inverse matrix.
        q_pows: Sequence of dyadic powers ``step**(2**b)``.

    Returns:
        Compressed inverse matrix at level ``m_lvl``.
    """
    if m_lvl == 0:
        return r_base
    q_acc: RedhefferScattering | None = None
    kk = int(m_lvl)
    bb = 0
    while kk > 0:
        if kk & 1:
            q_acc = (
                q_pows[bb] if q_acc is None else redheffer_star(q_acc, q_pows[bb])
            )
        kk >>= 1
        bb += 1
    assert q_acc is not None
    return redheffer_apply(q_acc, r_base)


def redheffer_power(
    step: RedhefferScattering,
    n_levels: int,
) -> RedhefferScattering:
    """Compose ``step`` with itself ``n_levels`` times via binary squaring.

    Runs in :math:`O(\\log n_{\\mathrm{levels}})` star products instead of
    :math:`O(n_{\\mathrm{levels}})` linear steps.

    Parameters:
        step: Single-level :class:`RedhefferScattering` map.
        n_levels: Positive integer number of dyadic levels to compose.

    Returns:
        Composite :class:`RedhefferScattering` map for ``n_levels`` steps.
    """
    _, q_acc, _ = redheffer_power_table(step, n_levels)
    return q_acc


def redheffer_apply(
    scattering: RedhefferScattering,
    r_base: np.ndarray,
) -> np.ndarray:
    """Apply a :class:`RedhefferScattering` map to an inner inverse ``r_base``.

    Parameters:
        scattering: Composite scattering map.
        r_base: Inner compressed inverse matrix of shape ``(n, n)``.

    Returns:
        Updated compressed inverse matrix of shape ``(n, n)``.
    """
    n = scattering.q11.shape[0]
    dtype = np.result_type(scattering.q11.dtype, r_base.dtype)
    eye = np.eye(n, dtype=dtype)
    solved = np.linalg.solve(eye - scattering.q22 @ r_base, scattering.q21)
    return scattering.q11 + scattering.q12 @ (r_base @ solved)


def redheffer_fixed_point(
    step: RedhefferScattering,
    r_base: np.ndarray | None = None,
    tol: float = 1e-14,
    max_squarings: int = 12,
) -> tuple[np.ndarray, int, float]:
    """Compute the infinite-depth RCIP fixed point ``R_inf`` by doubling squaring.

    Squares ``step`` repeatedly until the inner-to-outer coupling norm
    ``||Q12||_F / max(||Q11||_F, 1)`` falls below ``tol``.

    Parameters:
        step: Single-level scale-invariant :class:`RedhefferScattering` map.
        r_base: Optional base inverse matrix to terminate the converged map.
        tol: Convergence tolerance on the residual transmission norm.
        max_squarings: Maximum number of binary squarings (up to
            ``2**max_squarings`` levels).

    Returns:
        Tuple ``(r_fixed, n_squarings, transmission_norm)``.
    """
    cur = step
    trans_norm = float(
        np.linalg.norm(cur.q12) / max(float(np.linalg.norm(cur.q11)), 1.0)
    )
    n_sq = 0
    while n_sq < max_squarings and trans_norm > tol:
        cur = redheffer_star(cur, cur)
        n_sq += 1
        trans_norm = float(
            np.linalg.norm(cur.q12) / max(float(np.linalg.norm(cur.q11)), 1.0)
        )
    r_out = cur.q11.copy() if r_base is None else redheffer_apply(cur, r_base)
    return r_out, n_sq, trans_norm


def schur_rcip_step(
    r_cur: np.ndarray,
    k_cb_o: np.ndarray,
    k_o_cb: np.ndarray,
    m_oo: np.ndarray,
    prolong: np.ndarray,
    restrict: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Perform one exact buffered-shell RCIP step using an ``n_o x n_o`` Schur solve.

    Eliminates the inner ``(C, B)`` block algebraically so only a small
    ``n_o x n_o`` LU factorization is needed instead of a full
    ``(n_cb + n_o) x (n_cb + n_o)`` solve.

    Parameters:
        r_cur: Current compressed inverse on ``(C_k, B_k)`` of shape
            ``(n_cb, n_cb)``.
        k_cb_o: Coupling matrix from ``O_k`` to ``(C_k, B_k)`` of shape
            ``(n_cb, n_o)``.
        k_o_cb: Coupling matrix from ``(C_k, B_k)`` to ``O_k`` of shape
            ``(n_o, n_cb)``.
        m_oo: Self-shell operator ``I + K_{OO}`` of shape ``(n_o, n_o)``.
        prolong: Prolongation matrix of shape ``(n_cb, n_c)``.
        restrict: Restriction matrix of shape ``(n_c, n_cb)``.

    Returns:
        Tuple ``(r_next, x2_recon)`` where ``r_next`` is the updated compressed
        inverse and ``x2_recon`` maps coarse ``tilde`` to ``sigma_O`` on shell
        ``O_k``.
    """
    n_c = prolong.shape[1]
    n_o = m_oo.shape[0]
    dtype = np.result_type(r_cur.dtype, m_oo.dtype)
    ra = r_cur @ k_cb_o
    lu_s = lu_factor(m_oo - k_o_cb @ ra)
    rp = r_cur @ prolong
    rhs2 = np.hstack([-(k_o_cb @ rp), np.eye(n_o, dtype=dtype)])
    x2 = lu_solve(lu_s, rhs2)
    x2_1 = x2[:, :n_c]
    x2_2 = x2[:, n_c:]
    r_next = np.block(
        [
            [restrict @ (rp - ra @ x2_1), restrict @ (-ra @ x2_2)],
            [x2_1, x2_2],
        ]
    )
    return r_next, x2
