# SPDX-License-Identifier: MIT
"""Exact Redheffer star-product doubling, fixed-point, and Schur RCIP steps."""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
from scipy.linalg import lu_factor, lu_solve


@dataclass(frozen=True)
class RedhefferScattering:
    """Two-port Redheffer scattering representation of a buffered-shell RCIP map."""

    q11: np.ndarray
    q12: np.ndarray
    q21: np.ndarray
    q22: np.ndarray

def build_rcip_redheffer_step(
    k_cb_o: np.ndarray, k_o_cb: np.ndarray, m_oo: np.ndarray,
    prolong: np.ndarray, restrict: np.ndarray,
) -> RedhefferScattering:
    """Convert one buffered-shell RCIP step into an exact Redheffer map."""
    dtype = np.result_type(k_cb_o.dtype, k_o_cb.dtype, m_oo.dtype)
    n_cb, n_o = k_cb_o.shape
    n_c = prolong.shape[1]
    if n_c + n_o != n_cb:
        raise ValueError(f"Incompatible shell dims: {n_c}+{n_o}!={n_cb}")
    lu_d = lu_factor(m_oo.astype(dtype, copy=False))
    d_inv = lu_solve(lu_d, np.eye(n_o, dtype=dtype))
    d_inv_b = lu_solve(lu_d, k_o_cb.astype(dtype, copy=False))
    q11 = np.zeros((n_cb, n_cb), dtype=dtype)
    q11[n_c:, n_c:] = d_inv
    return RedhefferScattering(
        q11=q11, q12=np.vstack([restrict.astype(dtype, copy=False), -d_inv_b]),
        q21=np.hstack([prolong.astype(dtype, copy=False), -(k_cb_o @ d_inv)]),
        q22=k_cb_o @ d_inv_b,
    )

def redheffer_star(
    left: RedhefferScattering, right: RedhefferScattering,
) -> RedhefferScattering:
    """Compute the exact Redheffer star product ``left * right`` via a single LU."""
    n = left.q11.shape[0]
    dtype = np.result_type(left.q11.dtype, right.q11.dtype)
    lu_m1 = lu_factor(np.eye(n, dtype=dtype) - left.q22 @ right.q11)
    sol = lu_solve(lu_m1, np.hstack([left.q21, left.q22 @ right.q12]))
    m1_p21, m1_p22_q12 = sol[:, :n], sol[:, n:]
    return RedhefferScattering(
        q11=left.q11 + left.q12 @ (right.q11 @ m1_p21),
        q12=left.q12 @ (right.q12 + right.q11 @ m1_p22_q12),
        q21=right.q21 @ m1_p21, q22=right.q22 + right.q21 @ m1_p22_q12,
    )

def _compose_bits(q_pows, count: int):
    q_acc, kk, bb, n_stars = None, int(count), 0, 0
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
    return q_acc, n_stars

def redheffer_power_table(
    step: RedhefferScattering, n_levels: int,
) -> tuple[list[RedhefferScattering], RedhefferScattering, int]:
    """Build dyadic powers of ``step`` and composed product for ``n_levels``."""
    if n_levels < 1:
        raise ValueError(f"n_levels must be >= 1, got {n_levels}")
    q_pows, n_sq = [step], math.floor(math.log2(n_levels))
    for _ in range(n_sq):
        q_pows.append(redheffer_star(q_pows[-1], q_pows[-1]))
    q_acc, n_c = _compose_bits(q_pows, n_levels)
    return q_pows, q_acc, n_sq + n_c

def redheffer_apply_level(
    m_lvl: int, r_base: np.ndarray, q_pows: Sequence[RedhefferScattering],
) -> np.ndarray:
    """Apply ``m_lvl`` Redheffer steps to ``r_base`` using precomputed ``q_pows``."""
    return r_base if m_lvl == 0 else redheffer_apply(
        _compose_bits(q_pows, m_lvl)[0], r_base,
    )

def redheffer_power(step: RedhefferScattering, n_levels: int) -> RedhefferScattering:
    """Compose ``step`` with itself ``n_levels`` times via binary squaring."""
    return redheffer_power_table(step, n_levels)[1]

def redheffer_apply(
    scattering: RedhefferScattering, r_base: np.ndarray,
) -> np.ndarray:
    """Apply a :class:`RedhefferScattering` map to an inner inverse ``r_base``."""
    n = scattering.q11.shape[0]
    dtype = np.result_type(scattering.q11.dtype, r_base.dtype)
    solved = np.linalg.solve(
        np.eye(n, dtype=dtype) - scattering.q22 @ r_base, scattering.q21,
    )
    return scattering.q11 + scattering.q12 @ (r_base @ solved)

def redheffer_fixed_point(
    step: RedhefferScattering, r_base: np.ndarray | None = None,
    tol: float = 1e-14, max_squarings: int = 12,
) -> tuple[np.ndarray, int, float]:
    """Compute the infinite-depth RCIP fixed point ``R_inf`` by doubling."""
    cur, n_sq = step, 0
    tn = float(np.linalg.norm(cur.q12) / max(float(np.linalg.norm(cur.q11)), 1.0))
    while n_sq < max_squarings and tn > tol:
        cur = redheffer_star(cur, cur)
        n_sq += 1
        tn = float(
            np.linalg.norm(cur.q12) / max(float(np.linalg.norm(cur.q11)), 1.0),
        )
    out = cur.q11.copy() if r_base is None else redheffer_apply(cur, r_base)
    return out, n_sq, tn

def schur_rcip_step(
    r_cur: np.ndarray, k_cb_o: np.ndarray, k_o_cb: np.ndarray, m_oo: np.ndarray,
    prolong: np.ndarray, restrict: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Perform one exact buffered-shell RCIP step via an ``n_o x n_o`` Schur."""
    n_c, n_o = prolong.shape[1], m_oo.shape[0]
    dtype = np.result_type(r_cur.dtype, m_oo.dtype)
    ra, rp = r_cur @ k_cb_o, r_cur @ prolong
    x2 = lu_solve(
        lu_factor(m_oo - k_o_cb @ ra),
        np.hstack([-(k_o_cb @ rp), np.eye(n_o, dtype=dtype)]),
    )
    x2_1, x2_2 = x2[:, :n_c], x2[:, n_c:]
    r_next = np.block([
        [restrict @ (rp - ra @ x2_1), restrict @ (-ra @ x2_2)],
        [x2_1, x2_2],
    ])
    return r_next, x2
