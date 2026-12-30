# SPDX-License-Identifier: MIT
"""Cached mathematical lookup tables and recurrence parameter helpers."""

from __future__ import annotations

import math
from functools import lru_cache

import numpy as np


# ---------------------------------------------------------------------------
# 8. Cached Mathematical Lookup Tables & Helpers
# ---------------------------------------------------------------------------


@lru_cache(maxsize=4)
def wh8_and_xor8_tables() -> tuple[np.ndarray, np.ndarray]:
    """Return read-only 8x8 Walsh--Hadamard (child-ordered) and XOR tables."""
    wh_raw = np.array(
        [
            [1, 1, 1, 1, 1, 1, 1, 1],
            [1, -1, 1, -1, 1, -1, 1, -1],
            [1, 1, -1, -1, 1, 1, -1, -1],
            [1, -1, -1, 1, 1, -1, -1, 1],
            [1, 1, 1, 1, -1, -1, -1, -1],
            [1, -1, 1, -1, -1, 1, -1, 1],
            [1, 1, -1, -1, -1, -1, 1, 1],
            [1, -1, -1, 1, -1, 1, 1, -1],
        ],
        dtype=np.float64,
    )
    wh8 = np.ascontiguousarray(
        wh_raw[:, [q ^ 7 for q in range(8)]], dtype=np.float64
    )
    xor8 = np.ascontiguousarray(
        np.array([[a ^ b for b in range(8)] for a in range(8)], dtype=np.int32)
    )
    wh8.setflags(write=False)
    xor8.setflags(write=False)
    return wh8, xor8


@lru_cache(maxsize=64)
def schmidt_adaptive_tables(order: int) -> dict[str, np.ndarray]:
    """Return read-only 2D Schmidt recurrence, index, and 2/2/1 diff tables."""
    from volumential.kernels.special_functions import (
        schmidt_diff_csr,
        schmidt_recurrence_tables,
    )

    p = int(order)
    p1 = p + 1
    n_sh = p1 * p1
    a_1d, b_1d, sec_c, sub_c = schmidt_recurrence_tables(p)
    ox, cx_d, vx, oy, cy_d, vy, oz, cz_d, vz = schmidt_diff_csr(p)

    a_mat = np.zeros((p1, p1), dtype=np.float64)
    b_mat = np.zeros((p1, p1), dtype=np.float64)
    sec_shift = np.ascontiguousarray(sec_c[1:p1], dtype=np.float64)
    sh_cos = np.zeros((p1, p1), dtype=np.int32)
    sh_sin = np.zeros((p1, p1), dtype=np.int32)
    deg_of_sh = np.zeros(n_sh, dtype=np.int32)
    for n in range(p1):
        sh_cos[n, 0] = n * n
        deg_of_sh[n * n : (n + 1) * (n + 1)] = n
        for m in range(1, n + 1):
            base = n * n + 2 * m - 1
            sh_cos[n, m] = base
            sh_sin[n, m] = base + 1
        for m in range(n + 1):
            if n == m + 1:
                a_mat[n, m] = float(sub_c[m])
            elif n >= m + 2:
                idx_p = n * (n + 1) + m
                a_mat[n, m] = float(a_1d[idx_p])
                b_mat[n, m] = float(b_1d[idx_p])

    def _pack_csr2(
        offs: np.ndarray, cols: np.ndarray, vals: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        c0 = np.zeros(n_sh, dtype=np.int32)
        c1 = np.zeros(n_sh, dtype=np.int32)
        v0 = np.zeros(n_sh, dtype=np.float64)
        v1 = np.zeros(n_sh, dtype=np.float64)
        for r in range(n_sh):
            k0, k1 = int(offs[r]), int(offs[r + 1])
            if k1 > k0:
                c0[r] = int(cols[k0])
                v0[r] = float(vals[k0])
            if k1 > k0 + 1:
                c1[r] = int(cols[k0 + 1])
                v1[r] = float(vals[k0 + 1])
        return c0, c1, v0, v1

    def _pack_csr1(
        offs: np.ndarray, cols: np.ndarray, vals: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray]:
        c0 = np.zeros(n_sh, dtype=np.int32)
        v0 = np.zeros(n_sh, dtype=np.float64)
        for r in range(n_sh):
            k0, k1 = int(offs[r]), int(offs[r + 1])
            if k1 > k0:
                c0[r] = int(cols[k0])
                v0[r] = float(vals[k0])
        return c0, v0

    def _pack_csr_t2(
        offs: np.ndarray, cols: np.ndarray, vals: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        c0 = np.zeros(n_sh, dtype=np.int32)
        c1 = np.zeros(n_sh, dtype=np.int32)
        v0 = np.zeros(n_sh, dtype=np.float64)
        v1 = np.zeros(n_sh, dtype=np.float64)
        cnt = np.zeros(n_sh, dtype=np.int32)
        for r in range(n_sh):
            for k in range(int(offs[r]), int(offs[r + 1])):
                col = int(cols[k])
                slot = int(cnt[col])
                if slot == 0:
                    c0[col] = r
                    v0[col] = float(vals[k])
                else:
                    c1[col] = r
                    v1[col] = float(vals[k])
                cnt[col] = slot + 1
        return c0, c1, v0, v1

    def _pack_csr_t1(
        offs: np.ndarray, cols: np.ndarray, vals: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray]:
        c0 = np.zeros(n_sh, dtype=np.int32)
        v0 = np.zeros(n_sh, dtype=np.float64)
        for r in range(n_sh):
            for k in range(int(offs[r]), int(offs[r + 1])):
                col = int(cols[k])
                c0[col] = r
                v0[col] = float(vals[k])
        return c0, v0

    dx_c0, dx_c1, dx_v0, dx_v1 = _pack_csr2(ox, cx_d, vx)
    dy_c0, dy_c1, dy_v0, dy_v1 = _pack_csr2(oy, cy_d, vy)
    dz_c0, dz_v0 = _pack_csr1(oz, cz_d, vz)
    dxt_c0, dxt_c1, dxt_v0, dxt_v1 = _pack_csr_t2(ox, cx_d, vx)
    dyt_c0, dyt_c1, dyt_v0, dyt_v1 = _pack_csr_t2(oy, cy_d, vy)
    dzt_c0, dzt_v0 = _pack_csr_t1(oz, cz_d, vz)

    inv_2n3 = np.ascontiguousarray(
        1.0 / (2.0 * np.arange(p1, dtype=np.float64) + 3.0)
    )
    k_coef = np.ascontiguousarray(
        1.0
        / (
            (2.0 * np.arange(1, p + 1, dtype=np.float64) + 1.0)
            * (2.0 * np.arange(1, p + 1, dtype=np.float64) - 1.0)
        )
    )
    w_col_idx = np.zeros((n_sh, 2 * p + 1), dtype=np.int32)
    for n in range(p1):
        s0 = n * n
        w = 2 * n + 1
        cols_n = np.arange(s0, s0 + w, dtype=np.int32)
        w_col_idx[s0 : s0 + w, :w] = cols_n[None, :]

    tbls = {
        "a_mat": a_mat,
        "b_mat": b_mat,
        "sec_shift": sec_shift,
        "sh_cos": sh_cos,
        "sh_sin": sh_sin,
        "deg_of_sh": deg_of_sh,
        "inv_2n3": inv_2n3,
        "k_coef": k_coef,
        "w_col_idx": w_col_idx,
        "dx_c0": dx_c0,
        "dx_c1": dx_c1,
        "dx_v0": dx_v0,
        "dx_v1": dx_v1,
        "dy_c0": dy_c0,
        "dy_c1": dy_c1,
        "dy_v0": dy_v0,
        "dy_v1": dy_v1,
        "dz_c0": dz_c0,
        "dz_v0": dz_v0,
        "dxt_c0": dxt_c0,
        "dxt_c1": dxt_c1,
        "dxt_v0": dxt_v0,
        "dxt_v1": dxt_v1,
        "dyt_c0": dyt_c0,
        "dyt_c1": dyt_c1,
        "dyt_v0": dyt_v0,
        "dyt_v1": dyt_v1,
        "dzt_c0": dzt_c0,
        "dzt_v0": dzt_v0,
    }
    for arr in tbls.values():
        arr.setflags(write=False)
    return tbls


@lru_cache(maxsize=64)
def miller_3d_cf_coefs(n_mil: int) -> np.ndarray:
    """Return read-only ``1 / ((2k + 3)(2k + 5))`` for ``k = 0 .. n_mil - 1``."""
    k = np.arange(max(1, int(n_mil)), dtype=np.float64)
    c = np.ascontiguousarray(1.0 / ((2.0 * k + 3.0) * (2.0 * k + 5.0)))
    c.setflags(write=False)
    return c


@lru_cache(maxsize=64)
def pascal_binom_table(order: int) -> np.ndarray:
    """Return read-only Pascal binomial table of shape ``(2*p + 2, 2*p + 2)``."""
    bn = 2 * int(order) + 2
    b = np.zeros((bn, bn), dtype=np.float64)
    for n in range(bn):
        b[n, 0] = 1.0
        for k in range(1, n + 1):
            b[n, k] = b[n - 1, k - 1] + b[n - 1, k]
    b.setflags(write=False)
    return b


@lru_cache(maxsize=64)
def alt_sign_table(order: int) -> np.ndarray:
    """Return read-only ``(-1)^k`` for ``k = 0 .. order``."""
    k = np.arange(int(order) + 1, dtype=np.int32)
    s = np.ascontiguousarray(np.where((k & 1) == 0, 1.0, -1.0), dtype=np.float64)
    s.setflags(write=False)
    return s


def select_yukawa_squaring_steps(max_kr: float) -> int:
    """Choose scaling-and-squaring steps ``n_sq`` so ``max_kr / 2^n_sq <= 0.125``."""
    if max_kr <= 0.0:
        return 6
    if max_kr > 64.0:
        return 0
    if max_kr <= 8.0:
        return 6
    if max_kr <= 32.0:
        return 8
    return 9


def compute_miller_start(order: int, max_z: float) -> int:
    """Return safe starting index ``n_mil`` for overflow-free 3D Bessel CF."""
    n_start = int(order) + 32
    if max_z > 0.0:
        nz = math.ceil(max_z + 4.5 * math.sqrt(max(max_z, 1.0)) + 28.0)
        n_start = max(n_start, nz)
    return max(int(order) + 2, n_start)
