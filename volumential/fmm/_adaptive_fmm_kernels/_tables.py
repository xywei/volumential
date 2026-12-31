# SPDX-License-Identifier: MIT
"""Cached mathematical lookup tables and recurrence parameter helpers."""

from __future__ import annotations

import math
from functools import lru_cache

import numpy as np


def _ro(arr: np.ndarray) -> np.ndarray:
    """Return a contiguous read-only view of *arr*."""
    out = np.ascontiguousarray(arr)
    out.setflags(write=False)
    return out


@lru_cache(maxsize=4)
def wh8_and_xor8_tables() -> tuple[np.ndarray, np.ndarray]:
    """Return read-only 8x8 Walsh--Hadamard (child-ordered) and XOR tables."""
    r = range(8)
    wh8 = [[1.0 - 2.0 * ((a & (q ^ 7)).bit_count() & 1) for q in r] for a in r]
    xor8 = [[a ^ b for b in r] for a in r]
    return _ro(np.array(wh8, np.float64)), _ro(np.array(xor8, np.int32))


def _pack_csr(
    offs: np.ndarray, cols: np.ndarray, vals: np.ndarray, n_sh: int,
    *, two_slots: bool, transpose: bool,
) -> tuple[np.ndarray, ...]:
    """Pack a 1- or 2-nnz/row CSR matrix (or transpose) into fixed slots."""
    k_n = 2 if two_slots else 1
    c, v = np.zeros((k_n, n_sh), np.int32), np.zeros((k_n, n_sh), np.float64)
    cnt = np.zeros(n_sh, np.int32)
    for r in range(n_sh):
        for k in range(int(offs[r]), int(offs[r + 1])):
            row, col = (int(cols[k]), r) if transpose else (r, int(cols[k]))
            s = min(int(cnt[row]), k_n - 1)
            c[s, row], v[s, row], cnt[row] = col, float(vals[k]), int(cnt[row]) + 1
    return (c[0], c[1], v[0], v[1]) if two_slots else (c[0], v[0])


@lru_cache(maxsize=64)
def schmidt_adaptive_tables(order: int) -> dict[str, np.ndarray]:
    """Return read-only 2D Schmidt recurrence, index, and 2/2/1 diff tables."""
    from volumential.kernels.special_functions import (
        schmidt_diff_csr,
        schmidt_recurrence_tables,
    )

    p, p1 = int(order), int(order) + 1
    n_sh = p1 * p1
    a_1d, b_1d, sec_c, sub_c = schmidt_recurrence_tables(p)
    ox, cx_d, vx, oy, cy_d, vy, oz, cz_d, vz = schmidt_diff_csr(p)
    a_mat, b_mat = np.zeros((p1, p1)), np.zeros((p1, p1))
    sh_cos, sh_sin = np.zeros((p1, p1), np.int32), np.zeros((p1, p1), np.int32)
    deg_of_sh = np.zeros(n_sh, np.int32)
    w_col_idx = np.zeros((n_sh, 2 * p + 1), np.int32)
    for n in range(p1):
        s0, w = n * n, 2 * n + 1
        sh_cos[n, 0], deg_of_sh[s0 : s0 + w] = s0, n
        w_col_idx[s0 : s0 + w, :w] = np.arange(s0, s0 + w, dtype=np.int32)[None, :]
        for m in range(1, n + 1):
            sh_cos[n, m], sh_sin[n, m] = s0 + 2 * m - 1, s0 + 2 * m
        for m in range(n + 1):
            if n == m + 1:
                a_mat[n, m] = float(sub_c[m])
            elif n >= m + 2:
                idx_p = n * (n + 1) + m
                a_mat[n, m], b_mat[n, m] = float(a_1d[idx_p]), float(b_1d[idx_p])
    n1 = np.arange(1, p + 1, dtype=np.float64)
    tbls: dict[str, np.ndarray] = {
        "a_mat": a_mat, "b_mat": b_mat,
        "sec_shift": np.array(sec_c[1:p1], dtype=np.float64),
        "sh_cos": sh_cos, "sh_sin": sh_sin, "deg_of_sh": deg_of_sh,
        "inv_2n3": 1.0 / (2.0 * np.arange(p1, dtype=np.float64) + 3.0),
        "k_coef": 1.0 / ((2.0 * n1 + 1.0) * (2.0 * n1 - 1.0)),
        "w_col_idx": w_col_idx,
    }
    axes = (
        ("x", ox, cx_d, vx, True), ("y", oy, cy_d, vy, True),
        ("z", oz, cz_d, vz, False),
    )
    for ax, offs, cols, vals, two in axes:
        keys = ("c0", "c1", "v0", "v1") if two else ("c0", "v0")
        for tr, tag in ((False, f"d{ax}"), (True, f"d{ax}t")):
            for k_s, arr in zip(
                keys, _pack_csr(offs, cols, vals, n_sh, two_slots=two, transpose=tr),
                strict=True,
            ):
                tbls[f"{tag}_{k_s}"] = arr
    return {k: _ro(v) for k, v in tbls.items()}


@lru_cache(maxsize=64)
def miller_3d_cf_coefs(n_mil: int) -> np.ndarray:
    """Return read-only ``1 / ((2k + 3)(2k + 5))`` for ``k = 0 .. n_mil - 1``."""
    k = np.arange(max(1, int(n_mil)), dtype=np.float64)
    return _ro(1.0 / ((2.0 * k + 3.0) * (2.0 * k + 5.0)))


@lru_cache(maxsize=64)
def pascal_binom_table(order: int) -> np.ndarray:
    """Return read-only Pascal binomial table of shape ``(2*p + 2, 2*p + 2)``."""
    bn = 2 * int(order) + 2
    b = np.zeros((bn, bn), np.float64)
    for n in range(bn):
        b[n, 0] = 1.0
        for k in range(1, n + 1):
            b[n, k] = b[n - 1, k - 1] + b[n - 1, k]
    return _ro(b)


@lru_cache(maxsize=64)
def alt_sign_table(order: int) -> np.ndarray:
    """Return read-only ``(-1)^k`` for ``k = 0 .. order``."""
    return _ro(np.where((np.arange(int(order) + 1) & 1) == 0, 1.0, -1.0))


def select_yukawa_squaring_steps(max_kr: float) -> int:
    """Choose scaling-and-squaring steps ``n_sq`` so ``max_kr / 2^n_sq <= 0.125``."""
    return 0 if max_kr > 64 else (6 if max_kr <= 8 else (8 if max_kr <= 32 else 9))


def compute_miller_start(order: int, max_z: float) -> int:
    """Return safe starting index ``n_mil`` for overflow-free 3D Bessel CF."""
    z = max(max_z, 1.0)
    z_lim = math.ceil(max_z + 4.5 * math.sqrt(z) + 28.0) if max_z > 0.0 else 0
    return max(int(order) + 32, z_lim)
