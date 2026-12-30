# SPDX-License-Identifier: MIT
"""Small-block real/complex linear algebra, RAS/Jacobi inversion, GS, and damping."""

from __future__ import annotations

import math
from collections.abc import (
    Callable,
    Sequence,
)
from typing import Any

import numpy as np
from scipy import linalg as sla

from volumential.fmm._omg_bie_kernels import (
    load_omg_bie_aot_helpers as _get_mg_compiled_lib,
)
from volumential.fmm.octree_bie_multigrid.types import (
    StrongCouplingNorm,
    _mg_arr_i32,
    _mg_arr_i64,
)


def _pack_square_blocks(
    mats: Sequence[np.ndarray], dt: Any
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Pack a sequence of square matrices into ``(sizes, offsets, flat_buf)``."""
    n_p = len(mats)
    sizes = np.array([int(m.shape[0]) for m in mats], dtype=np.int64)
    offsets = np.zeros(n_p, dtype=np.int64)
    if n_p > 1:
        np.cumsum(sizes[:-1] * sizes[:-1], out=offsets[1:])
    flat = np.empty(max(1, int(np.sum(sizes * sizes))), dtype=dt)
    for p, m in enumerate(mats):
        sz = int(sizes[p])
        if sz > 0:
            o0 = int(offsets[p])
            flat[o0 : o0 + sz * sz] = np.ascontiguousarray(m, dtype=dt).ravel()
    return sizes, offsets, flat


def _safe_ras_own_rows(mat: np.ndarray, own_start: int, own_end: int) -> np.ndarray:
    """Compute ``inv(mat)[own_start:own_end, :]`` via LU solve on ``mat.T``."""
    n, n_own = mat.shape[0], own_end - own_start
    if n == 0 or n_own <= 0:
        return np.zeros((max(n_own, 0), n), dtype=mat.dtype)
    rhs = np.zeros((n, n_own), dtype=mat.dtype)
    rhs[own_start:own_end, :] = np.eye(n_own, dtype=mat.dtype)
    try:
        sol = sla.solve(mat.T, rhs, check_finite=False)
        if np.all(np.isfinite(sol)):
            return np.ascontiguousarray(sol.T)
    except sla.LinAlgError:
        pass
    inv = np.asarray(sla.pinv(mat, rtol=1e-12, check_finite=False))
    return np.ascontiguousarray(inv[own_start:own_end, :])


def _batch_ras_own_rows(
    mats: Sequence[np.ndarray],
    own_slices: Sequence[tuple[int, int]],
    *,
    use_compiled_c: bool = True,
    n_threads: int = 0,
) -> list[np.ndarray]:
    """Compute real or complex ``inv(mat)[o0:o1, :]`` via Loopty LIR+OpenMP."""
    n_p = len(mats)
    if n_p == 0:
        return []
    is_sq = all(m.ndim == 2 and m.shape[0] == m.shape[1] for m in mats)
    lib_c = _get_mg_compiled_lib() if (use_compiled_c and is_sq) else None
    if lib_c is not None and n_p >= 2:
        dt: Any = np.complex128 if any(
            np.iscomplexobj(m) for m in mats) else np.float64
        sizes, in_offs, in_flat = _pack_square_blocks(mats, dt)
        own_s = np.array([int(sl[0]) for sl in own_slices], dtype=np.int64)
        own_e = np.array([int(sl[1]) for sl in own_slices], dtype=np.int64)
        n_owns = np.maximum(own_e - own_s, 0)
        out_offs = np.zeros(n_p, dtype=np.int64)
        if n_p > 1:
            np.cumsum(n_owns[:-1] * sizes[:-1], out=out_offs[1:])
        out_flat = np.empty(max(1, int(np.sum(n_owns * sizes))), dtype=dt)
        flags = np.zeros(n_p, dtype=np.int32)
        lib_c.mg_batch_ras_own_rows_f64(
            n_p, _mg_arr_i64(sizes), _mg_arr_i64(own_s), _mg_arr_i64(own_e),
            _mg_arr_i64(in_offs), _mg_arr_i64(out_offs), in_flat, out_flat,
            _mg_arr_i32(flags), int(n_threads),
        )
        return [
            np.zeros((int(n_owns[p]), int(sizes[p])), dtype=dt)
            if (int(sizes[p]) == 0 or int(n_owns[p]) == 0)
            else (
                out_flat[int(out_offs[p]) : int(out_offs[p]) + int(n_owns[p])
                * int(sizes[p])]
                .reshape(int(n_owns[p]), int(sizes[p]))
                .copy()
                if int(flags[p]) == 0
                else _safe_ras_own_rows(m, int(own_s[p]), int(own_e[p]))
            )
            for p, m in enumerate(mats)
        ]
    return [_safe_ras_own_rows(m, sl[0], sl[1]) for m,
        sl in zip(mats, own_slices, strict=True)]


def _safe_invert_small_block(mat: np.ndarray, *,
    symmetrize: bool = False) -> np.ndarray:
    """Invert a small dense block with SVD pseudoinverse fallback if singular."""
    if mat.shape[0] == 0:
        return np.zeros_like(mat)
    sym = symmetrize and not np.iscomplexobj(mat)
    work = 0.5 * (mat + mat.T) if sym else mat
    try:
        inv = sla.inv(work, check_finite=False)
        if np.all(np.isfinite(inv)):
            return 0.5 * (inv + inv.T) if sym else inv
    except sla.LinAlgError:
        pass
    inv = np.asarray(sla.pinv(work, rtol=1e-12, check_finite=False))
    return 0.5 * (inv + inv.T) if sym else inv


def _safe_invert_spd_block(mat: np.ndarray) -> np.ndarray:
    """Invert a real symmetric block with Cholesky/spectral SPD guarantee."""
    if mat.shape[0] == 0:
        return np.zeros_like(mat)
    work = 0.5 * (mat + mat.T)
    try:
        inv = sla.cho_solve(
            sla.cho_factor(work, lower=True, check_finite=False),
            np.eye(work.shape[0], dtype=np.float64),
            check_finite=False,
        )
        if np.all(np.isfinite(inv)):
            return 0.5 * (inv + inv.T)
    except sla.LinAlgError:
        pass
    eigvals, eigvecs = sla.eigh(work, check_finite=False)
    floor = max(1e-12
        * max(float(np.max(np.abs(eigvals))) if eigvals.size > 0 else 1.0, 1.0),
        1e-15)
    inv = (eigvecs / np.maximum(eigvals, floor)[None, :]) @ eigvecs.T
    return 0.5 * (inv + inv.T)


def _safe_invert_spd_pinv_block(mat: np.ndarray, *,
    rtol: float = 1e-11) -> np.ndarray:
    """Return symmetric positive-semidefinite pseudoinverse of ``mat``."""
    if mat.shape[0] == 0:
        return np.zeros_like(mat)
    work = 0.5 * (mat + mat.T)
    eigvals, eigvecs = sla.eigh(work, check_finite=False)
    max_ev = float(np.max(eigvals)) if eigvals.size > 0 else 0.0
    if max_ev <= 1e-30:
        return np.zeros_like(work)
    cutoff = max(float(rtol) * max_ev, 1e-15)
    inv_ev = np.where(eigvals > cutoff, 1.0 / np.maximum(eigvals, cutoff), 0.0)
    inv = (eigvecs * inv_ev[None, :]) @ eigvecs.T
    return 0.5 * (inv + inv.T)


def _safe_spd_cholesky_factor(mat: np.ndarray) -> np.ndarray:
    """Return lower-triangular ``L`` with ``L @ L.T == mat`` (SPD fallback)."""
    if int(mat.shape[0]) == 0:
        return np.zeros((0, 0), dtype=np.float64)
    work = 0.5 * (mat + mat.T)
    try:
        l_mat = sla.cholesky(work, lower=True, check_finite=False)
        if np.all(np.isfinite(l_mat)):
            return l_mat
    except sla.LinAlgError:
        pass
    eigvals, eigvecs = sla.eigh(work, check_finite=False)
    floor = max(1e-12
        * max(float(np.max(np.abs(eigvals))) if eigvals.size > 0 else 1.0, 1.0),
        1e-15)
    spd = (eigvecs * np.maximum(eigvals, floor)[None, :]) @ eigvecs.T
    return sla.cholesky(0.5 * (spd + spd.T), lower=True, check_finite=False)


def _compute_block_norm(blk: np.ndarray, norm_kind: StrongCouplingNorm) -> float:
    """Compute Frobenius or spectral operator norm of a dense block."""
    return 0.0 if blk.size == 0 else float(np.linalg.norm(blk,
        ord=("fro" if norm_kind == "frobenius" else 2)))


def _batch_invert_blocks(
    blocks: Sequence[np.ndarray],
    *,
    symmetrize: bool = False,
    use_compiled_c: bool = True,
    n_threads: int = 0,
) -> list[np.ndarray]:
    """Invert a sequence of real or complex square blocks via Loopty LIR."""
    n_b = len(blocks)
    if n_b == 0:
        return []
    is_sq = all(blk.ndim == 2 and blk.shape[0] == blk.shape[1] for blk in blocks)
    lib_c = _get_mg_compiled_lib() if (use_compiled_c and is_sq) else None
    if lib_c is not None and n_b >= 4:
        is_c = any(np.iscomplexobj(blk) for blk in blocks)
        dt: Any = np.complex128 if is_c else np.float64
        sym_eff = bool(symmetrize and not is_c)
        sizes, offsets, in_flat = _pack_square_blocks(blocks, dt)
        out_flat = np.empty_like(in_flat)
        flags = np.zeros(n_b, dtype=np.int32)
        lib_c.mg_batch_invert_blocks_f64(
            n_b, _mg_arr_i64(sizes), _mg_arr_i64(offsets), in_flat, out_flat,
            _mg_arr_i32(flags), 1 if sym_eff else 0, int(n_threads),
        )
        out: list[np.ndarray] = []
        for b, blk in enumerate(blocks):
            sz = int(sizes[b])
            if sz == 0:
                out.append(np.zeros((0, 0), dtype=dt))
            elif int(flags[b]) == 0:
                o0 = int(offsets[b])
                inv_b = out_flat[o0 : o0 + sz * sz].reshape(sz, sz).copy()
                out.append(0.5 * (inv_b + inv_b.T) if sym_eff else inv_b)
            else:
                out.append(_safe_invert_spd_block(blk) if sym_eff
                    else _safe_invert_small_block(blk, symmetrize=False))
        return out
    return [_safe_invert_small_block(blk, symmetrize=symmetrize) for blk in blocks]


def _apply_csr_gs_sweep(
    indptr: np.ndarray,
    indices: np.ndarray,
    data: np.ndarray,
    diag_inv: np.ndarray,
    rhs: np.ndarray,
    omega: float,
    direction: int,
    *,
    use_compiled_c: bool = True,
) -> np.ndarray:
    """Apply a real or complex forward (``+1``) or backward (``-1``) CSR GS sweep."""
    n = int(rhs.shape[0])
    if n == 0:
        return np.zeros(0, dtype=rhs.dtype)
    dt: Any = (
        np.complex128
        if (np.iscomplexobj(rhs) or np.iscomplexobj(data)
        or np.iscomplexobj(diag_inv))
        else np.float64
    )
    lib_c = _get_mg_compiled_lib() if use_compiled_c else None
    if lib_c is not None:
        u_c = np.zeros(n, dtype=dt)
        lib_c.mg_csr_gs_sweep_f64(
            n, _mg_arr_i32(indptr), _mg_arr_i32(indices),
            np.ascontiguousarray(data, dtype=dt),
            np.ascontiguousarray(diag_inv, dtype=dt),
            float(omega), int(direction), np.ascontiguousarray(rhs, dtype=dt), u_c,
        )
        return u_c
    u = np.zeros(n, dtype=dt)
    for i in range(n) if direction >= 0 else range(n - 1, -1, -1):
        di = diag_inv[i]
        if abs(di) == 0.0:
            continue
        acc = rhs[i]
        for p in range(int(indptr[i]), int(indptr[i + 1])):
            j = int(indices[p])
            if (direction >= 0 and j < i) or (direction < 0 and j > i):
                acc = acc - data[p] * u[j]
        u[i] = omega * di * acc
    return u


def _estimate_spd_smoother_omega(
    n_dim: int,
    apply_a: Callable[[np.ndarray], np.ndarray],
    apply_s_unit: Callable[[np.ndarray], np.ndarray],
    omega_req: float,
    *,
    max_steps: int = 16,
    seed: int = 1729,
) -> float:
    """Bound ``lambda_max(S_unit A)`` to keep symmetric V-cycles strictly SPD."""
    if n_dim <= 0:
        return float(omega_req)
    v = np.random.default_rng(seed).standard_normal(n_dim)
    av = np.asarray(apply_a(v), dtype=np.float64).ravel()
    nrm_a = float(np.dot(v, av))
    if not np.isfinite(nrm_a) or nrm_a <= 1e-30:
        return float(omega_req)
    q_cur, aq_cur = v / math.sqrt(nrm_a), av / math.sqrt(nrm_a)
    q_basis, aq_basis, alphas, betas, beta_prev = [q_cur], [aq_cur], [], [], 0.0
    for _ in range(min(max_steps, n_dim)):
        z = np.asarray(apply_s_unit(aq_cur), dtype=np.float64).ravel()
        alpha_k = float(np.dot(aq_cur, z))
        if not np.isfinite(alpha_k) or alpha_k <= 0.0:
            break
        alphas.append(alpha_k)
        r = z - alpha_k * q_cur - (beta_prev * q_basis[-2] if len(q_basis) >= 2
            else 0.0)
        for qj, aqj in zip(q_basis, aq_basis, strict=True):
            r = r - float(np.dot(aqj, r)) * qj
        ar = np.asarray(apply_a(r), dtype=np.float64).ravel()
        nr_sq = float(np.dot(r, ar))
        if not np.isfinite(nr_sq) or nr_sq <= 1e-26 * max(alpha_k * alpha_k, 1.0):
            break
        beta_k = math.sqrt(nr_sq)
        betas.append(beta_k)
        q_cur, aq_cur, beta_prev = r / beta_k, ar / beta_k, beta_k
        q_basis.append(q_cur)
        aq_basis.append(aq_cur)
    if not alphas:
        return float(omega_req)
    m_sz = len(alphas)
    t_mat = np.diag(np.asarray(alphas, dtype=np.float64))
    if m_sz > 1:
        off = np.asarray(betas[: m_sz - 1], dtype=np.float64)
        t_mat += np.diag(off, 1) + np.diag(off, -1)
    lam_ritz = float(np.max(sla.eigvalsh(t_mat, check_finite=False)))
    tail = betas[m_sz - 1] if len(betas) >= m_sz else 0.0
    lam_bound = max(lam_ritz * (1.15 if m_sz < n_dim else 1.02) + 0.25 * tail, 1.0)
    return float(min(omega_req, 1.6 / lam_bound))


def _estimate_complex_smoother_omega(
    n_dim: int,
    apply_a: Callable[[np.ndarray], np.ndarray],
    apply_s_unit: Callable[[np.ndarray], np.ndarray],
    omega_req: float,
    *,
    max_steps: int = 16,
    seed: int = 1729,
) -> float:
    """Bound spectral radius ``rho(S_unit A)`` for complex smoother damping."""
    if n_dim <= 0:
        return float(omega_req)
    rng = np.random.default_rng(seed)
    v0 = rng.standard_normal(n_dim) + 1j * rng.standard_normal(n_dim)
    nrm0 = float(np.linalg.norm(v0))
    if not np.isfinite(nrm0) or nrm0 <= 1e-30:
        return float(omega_req)
    steps = min(max_steps, n_dim)
    q_basis = [v0 / nrm0]
    h_mat = np.zeros((steps + 1, steps), dtype=np.complex128)
    m_sz = 0
    for k in range(steps):
        w = np.asarray(
            apply_s_unit(np.asarray(apply_a(q_basis[k]),
            dtype=np.complex128).ravel()),
            dtype=np.complex128,
        ).ravel()
        for _ in range(2):
            for j in range(k + 1):
                h_jk = complex(np.vdot(q_basis[j], w))
                h_mat[j, k] += h_jk
                w = w - h_jk * q_basis[j]
        h_next = float(np.linalg.norm(w))
        h_mat[k + 1, k] = h_next
        m_sz = k + 1
        if not np.isfinite(h_next) or h_next <= 1e-13:
            break
        q_basis.append(w / h_next)
    if m_sz == 0:
        return float(omega_req)
    eigs = sla.eigvals(h_mat[:m_sz, :m_sz], check_finite=False)
    eigs_fin = eigs[np.isfinite(eigs)]
    if eigs_fin.size == 0:
        return float(omega_req)
    rho_ritz = float(np.max(np.abs(eigs_fin)))
    tail = float(abs(h_mat[m_sz, m_sz - 1])) if m_sz < steps else 0.0
    rho_bound = max(rho_ritz * (1.15 if m_sz < n_dim else 1.02) + 0.25 * tail, 1.0)
    return float(max(0.1, min(omega_req, 1.5 / rho_bound)))
