# SPDX-License-Identifier: MIT
"""Small-block linear algebra, RAS/Jacobi inversion, GS sweeps, and damping."""

from __future__ import annotations

import math
from collections.abc import (
    Callable,
    Sequence,
)

import numpy as np
from scipy import linalg as sla

from volumential.fmm._omg_bie_kernels import (
    load_omg_bie_aot_helpers as _get_mg_compiled_lib,
)
from volumential.fmm.octree_bie_multigrid.types import (
    StrongCouplingNorm,
    _mg_arr_f64,
    _mg_arr_i32,
    _mg_arr_i64,
)


def _safe_ras_own_rows(
    mat: np.ndarray, own_start: int, own_end: int
) -> np.ndarray:
    """Compute ``inv(mat)[own_start:own_end, :]`` via LU solve on ``mat.T``."""
    n = mat.shape[0]
    n_own = own_end - own_start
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
    """Compute ``inv(mat)[o0:o1, :]`` for a batch of patches via C99+OpenMP."""
    n_p = len(mats)
    if n_p == 0:
        return []
    is_real_f64 = all(
        (not np.iscomplexobj(m)) and m.ndim == 2 and m.shape[0] == m.shape[1]
        for m in mats
    )
    lib_c = _get_mg_compiled_lib() if (use_compiled_c and is_real_f64) else None
    if lib_c is not None and n_p >= 2:
        sizes = np.array([int(m.shape[0]) for m in mats], dtype=np.int64)
        own_s = np.array([int(sl[0]) for sl in own_slices], dtype=np.int64)
        own_e = np.array([int(sl[1]) for sl in own_slices], dtype=np.int64)
        n_owns = np.maximum(own_e - own_s, 0)
        in_offs = np.zeros(n_p, dtype=np.int64)
        out_offs = np.zeros(n_p, dtype=np.int64)
        if n_p > 1:
            np.cumsum(sizes[:-1] * sizes[:-1], out=in_offs[1:])
            np.cumsum(n_owns[:-1] * sizes[:-1], out=out_offs[1:])
        tot_in = int(np.sum(sizes * sizes))
        tot_out = int(np.sum(n_owns * sizes))
        in_flat = np.empty(max(1, tot_in), dtype=np.float64)
        for p, m in enumerate(mats):
            sz = int(sizes[p])
            if sz > 0:
                o0 = int(in_offs[p])
                in_flat[o0 : o0 + sz * sz] = np.ascontiguousarray(
                    m, dtype=np.float64
                ).ravel()
        out_flat = np.empty(max(1, tot_out), dtype=np.float64)
        flags = np.zeros(n_p, dtype=np.int32)
        lib_c.mg_batch_ras_own_rows_f64(
            int(n_p),
            _mg_arr_i64(sizes),
            _mg_arr_i64(own_s),
            _mg_arr_i64(own_e),
            _mg_arr_i64(in_offs),
            _mg_arr_i64(out_offs),
            _mg_arr_f64(in_flat),
            _mg_arr_f64(out_flat),
            _mg_arr_i32(flags),
            int(n_threads),
        )
        out: list[np.ndarray] = []
        for p, m in enumerate(mats):
            sz = int(sizes[p])
            no = int(n_owns[p])
            if sz == 0 or no == 0:
                out.append(np.zeros((no, sz), dtype=np.float64))
            elif int(flags[p]) == 0:
                o0 = int(out_offs[p])
                out.append(out_flat[o0 : o0 + no * sz].reshape(no, sz).copy())
            else:
                out.append(_safe_ras_own_rows(m, int(own_s[p]), int(own_e[p])))
        return out
    return [
        _safe_ras_own_rows(m, sl[0], sl[1])
        for m, sl in zip(mats, own_slices, strict=True)
    ]


def _safe_invert_small_block(
    mat: np.ndarray, *, symmetrize: bool = False
) -> np.ndarray:
    """Invert a small dense block with SVD pseudoinverse fallback if singular."""
    if mat.shape[0] == 0:
        return np.zeros_like(mat)
    work = 0.5 * (mat + mat.T) if (symmetrize and not np.iscomplexobj(mat)) else mat
    try:
        inv = sla.inv(work, check_finite=False)
        if np.all(np.isfinite(inv)):
            if symmetrize and not np.iscomplexobj(inv):
                return 0.5 * (inv + inv.T)
            return inv
    except sla.LinAlgError:
        pass
    inv = np.asarray(sla.pinv(work, rtol=1e-12, check_finite=False))
    if symmetrize and not np.iscomplexobj(inv):
        return 0.5 * (inv + inv.T)
    return inv


def _safe_invert_spd_block(mat: np.ndarray) -> np.ndarray:
    """Invert a real symmetric block with Cholesky/spectral SPD guarantee."""
    if mat.shape[0] == 0:
        return np.zeros_like(mat)
    work = 0.5 * (mat + mat.T)
    try:
        cho = sla.cho_factor(work, lower=True, check_finite=False)
        inv = sla.cho_solve(
            cho, np.eye(work.shape[0], dtype=np.float64), check_finite=False
        )
        if np.all(np.isfinite(inv)):
            return 0.5 * (inv + inv.T)
    except sla.LinAlgError:
        pass
    eigvals, eigvecs = sla.eigh(work, check_finite=False)
    max_ev = float(np.max(np.abs(eigvals))) if eigvals.size > 0 else 1.0
    floor = max(1e-12 * max(max_ev, 1.0), 1e-15)
    safe_ev = np.maximum(eigvals, floor)
    inv = (eigvecs / safe_ev[None, :]) @ eigvecs.T
    return 0.5 * (inv + inv.T)


def _safe_invert_spd_pinv_block(
    mat: np.ndarray, *, rtol: float = 1e-11
) -> np.ndarray:
    """Return symmetric positive-semidefinite pseudoinverse of ``mat``.

    Drops eigenvalues below ``rtol * max_eig`` so rank-deficient bottom-level
    systems (e.g. empty corners in an embedded trilinear-hat hierarchy) yield
    a bounded, strictly symmetric positive-semidefinite coarse solver.
    """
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
    n = int(mat.shape[0])
    if n == 0:
        return np.zeros((0, 0), dtype=np.float64)
    work = 0.5 * (mat + mat.T)
    try:
        l_mat = sla.cholesky(work, lower=True, check_finite=False)
        if np.all(np.isfinite(l_mat)):
            return l_mat
    except sla.LinAlgError:
        pass
    eigvals, eigvecs = sla.eigh(work, check_finite=False)
    max_ev = float(np.max(np.abs(eigvals))) if eigvals.size > 0 else 1.0
    floor = max(1e-12 * max(max_ev, 1.0), 1e-15)
    safe_ev = np.maximum(eigvals, floor)
    spd = (eigvecs * safe_ev[None, :]) @ eigvecs.T
    spd = 0.5 * (spd + spd.T)
    return sla.cholesky(spd, lower=True, check_finite=False)


def _compute_block_norm(
    blk: np.ndarray, norm_kind: StrongCouplingNorm
) -> float:
    """Compute Frobenius or spectral operator norm of a dense block."""
    if blk.size == 0:
        return 0.0
    if norm_kind == "frobenius":
        return float(np.linalg.norm(blk, ord="fro"))
    return float(np.linalg.norm(blk, ord=2))


def _batch_invert_blocks(
    blocks: Sequence[np.ndarray],
    *,
    symmetrize: bool = False,
    use_compiled_c: bool = True,
    n_threads: int = 0,
) -> list[np.ndarray]:
    """Invert a sequence of small square blocks using compiled C99+OpenMP."""
    n_b = len(blocks)
    if n_b == 0:
        return []
    is_real_f64 = all(
        (not np.iscomplexobj(blk)) and blk.ndim == 2 and blk.shape[0] == blk.shape[1]
        for blk in blocks
    )
    lib_c = _get_mg_compiled_lib() if (use_compiled_c and is_real_f64) else None
    if lib_c is not None and n_b >= 4:
        sizes = np.array([int(blk.shape[0]) for blk in blocks], dtype=np.int64)
        offsets = np.zeros(n_b, dtype=np.int64)
        if n_b > 1:
            np.cumsum(sizes[:-1] * sizes[:-1], out=offsets[1:])
        tot = int(np.sum(sizes * sizes))
        in_flat = np.empty(max(1, tot), dtype=np.float64)
        for b, blk in enumerate(blocks):
            sz = int(sizes[b])
            if sz > 0:
                o0 = int(offsets[b])
                in_flat[o0 : o0 + sz * sz] = np.ascontiguousarray(
                    blk, dtype=np.float64
                ).ravel()
        out_flat = np.empty_like(in_flat)
        flags = np.zeros(n_b, dtype=np.int32)
        lib_c.mg_batch_invert_blocks_f64(
            int(n_b),
            _mg_arr_i64(sizes),
            _mg_arr_i64(offsets),
            _mg_arr_f64(in_flat),
            _mg_arr_f64(out_flat),
            _mg_arr_i32(flags),
            1 if symmetrize else 0,
            int(n_threads),
        )
        out: list[np.ndarray] = []
        for b, blk in enumerate(blocks):
            sz = int(sizes[b])
            if sz == 0:
                out.append(np.zeros((0, 0), dtype=np.float64))
            elif int(flags[b]) == 0:
                o0 = int(offsets[b])
                inv_b = out_flat[o0 : o0 + sz * sz].reshape(sz, sz).copy()
                if symmetrize:
                    inv_b = 0.5 * (inv_b + inv_b.T)
                out.append(inv_b)
            else:
                out.append(
                    _safe_invert_spd_block(blk)
                    if symmetrize
                    else _safe_invert_small_block(blk, symmetrize=False)
                )
        return out
    return [
        _safe_invert_small_block(blk, symmetrize=symmetrize) for blk in blocks
    ]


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
    """Apply a forward (``+1``) or backward (``-1``) CSR point GS sweep."""
    n = int(rhs.shape[0])
    if n == 0:
        return np.zeros(0, dtype=rhs.dtype)
    if (
        use_compiled_c
        and not np.iscomplexobj(rhs)
        and not np.iscomplexobj(data)
    ):
        lib_c = _get_mg_compiled_lib()
        if lib_c is not None:
            r_c = np.ascontiguousarray(rhs, dtype=np.float64)
            u_c = np.zeros(n, dtype=np.float64)
            lib_c.mg_csr_gs_sweep_f64(
                int(n),
                _mg_arr_i32(indptr),
                _mg_arr_i32(indices),
                _mg_arr_f64(data),
                _mg_arr_f64(diag_inv),
                float(omega),
                int(direction),
                _mg_arr_f64(r_c),
                _mg_arr_f64(u_c),
            )
            return u_c
    u = np.zeros(n, dtype=rhs.dtype)
    rng_i = range(n) if direction >= 0 else range(n - 1, -1, -1)
    for i in rng_i:
        di = float(diag_inv[i])
        if di == 0.0:
            continue
        p0, p1 = int(indptr[i]), int(indptr[i + 1])
        acc = rhs[i]
        for p in range(p0, p1):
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
    """Bound ``lambda_max(S_unit A)`` to keep symmetric V-cycles strictly SPD.

    Runs reorthogonalized ``A``-inner-product Lanczos on ``S_unit A`` and caps
    ``omega <= 1.8 / lambda_bound < 2 / lambda_max`` so that the symmetrized
    smoother ``W + W^T - W^T A W`` remains strictly positive definite.
    """
    if n_dim <= 0:
        return float(omega_req)
    rng = np.random.default_rng(seed)
    v = rng.standard_normal(n_dim)
    av = np.asarray(apply_a(v), dtype=np.float64).ravel()
    nrm_a = float(np.dot(v, av))
    if not np.isfinite(nrm_a) or nrm_a <= 1e-30:
        return float(omega_req)
    inv_nrm = 1.0 / math.sqrt(nrm_a)
    q_cur = v * inv_nrm
    aq_cur = av * inv_nrm
    q_basis: list[np.ndarray] = [q_cur]
    aq_basis: list[np.ndarray] = [aq_cur]
    beta_prev = 0.0
    alphas: list[float] = []
    betas: list[float] = []
    steps = min(max_steps, n_dim)
    for _ in range(steps):
        z = np.asarray(apply_s_unit(aq_cur), dtype=np.float64).ravel()
        alpha_k = float(np.dot(aq_cur, z))
        if not np.isfinite(alpha_k) or alpha_k <= 0.0:
            break
        alphas.append(alpha_k)
        q_prev = q_basis[-2] if len(q_basis) >= 2 else None
        r = z - alpha_k * q_cur
        if q_prev is not None:
            r = r - beta_prev * q_prev
        for qj, aqj in zip(q_basis, aq_basis, strict=True):
            r = r - float(np.dot(aqj, r)) * qj
        ar = np.asarray(apply_a(r), dtype=np.float64).ravel()
        nr_sq = float(np.dot(r, ar))
        if not np.isfinite(nr_sq) or nr_sq <= 1e-26 * max(alpha_k * alpha_k, 1.0):
            break
        beta_k = math.sqrt(nr_sq)
        betas.append(beta_k)
        q_cur = r / beta_k
        aq_cur = ar / beta_k
        q_basis.append(q_cur)
        aq_basis.append(aq_cur)
        beta_prev = beta_k
    if not alphas:
        return float(omega_req)
    m_sz = len(alphas)
    t_mat = np.diag(np.asarray(alphas, dtype=np.float64))
    if m_sz > 1:
        off = np.asarray(betas[: m_sz - 1], dtype=np.float64)
        t_mat += np.diag(off, 1) + np.diag(off, -1)
    lam_ritz = float(np.max(sla.eigvalsh(t_mat, check_finite=False)))
    tail = betas[m_sz - 1] if len(betas) >= m_sz else 0.0
    margin = 1.15 if m_sz < n_dim else 1.02
    lam_bound = max(lam_ritz * margin + 0.25 * tail, 1.0)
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
    """Bound spectral radius ``rho(S_unit A)`` for complex smoother damping.

    Runs reorthogonalized complex Arnoldi on ``T = S_unit A`` in the Euclidean
    Hermitian inner product and caps ``omega <= 1.5 / rho_bound`` so that
    complex-valued (e.g., Helmholtz) coarse smoothers damp high-frequency
    modes without amplifying them across V/W-cycle recursions.
    """
    if n_dim <= 0:
        return float(omega_req)
    rng = np.random.default_rng(seed)
    v0 = rng.standard_normal(n_dim) + 1j * rng.standard_normal(n_dim)
    nrm0 = float(np.linalg.norm(v0))
    if not np.isfinite(nrm0) or nrm0 <= 1e-30:
        return float(omega_req)
    steps = min(max_steps, n_dim)
    q_basis: list[np.ndarray] = [v0 / nrm0]
    h_mat = np.zeros((steps + 1, steps), dtype=np.complex128)
    m_sz = 0
    for k in range(steps):
        aq = np.asarray(apply_a(q_basis[k]), dtype=np.complex128).ravel()
        w = np.asarray(apply_s_unit(aq), dtype=np.complex128).ravel()
        # Twice-iterated modified Gram-Schmidt in Hermitian inner product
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
    h_sub = h_mat[:m_sz, :m_sz]
    eigs = sla.eigvals(h_sub, check_finite=False)
    eigs_fin = eigs[np.isfinite(eigs)]
    if eigs_fin.size == 0:
        return float(omega_req)
    rho_ritz = float(np.max(np.abs(eigs_fin)))
    tail = float(abs(h_mat[m_sz, m_sz - 1])) if m_sz < steps else 0.0
    margin = 1.15 if m_sz < n_dim else 1.02
    rho_bound = max(rho_ritz * margin + 0.25 * tail, 1.0)
    return float(max(0.1, min(omega_req, 1.5 / rho_bound)))
