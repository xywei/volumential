# SPDX-License-Identifier: MIT
"""Hyperoctahedral B_d symmetry encodings and equivariant target bases."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from itertools import permutations

import numpy as np

from volumential.fmm.pde_conforming.basis._chebyshev import (
    _build_1d_gl_to_cheb_cached,
    _mode_parity,
    _octant_host_tables,
)
from volumential.fmm.pde_conforming.basis._projectors import (
    _PROJECTOR_RANK_RTOL,
    _align_constant_mode_first,
)


#: Lexicographically ordered axis permutations :math:`S_d` for ``dim in (2, 3)``.
_BD_PERMS: dict[int, tuple[tuple[int, ...], ...]] = {
    2: tuple(permutations(range(2))),
    3: tuple(permutations(range(3))),
}

_BD_PERM_TO_IDX: dict[tuple[int, ...], int] = {
    p: idx for perms in _BD_PERMS.values() for idx, p in enumerate(perms)
}


def encode_bd_code(perm: Sequence[int], refl_mask: int) -> int:
    """Encode a hyperoctahedral element ``(perm, refl_mask)`` in :math:`B_d`
    into 6 bits.

    The 6-bit integer layout is ``(perm_idx << 3) | (refl_mask & 7)``, where
    ``perm_idx`` indexes :math:`S_d` in lexicographic order and bit ``b`` of
    ``refl_mask`` flips canonical axis ``b`` prior to applying ``perm``.
    """
    perm_t = tuple(int(a) for a in perm)
    if perm_t not in _BD_PERM_TO_IDX:
        raise ValueError(f"invalid axis permutation {perm_t!r}")
    dim = len(perm_t)
    mask_i = int(refl_mask)
    if mask_i < 0 or mask_i >= (1 << dim):
        raise ValueError(
            f"refl_mask={mask_i} out of range [0, {(1 << dim) - 1}] for dim={dim}"
        )
    return (_BD_PERM_TO_IDX[perm_t] << 3) | mask_i


def decode_bd_code(b_code: int, dim: int) -> tuple[tuple[int, ...], int]:
    """Decode a 6-bit :math:`B_d` code into ``(perm, refl_mask)``."""
    if dim not in _BD_PERMS:
        raise ValueError(f"unsupported dim={dim}; expected 2 or 3")
    code = int(b_code)
    perm_idx = code >> 3
    refl_mask = code & 7
    perms = _BD_PERMS[dim]
    if perm_idx < 0 or perm_idx >= len(perms) or refl_mask >= (1 << dim):
        raise ValueError(f"invalid b_code={code} for dim={dim}")
    return perms[perm_idx], refl_mask


def bd_grid_node_perm(
    q: int, dim: int, perm: Sequence[int], refl_mask: int
) -> np.ndarray:
    """Return canonical ``q^d`` node permutation ``fwd_c`` for ``(perm, refl_mask)``.

    Input axis ``b`` is reflected when ``(refl_mask >> b) & 1`` is set, then
    output axis ``a`` reads input axis ``perm[a]``.
    """
    perm_t = tuple(int(a) for a in perm)
    if dim not in _BD_PERMS or len(perm_t) != dim:
        raise ValueError(f"invalid (dim={dim}, perm={perm_t!r})")
    grid = np.arange(int(q) ** dim, dtype=np.int64).reshape((int(q),) * dim)
    for b in range(dim):
        if (int(refl_mask) >> b) & 1:
            grid = np.flip(grid, axis=b)
    return np.ascontiguousarray(np.transpose(grid, perm_t).ravel(), dtype=np.int64)


def infer_bd_code_from_node_perm(fwd_c: np.ndarray, q: int, dim: int) -> int:
    """Extract and verify the 6-bit :math:`B_d` code of canonical node map
    *fwd_c*.
    """
    if dim not in _BD_PERMS:
        raise ValueError(f"unsupported dim={dim}; expected 2 or 3")
    q_i = int(q)
    n_q = q_i**dim
    arr = np.asarray(fwd_c, dtype=np.int64).ravel()
    if arr.size != n_q:
        raise ValueError(f"expected permutation of length {n_q}, got {arr.size}")
    if q_i < 2:
        return encode_bd_code(tuple(range(dim)), 0)

    xi_1d = np.arange(q_i, dtype=np.float64) - 0.5 * (q_i - 1)
    pts = np.stack(
        [g.ravel() for g in np.meshgrid(*([xi_1d] * dim), indexing="ij")], axis=0
    )
    denom = float(np.sum(pts[0] * pts[0]))
    # pts[:, arr[j]] = R @ pts[:, j]: row b gives how output axes feed input axis b.
    rot = np.round((pts[:, arr] @ pts.T) / denom).astype(np.int64)
    if not np.array_equal(rot @ rot.T, np.eye(dim, dtype=np.int64)):
        raise ValueError("node permutation is not a hyperoctahedral B_d transform")

    perm_list = [0] * dim
    refl_mask = 0
    for b in range(dim):
        a_col = int(np.argmax(np.abs(rot[b])))
        sgn = int(rot[b, a_col])
        if abs(sgn) != 1:
            raise ValueError("node permutation is not a signed permutation")
        perm_list[a_col] = b
        if sgn < 0:
            refl_mask |= 1 << b

    code = encode_bd_code(perm_list, refl_mask)
    expected = bd_grid_node_perm(q_i, dim, perm_list, refl_mask)
    if not np.array_equal(arr, expected):
        raise ValueError("node permutation failed exact B_d verification")
    return code


def build_bd_source_mode_maps(
    modes_act: Sequence[tuple[int, ...]], dim: int
) -> tuple[np.ndarray, np.ndarray, bool]:
    """Build :math:`B_d` parity and :math:`S_d` gather maps for active Chebyshev
    modes.

    Returns ``(src_par_i32, src_perm_gather_i32, is_sd_invariant)`` where for
    canonical forward permutation ``fwd_c = bd_grid_node_perm(q, dim, pi, r)``
    with inverse ``inv_c = argsort(fwd_c)``, the Chebyshev basis satisfies

    .. math::

        (V_{\\mathrm{src}}[\\mathrm{inv\\_c}, :]\\, x)_k
        = (V_{\\mathrm{src}}\\, \\tilde{x})_k, \\quad
        \\tilde{x}_m = (-1)^{\\langle r, \\mathrm{par}(m) \\rangle}\\,
        x_{\\mathrm{gather}[\\pi, m]}.
    """
    if dim not in _BD_PERMS:
        raise ValueError(f"unsupported dim={dim}; expected 2 or 3")
    perms = _BD_PERMS[dim]
    n_src = len(modes_act)
    src_par = np.asarray([_mode_parity(m) for m in modes_act], dtype=np.int32)
    mode_to_idx = {tuple(int(c) for c in m): i for i, m in enumerate(modes_act)}

    gather = np.zeros((len(perms), n_src), dtype=np.int32)
    is_sd_inv = True
    for p_idx, pi in enumerate(perms):
        for m_idx, m_canon in enumerate(modes_act):
            # m_src[a] = m_canon[pi[a]]
            m_src_tuple = tuple(int(m_canon[pi[a]]) for a in range(dim))
            found = mode_to_idx.get(m_src_tuple)
            if found is None:
                is_sd_inv = False
                break
            gather[p_idx, m_idx] = found
        if not is_sd_inv:
            break

    if not is_sd_inv:
        gather = np.broadcast_to(
            np.arange(n_src, dtype=np.int32)[None, :], (len(perms), n_src)
        ).copy()
    return np.ascontiguousarray(src_par), np.ascontiguousarray(gather), is_sd_inv


@dataclass(frozen=True)
class BDEquivariantTargetBasis:
    """Parity-blocked :math:`L^2(w)`-orthonormal :math:`B_d`-equivariant target
    basis.

    Spans the exact live range of ``V_H`` on the canonical ``q^d`` Gauss--Legendre
    grid with condition number ``1.0``, exact diagonal :math:`\\pm 1` reflection
    action under :math:`\\mathbb{Z}_2^d`, and exact orthogonal parity-blocked
    :math:`S_d` permutation matrices ``A_Q_by_perm``.
    """

    dim: int
    q: int
    n_orth: int
    Q_H: np.ndarray
    P_Q: np.ndarray
    q_par: tuple[int, ...]
    perm_list: tuple[tuple[int, ...], ...]
    A_Q_by_perm: tuple[np.ndarray | None, ...]
    M_H_to_Q: np.ndarray
    is_sd_equivariant: bool


def _permute_parity_bits(parity: int, pi: tuple[int, ...]) -> int:
    """Return the axis-parity bitmask after output axis ``a`` reads input
    ``pi[a]``.
    """
    out = 0
    for a, src_a in enumerate(pi):
        if (parity >> src_a) & 1:
            out |= 1 << a
    return out


def build_bd_equivariant_target_basis(
    V_H: np.ndarray,  # noqa: N803
    w_c_unit: np.ndarray,
    q: int,
    dim: int,
    col_parities: Sequence[int],
    *,
    rank_rtol: float = _PROJECTOR_RANK_RTOL,
    verify_tol: float = 1e-11,
) -> BDEquivariantTargetBasis:
    """Construct an :math:`L^2(w)`-orthonormal :math:`B_d`-equivariant basis of
    ``span(V_H)``.

    Performs octant-folded per-parity SVD followed by :math:`S_d` Reynolds
    symmetrization of the orthogonal range projector so that:

    - ``Q_H.T @ diag(w_c_unit) @ Q_H == I`` (condition number ``1``),
    - ``P_Q = Q_H.T * w_c_unit[None, :]`` satisfies ``P_Q @ Q_H == I``,
    - every reflection :math:`r \\in \\mathbb{Z}_2^d` acts diagonally with signs
      ``(-1)**popcount(r & q_par[h])``,
    - every axis permutation :math:`\\pi \\in S_d` acts via an exact orthogonal
      parity-blocked matrix ``A_Q_by_perm[p_idx]`` such that
      ``P_Q[:, inv_c] == A_Q_by_perm[p_idx] @ P_Q`` (and ``None`` for identity).
    """
    if dim not in _BD_PERMS:
        raise ValueError(f"unsupported dim={dim}; expected 2 or 3")
    q_i = int(q)
    n_q, n_tgt_h = int(V_H.shape[0]), int(V_H.shape[1])
    if n_q != q_i**dim or len(col_parities) != n_tgt_h:
        raise ValueError("V_H shape or col_parities does not match the q^d grid")

    work_dt = np.complex128 if np.iscomplexobj(V_H) else np.float64
    sw = np.sqrt(np.asarray(w_c_unit, dtype=np.float64))
    v_w = np.asarray(V_H, dtype=work_dt) * sw[:, None]
    col_norms = np.linalg.norm(v_w, axis=0)
    live = col_norms > 1e-300
    col_sc = np.where(live, col_norms, 1.0)
    v_eq = np.where(live[None, :], v_w / col_sc[None, :], 0.0)

    oct_flat, node_oct, par_signs = _octant_host_tables(dim, q_i)
    n_oct = int(oct_flat.size)
    n_par = 1 << dim
    mult = np.bincount(node_oct, minlength=n_oct).astype(np.float64)
    xi_1d, _, _, _ = _build_1d_gl_to_cheb_cached(q_i)
    pts_c = np.stack(
        [g.ravel() for g in np.meshgrid(*([xi_1d] * dim), indexing="ij")], axis=0
    )

    active_oi_by_p: list[np.ndarray] = []
    for p in range(n_par):
        oi_keep = [
            oi
            for oi in range(n_oct)
            if all(
                not (((p >> ax) & 1) and abs(float(pts_c[ax, oct_flat[oi]])) < 1e-14)
                for ax in range(dim)
            )
        ]
        active_oi_by_p.append(np.asarray(oi_keep, dtype=np.int64))

    par_arr = np.asarray(col_parities, dtype=np.int64)
    u_oct_svds: dict[int, tuple[np.ndarray, np.ndarray]] = {}
    s_max = 0.0
    for p in range(n_par):
        cols = np.flatnonzero(par_arr == p)
        aoi = active_oi_by_p[p]
        if cols.size == 0 or aoi.size == 0:
            continue
        sm = np.sqrt(mult[aoi])
        v_oct_p = v_eq[oct_flat[aoi], :][:, cols] * sm[:, None]
        u_o, s_o, _ = np.linalg.svd(v_oct_p, full_matrices=False)
        u_oct_svds[p] = (u_o, s_o)
        if s_o.size:
            s_max = max(s_max, float(s_o[0]))

    u_full_orig: dict[int, np.ndarray] = {}
    rank_by_p: dict[int, int] = {}
    for p in range(n_par):
        if p not in u_oct_svds:
            u_full_orig[p] = np.zeros((n_q, 0), dtype=work_dt)
            rank_by_p[p] = 0
            continue
        u_o, s_o = u_oct_svds[p]
        r_s = int(np.sum(s_o > float(rank_rtol) * s_max))
        rank_by_p[p] = r_s
        aoi = active_oi_by_p[p]
        sm = np.sqrt(mult[aoi])
        v_oct_pad = np.zeros((n_oct, r_s), dtype=work_dt)
        v_oct_pad[aoi, :] = u_o[:, :r_s] / sm[:, None]
        u_full_orig[p] = par_signs[:, p : p + 1] * v_oct_pad[node_oct, :]

    perms = _BD_PERMS[dim]
    grid_idx = np.arange(n_q, dtype=np.int64).reshape((q_i,) * dim)
    pi_fwd = [
        np.ascontiguousarray(np.transpose(grid_idx, pi).ravel()) for pi in perms
    ]

    # Check if the per-parity ranks are compatible with S_d symmetry
    sd_ranks_compat = all(
        rank_by_p[p] == rank_by_p[_permute_parity_bits(p, pi)]
        for p in range(n_par)
        for pi in perms
    )

    u_cols: list[np.ndarray] = []
    q_par_list: list[int] = []
    is_sd_equivariant = False

    if sd_ranks_compat:
        sym_cols: list[np.ndarray] = []
        sym_pars: list[int] = []
        sd_gap_ok = True
        inv_n_perms = 1.0 / float(len(perms))
        for p in range(n_par):
            r_p = rank_by_p[p]
            if r_p == 0:
                continue
            aoi = active_oi_by_p[p]
            idx_a = oct_flat[aoi]
            s_oct = np.zeros((aoi.size, aoi.size), dtype=work_dt)
            for p_idx, pi in enumerate(perms):
                inv_pi = tuple(int(np.argsort(pi)[a]) for a in range(dim))
                p_src = _permute_parity_bits(p, inv_pi)
                u_src = u_full_orig[p_src]
                if u_src.shape[1] == 0:
                    continue
                u_sub = u_src[pi_fwd[p_idx][idx_a], :]
                s_oct += u_sub @ u_sub.conj().T
            s_oct *= inv_n_perms
            sm = np.sqrt(mult[aoi])
            s_oct_w = s_oct * np.outer(sm, sm)
            s_oct_w = 0.5 * (s_oct_w + s_oct_w.conj().T)
            evals, evecs = np.linalg.eigh(s_oct_w)
            min_top = float(evals[-r_p])
            max_bot = float(evals[-r_p - 1]) if r_p < evals.size else 0.0
            if min_top < 1.0 - 1e-6 or max_bot > 1e-6:
                sd_gap_ok = False
                break
            v_oct_pad = np.zeros((n_oct, r_p), dtype=work_dt)
            v_oct_pad[aoi, :] = evecs[:, -r_p:] / sm[:, None]
            sym_cols.append(par_signs[:, p : p + 1] * v_oct_pad[node_oct, :])
            sym_pars.extend([p] * r_p)

        if sd_gap_ok and sym_cols:
            u_cand = np.ascontiguousarray(np.hstack(sym_cols))
            a_mats: list[np.ndarray | None] = [None]
            eq_ok = True
            for p_idx in range(1, len(perms)):
                fwd_p = pi_fwd[p_idx]
                a_p = np.ascontiguousarray(u_cand.conj().T @ u_cand[fwd_p, :])
                err_p = float(np.max(np.abs(u_cand[fwd_p, :] - u_cand @ a_p)))
                if err_p > verify_tol:
                    eq_ok = False
                    break
                a_mats.append(a_p)
            if eq_ok:
                u_cols = [u_cand]
                q_par_list = sym_pars
                is_sd_equivariant = True
                a_q_by_perm: tuple[np.ndarray | None, ...] = tuple(a_mats)

    if not is_sd_equivariant:
        u_cols = [u_full_orig[p] for p in range(n_par) if rank_by_p[p] > 0]
        q_par_list = [p for p in range(n_par) for _ in range(rank_by_p[p])]
        a_q_by_perm = (None,) * len(perms)

    u_all = (
        np.ascontiguousarray(np.hstack(u_cols))
        if u_cols
        else np.zeros((n_q, 0), dtype=work_dt)
    )
    # Align column 0 with the B_d-invariant constant mode when present in parity 0
    # so logarithmic 2D Laplace displacement-mass terms add cleanly into column 0.
    u_all, rotated_c0 = _align_constant_mode_first(u_all, q_par_list, sw)
    if rotated_c0 and is_sd_equivariant:
        a_q_by_perm = tuple(
            None
            if p_idx == 0
            else np.ascontiguousarray(u_all.conj().T @ u_all[pi_fwd[p_idx], :])
            for p_idx in range(len(perms))
        )
    q_h = np.ascontiguousarray(u_all / sw[:, None])
    p_q = np.ascontiguousarray(u_all.conj().T * sw[None, :])
    m_h_to_q = np.ascontiguousarray(p_q @ np.asarray(V_H, dtype=work_dt))
    return BDEquivariantTargetBasis(
        dim=dim,
        q=q_i,
        n_orth=int(q_h.shape[1]),
        Q_H=q_h,
        P_Q=p_q,
        q_par=tuple(q_par_list),
        perm_list=perms,
        A_Q_by_perm=a_q_by_perm,
        M_H_to_Q=m_h_to_q,
        is_sd_equivariant=is_sd_equivariant,
    )
