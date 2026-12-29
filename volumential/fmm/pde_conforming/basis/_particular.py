# SPDX-License-Identifier: MIT
"""Exact O_h-symmetric particular solvers and oblique muted-bubble stripping."""

from __future__ import annotations

import sys
from functools import lru_cache
from itertools import product

import numpy as np

from volumential.fmm.pde_conforming.basis._chebyshev import (
    _add_deriv_axes,
    _cheb_to_monomial_1d,
    _detect_symmetric_tensor_octant,
    _homogeneous_monomial_layer_data,
    _laplacian_parity_blocks,
    _mode_parity,
    _pts_cache_key,
)
from volumential.fmm.pde_conforming.basis._projectors import (
    _MAX_P_ACT_NORM,
)


@lru_cache(maxsize=64)
def _build_particular_solver_derivatives_cached(
    dim: int,
    modes_key: tuple[tuple[int, ...], ...],
    pts_key: tuple[tuple[int, ...], str, bytes],
    sigma_hat: float | complex,
    alphas_key: tuple[tuple[int, ...], ...],
    max_neumann_terms: int,
    pde_kind: str,
    tensor_comps: tuple[int, ...],
    mu: float | complex | None,
    nu: float | complex | None,
) -> tuple[tuple[tuple[int, ...], np.ndarray], ...]:
    """Cached parity-blocked core of :func:`_build_particular_solver_derivatives`."""
    pts_shape, pts_dt, pts_bytes = pts_key
    pts_unit = np.frombuffer(pts_bytes, dtype=np.dtype(pts_dt)).reshape(pts_shape)
    n_src = len(modes_key)
    n_q = pts_unit.shape[1]
    n_par = 1 << dim
    is_complex = any(
        isinstance(v, complex) and v.imag != 0.0 for v in (sigma_hat, mu, nu)
    )
    work_dtype = np.complex128 if is_complex else np.float64

    modes_arr = np.asarray(modes_key, dtype=np.int32)
    max_1d = int(np.max(modes_arr))
    cheb_to_mon_1d = _cheb_to_monomial_1d(max_1d)
    weights = np.array([1 << ax for ax in range(dim)], dtype=np.int32)
    mode_par = ((modes_arr & 1) @ weights).astype(np.int32)
    cols_by_par = [np.flatnonzero(mode_par == p) for p in range(n_par)]

    # Expand each parity sector independently: 2^d x smaller columns throughout!
    max_src_deg = int(np.max(np.sum(modes_arr, axis=1)))
    f_by_par_deg: list[dict[int, np.ndarray]] = [{} for _ in range(n_par)]
    for p in range(n_par):
        cols_p = cols_by_par[p]
        if cols_p.size == 0:
            continue
        m_p = modes_arr[cols_p]
        p_axes = [cheb_to_mon_1d[:, m_p[:, ax]] for ax in range(dim)]
        for d in range(max_src_deg + 1):
            _, exps_d, _, _, by_par_d = _homogeneous_monomial_layer_data(dim, d)
            r_idx = by_par_d[p]
            if r_idx.size == 0:
                continue
            e_p = exps_d[r_idx]
            in_b = np.all(e_p <= max_1d, axis=1)
            if not np.any(in_b):
                continue
            e_sub = e_p[in_b]
            vals = p_axes[0][e_sub[:, 0]]
            for ax in range(1, dim):
                vals = vals * p_axes[ax][e_sub[:, ax]]
            if np.any(vals):
                blk = np.zeros((r_idx.size, cols_p.size), dtype=work_dtype)
                blk[in_b, :] = vals
                f_by_par_deg[p][d] = blk

    use_neumann = sigma_hat != 0.0 and pde_kind in (
        "laplace",
        "helmholtz",
        "yukawa",
        "brinkmanlet",
    )
    n_terms = max_neumann_terms if use_neumann else 1
    u1_by_par_deg: list[dict[int, np.ndarray]] = [{} for _ in range(n_par)]
    for p in range(n_par):
        cur = f_by_par_deg[p]
        if not cur:
            continue
        u1_p = u1_by_par_deg[p]
        last_max = 0.0
        for j in range(n_terms):
            nxt: dict[int, np.ndarray] = {}
            max_nrm = 0.0
            for d, c_p in cur.items():
                _, _, s_p = _laplacian_parity_blocks(dim, d)[p]
                u_p = s_p @ c_p
                if j > 0:
                    u_p = (-sigma_hat) * u_p
                nrm = float(np.max(np.abs(u_p))) if u_p.size else 0.0
                max_nrm = max(max_nrm, nrm)
                d_u = d + 2
                nxt[d_u] = u_p if d_u not in nxt else (nxt[d_u] + u_p)
                u1_p[d_u] = u_p.copy() if d_u not in u1_p else (u1_p[d_u] + u_p)
            cur = nxt
            last_max = max_nrm
            if use_neumann and max_nrm < 1e-16:
                break
        if use_neumann and last_max > 1e-10:
            raise RuntimeError(
                "Neumann particular solver did not converge for "
                f"sigma_hat={sigma_hat!r} (tail={last_max:.2e}); "
                "box size exceeds supported wave-resolution limit."
            )

    needs_u2 = pde_kind in (
        "biharmonic",
        "stokeslet",
        "elasticity",
        "stresslet",
        "brinkmanlet",
    )
    u2_by_par_deg: list[dict[int, np.ndarray]] = [{} for _ in range(n_par)]
    if needs_u2:
        for p in range(n_par):
            for d, c_p in u1_by_par_deg[p].items():
                _, _, s_p = _laplacian_parity_blocks(dim, d)[p]
                u2_p = s_p @ c_p
                d_u2 = d + 2
                u2_par = u2_by_par_deg[p]
                u2_par[d_u2] = (
                    u2_p if d_u2 not in u2_par else (u2_par[d_u2] + u2_p)
                )

    max_u_deg = max(
        (max(d_map.keys(), default=0) for d_map in (*u1_by_par_deg, *u2_by_par_deg)),
        default=0,
    )
    sym_oct = _detect_symmetric_tensor_octant(pts_unit, dim)
    if sym_oct is not None:
        oct_flat, node_oct, par_signs = sym_oct
        t_eval = 2.0 * pts_unit[:, oct_flat]
    else:
        oct_flat = node_oct = par_signs = None
        t_eval = 2.0 * pts_unit
    pows = [
        np.vstack([t_eval[ax] ** k for k in range(max_u_deg + 1)])
        for ax in range(dim)
    ]

    # Single-broadcast parity-blocked (and octant-folded on GL grids) evaluation
    def _eval_monomial_deriv(
        u_by_par: list[dict[int, np.ndarray]], d_alpha: tuple[int, ...]
    ) -> np.ndarray:
        d_ord = sum(d_alpha)
        alpha_arr = np.asarray(d_alpha, dtype=np.int32)
        alpha_par = _mode_parity(d_alpha)
        mat = np.zeros((n_q, n_src), dtype=work_dtype)
        for p in range(n_par):
            cols_p = cols_by_par[p]
            u_p = u_by_par[p]
            if cols_p.size == 0 or not u_p:
                continue
            v_blocks: list[np.ndarray] = []
            c_blocks: list[np.ndarray] = []
            for d, c_p in u_p.items():
                if d < d_ord:
                    continue
                _, exps_d, _, _, by_par_d = _homogeneous_monomial_layer_data(dim, d)
                e_p = exps_d[by_par_d[p]]
                mask = np.all(e_p >= alpha_arr[None, :], axis=1)
                if not np.any(mask):
                    continue
                e_keep = e_p[mask]
                rem = e_keep - alpha_arr[None, :]
                fac = np.ones(e_keep.shape[0], dtype=np.float64)
                for ax in range(dim):
                    da = d_alpha[ax]
                    if da > 0:
                        ea = e_keep[:, ax].astype(np.float64)
                        for m_idx in range(da):
                            fac *= 2.0 * (ea - m_idx)
                v_d = pows[0][rem[:, 0]]
                for ax in range(1, dim):
                    v_d = v_d * pows[ax][rem[:, ax]]
                v_blocks.append(v_d)
                c_blocks.append(fac[:, None] * c_p[mask, :])
            if not v_blocks:
                continue
            v_all = np.vstack(v_blocks)  # (n_mon_p, n_eval)
            c_all = np.vstack(c_blocks)  # (n_mon_p, n_src_p)
            sub_eval = v_all.T @ c_all  # (n_eval, n_src_p)
            if sym_oct is not None:
                assert node_oct is not None and par_signs is not None
                p_out = p ^ alpha_par
                mat[:, cols_p] = (
                    par_signs[:, p_out : p_out + 1] * sub_eval[node_oct, :]
                )
            else:
                mat[:, cols_p] = sub_eval
        return mat

    out_items: list[tuple[tuple[int, ...], np.ndarray]] = []
    for d_alpha in alphas_key:
        if pde_kind in ("laplace", "helmholtz", "yukawa"):
            mat = _eval_monomial_deriv(u1_by_par_deg, d_alpha)
        elif pde_kind == "biharmonic":
            mat = _eval_monomial_deriv(u2_by_par_deg, d_alpha)
        elif pde_kind in ("stokeslet", "brinkmanlet"):
            assert mu is not None and len(tensor_comps) == 2
            ic, jc = tensor_comps
            mat = _eval_monomial_deriv(
                u2_by_par_deg, _add_deriv_axes(d_alpha, ic, jc)
            )
            if ic == jc:
                mat = mat + _eval_monomial_deriv(u1_by_par_deg, d_alpha)
            mat = (-1.0 / mu) * mat
        elif pde_kind == "elasticity":
            assert mu is not None and nu is not None and len(tensor_comps) == 2
            ic, jc = tensor_comps
            mat = (-1.0 / (2.0 * mu * (1.0 - nu))) * _eval_monomial_deriv(
                u2_by_par_deg, _add_deriv_axes(d_alpha, ic, jc)
            )
            if ic == jc:
                mat = mat + (-1.0 / mu) * _eval_monomial_deriv(
                    u1_by_par_deg, d_alpha
                )
        elif pde_kind == "stresslet":
            assert len(tensor_comps) == 3
            ic, jc, kc = tensor_comps
            mat = (-2.0) * _eval_monomial_deriv(
                u2_by_par_deg, _add_deriv_axes(d_alpha, ic, jc, kc)
            )
            for a_i, b_i, c_i in ((ic, jc, kc), (ic, kc, jc), (jc, kc, ic)):
                if a_i == b_i:
                    mat = mat - _eval_monomial_deriv(
                        u1_by_par_deg, _add_deriv_axes(d_alpha, c_i)
                    )
        else:
            raise ValueError(f"unsupported pde_kind={pde_kind!r}")
        arr = np.ascontiguousarray(mat)
        arr.setflags(write=False)
        out_items.append((d_alpha, arr))
    return tuple(out_items)


def _build_particular_solver_derivatives(
    dim: int,
    modes_src: list[tuple[int, ...]],
    pts_unit: np.ndarray,
    *,
    sigma_hat: float | complex = 0.0,
    deriv_alphas: list[tuple[int, ...]] | None = None,
    max_neumann_terms: int = 24,
    pde_kind: str = "laplace",
    tensor_comps: tuple[int, ...] = (),
    mu: float | complex | None = None,
    nu: float | complex | None = None,
) -> dict[tuple[int, ...], np.ndarray]:
    """Build exact :math:`O_h`-symmetric particular-solution matrices
    ``S_up[alpha]``.
    """
    unique_alphas = tuple(
        dict.fromkeys([(0,) * dim] if deriv_alphas is None else deriv_alphas)
    )
    cached = _build_particular_solver_derivatives_cached(
        int(dim),
        tuple(modes_src),
        _pts_cache_key(pts_unit),
        sigma_hat,
        unique_alphas,
        int(max_neumann_terms),
        str(pde_kind),
        tuple(tensor_comps),
        mu,
        nu,
    )
    return {a: arr.copy() for a, arr in cached}


def _build_exact_oh_symmetric_particular_solver_cheb(
    dim: int,
    modes_src: list[tuple[int, ...]],
    pts_unit: np.ndarray,
) -> np.ndarray:
    """Laplace wrapper returning ``S_up (n_q, n_src)`` for
    :math:`(-\\Delta_{\\text{unit}}) u_p = f_m`.
    """
    return _build_particular_solver_derivatives(
        dim, modes_src, pts_unit, sigma_hat=0.0, deriv_alphas=[(0,) * dim]
    )[(0,) * dim]


def _degree_priority_pivots(
    M_norm: np.ndarray,  # noqa: N803
    order: list[int],
    k: int,
    tau: float = 0.5,
) -> list[int]:
    """Choose *k* pivot rows of *M_norm* by pivoted Gram--Schmidt with degree
    priority.
    """
    if not order:
        return []
    cand = np.asarray(order, dtype=np.int64)
    r_mat = np.array(
        M_norm[cand], dtype=np.result_type(M_norm.dtype, np.float64)
    )
    taken = np.zeros(len(cand), dtype=bool)
    piv: list[int] = []
    for _ in range(k):
        nr = np.linalg.norm(r_mat, axis=1)
        nr[taken] = -1.0
        mx = float(np.max(nr))
        if mx <= 1e-10:
            break
        j = int(np.flatnonzero(nr >= tau * mx)[0])
        taken[j] = True
        piv.append(int(cand[j]))
        v = r_mat[j] / nr[j]
        for _rep in range(2):
            r_mat -= np.outer(r_mat @ v.conj(), v)
    return piv


@lru_cache(maxsize=64)
def _strip_muted_bubbles_basis_cached(
    dim: int,
    modes_key: tuple[tuple[int, ...], ...],
    pts_key: tuple[tuple[int, ...], str, bytes],
    sigma_hat: float | complex,
    alphas_key: tuple[tuple[int, ...], ...],
    pde_kind: str,
    tensor_comps: tuple[int, ...],
    mu: float | complex | None,
    nu: float | complex | None,
) -> tuple[
    np.ndarray,
    np.ndarray,
    np.ndarray,
    tuple[tuple[tuple[int, ...], np.ndarray], ...],
]:
    """Cached core implementation of :func:`_strip_muted_bubbles_basis`."""
    pts_shape, pts_dt, pts_bytes = pts_key
    pts_unit = np.frombuffer(pts_bytes, dtype=np.dtype(pts_dt)).reshape(pts_shape)
    n_src = len(modes_key)
    n_q = pts_unit.shape[1]
    is_complex = any(
        isinstance(v, complex) and v.imag != 0.0 for v in (sigma_hat, mu, nu)
    )
    work_dtype = np.complex128 if is_complex else np.float64
    is_fourth_order = pde_kind in (
        "biharmonic",
        "stokeslet",
        "elasticity",
        "stresslet",
        "brinkmanlet",
    )
    min_deg = 8 if is_fourth_order else 4
    max_d = max(max(m) for m in modes_key)

    def _freeze_empty() -> tuple[
        np.ndarray,
        np.ndarray,
        np.ndarray,
        tuple[tuple[tuple[int, ...], np.ndarray], ...],
    ]:
        eye = np.eye(n_src, dtype=work_dtype)
        p_mut = np.zeros((0, n_src), dtype=work_dtype)
        u_empty = np.zeros((n_q, 0), dtype=work_dtype)
        for arr in (eye, p_mut, u_empty):
            arr.setflags(write=False)
        return eye, eye, p_mut, tuple((a, u_empty) for a in alphas_key)

    if max_d < min_deg:
        return _freeze_empty()

    grid_sz = max_d + 1
    strides = np.array(
        [grid_sz ** (dim - 1 - a) for a in range(dim)], dtype=np.int64
    )
    modes_arr = np.asarray(modes_key, dtype=np.int64)
    mode_flat = (modes_arr @ strides).astype(np.int64)
    valid_grid = np.zeros(grid_sz**dim, dtype=bool)
    valid_grid[mode_flat] = True
    invalid_flat = np.flatnonzero(~valid_grid)

    d1 = np.zeros((grid_sz, grid_sz), dtype=np.float64)
    for n in range(1, grid_sz):
        for k in range(n - 1, -1, -2):
            d1[k, n] = 2.0 * n * (0.5 if k == 0 else 1.0)
    d2 = 4.0 * (d1 @ d1)
    d4 = d2 @ d2 if is_fourth_order else None

    phi_pow_poly = (
        np.array([1.0, 0.0, -4.0, 0.0, 6.0, 0.0, -4.0, 0.0, 1.0])
        if is_fourth_order
        else np.array([1.0, 0.0, -2.0, 0.0, 1.0])
    )
    c2m = _cheb_to_monomial_1d(max_d)
    m2c = np.linalg.inv(c2m)
    max_w = max_d - min_deg
    n_w = max_w + 1
    bub_poly_mat = np.zeros((grid_sz, n_w), dtype=np.float64)
    for k_w in range(n_w):
        pb = np.convolve(c2m[: k_w + 1, k_w], phi_pow_poly)
        bub_poly_mat[: len(pb), k_w] = pb
    b_cheb = np.ascontiguousarray((m2c @ bub_poly_mat).T)  # (n_w, grid_sz)
    d2b_cheb = np.ascontiguousarray(b_cheb @ d2.T)
    d4b_cheb = np.ascontiguousarray(b_cheb @ d4.T) if d4 is not None else None

    def _tensor_rows(mats: list[np.ndarray]) -> tuple[np.ndarray, np.ndarray]:
        clean = [np.where(np.abs(m) > 1e-14, m, 0.0) for m in mats]
        nz = [np.abs(m) > 1e-14 for m in mats]
        if dim == 2:
            vals = (clean[0][:, None, :, None] * clean[1][None, :, None, :]).reshape(
                n_w**2, grid_sz**2
            )
            mask = (nz[0][:, None, :, None] & nz[1][None, :, None, :]).reshape(
                n_w**2, grid_sz**2
            )
        else:
            vals = (
                clean[0][:, None, None, :, None, None]
                * clean[1][None, :, None, None, :, None]
                * clean[2][None, None, :, None, None, :]
            ).reshape(n_w**3, grid_sz**3)
            mask = (
                nz[0][:, None, None, :, None, None]
                & nz[1][None, :, None, None, :, None]
                & nz[2][None, None, :, None, None, :]
            ).reshape(n_w**3, grid_sz**3)
        return vals, mask

    n_bub = n_w**dim
    m_all = np.zeros((n_bub, n_src), dtype=work_dtype)
    valid_bub = np.ones(n_bub, dtype=bool)
    terms: list[tuple[list[np.ndarray], float | complex]] = []
    if not is_fourth_order:
        for diff_ax in range(dim):
            terms.append(
                ([d2b_cheb if a == diff_ax else b_cheb for a in range(dim)], -1.0)
            )
        if sigma_hat != 0.0:
            terms.append(([b_cheb] * dim, sigma_hat))
    else:
        assert d4b_cheb is not None
        for ax in range(dim):
            terms.append(
                ([d4b_cheb if a == ax else b_cheb for a in range(dim)], 1.0)
            )
        for ax1 in range(dim):
            for ax2 in range(ax1 + 1, dim):
                terms.append(
                    (
                        [
                            d2b_cheb if a in (ax1, ax2) else b_cheb
                            for a in range(dim)
                        ],
                        2.0,
                    )
                )
        if sigma_hat != 0.0:
            for diff_ax in range(dim):
                terms.append(
                    (
                        [d2b_cheb if a == diff_ax else b_cheb for a in range(dim)],
                        -sigma_hat,
                    )
                )

    for mats, scale in terms:
        t_vals, t_mask = _tensor_rows(mats)
        if invalid_flat.size > 0:
            valid_bub &= ~np.any(t_mask[:, invalid_flat], axis=1)
        m_all += scale * t_vals[:, mode_flat]

    valid_bub &= np.linalg.norm(m_all, axis=1) > 1e-12
    valid_idx = np.flatnonzero(valid_bub)
    if valid_idx.size == 0:
        return _freeze_empty()

    w_all = np.array(list(product(range(n_w), repeat=dim)), dtype=np.int32)
    w_valid = w_all[valid_idx]
    m_valid = m_all[valid_idx]

    extra_deriv_pad = (
        3
        if pde_kind == "stresslet"
        else (2 if pde_kind in ("stokeslet", "elasticity", "brinkmanlet") else 0)
    )
    max_da_1d = max((max(a) for a in alphas_key), default=0) + extra_deriv_pad
    t = 2.0 * pts_unit
    t_pows = [np.vstack([t[ax] ** k for k in range(grid_sz)]) for ax in range(dim)]
    deriv_polys: list[np.ndarray] = []
    p_cur = bub_poly_mat.copy()
    for d_ord in range(max_da_1d + 1):
        deriv_polys.append((2.0**d_ord) * p_cur)
        p_next = np.zeros_like(p_cur)
        if grid_sz > 1:
            p_next[:-1, :] = (
                p_cur[1:, :] * np.arange(1, grid_sz, dtype=np.float64)[:, None]
            )
        p_cur = p_next
    bub_eval_1d: dict[tuple[int, int], np.ndarray] = {
        (ax, d_ord): deriv_polys[d_ord].T @ t_pows[ax]
        for ax in range(dim)
        for d_ord in range(max_da_1d + 1)
    }

    def _eval_bub_deriv_batch(alpha: tuple[int, ...]) -> np.ndarray:
        u_val = bub_eval_1d[(0, alpha[0])][w_valid[:, 0]].copy()
        for a in range(1, dim):
            u_val *= bub_eval_1d[(a, alpha[a])][w_valid[:, a]]
        return u_val

    def _eval_bub_lap_batch(alpha: tuple[int, ...]) -> np.ndarray:
        out_val = np.zeros((w_valid.shape[0], n_q), dtype=np.float64)
        for ax in range(dim):
            out_val += _eval_bub_deriv_batch(_add_deriv_axes(alpha, ax, ax))
        return out_val

    u_valid_by_alpha: dict[tuple[int, ...], np.ndarray] = {}
    for d_alpha in alphas_key:
        if not is_fourth_order or pde_kind == "biharmonic":
            u_val = _eval_bub_deriv_batch(d_alpha)
        elif pde_kind in ("stokeslet", "brinkmanlet"):
            assert mu is not None and len(tensor_comps) == 2
            ic, jc = tensor_comps
            u_val = -_eval_bub_deriv_batch(_add_deriv_axes(d_alpha, ic, jc))
            if ic == jc:
                u_val = u_val + _eval_bub_lap_batch(d_alpha)
            u_val = (1.0 / mu) * u_val
        elif pde_kind == "elasticity":
            assert mu is not None and nu is not None and len(tensor_comps) == 2
            ic, jc = tensor_comps
            u_val = (-1.0 / (2.0 * mu * (1.0 - nu))) * _eval_bub_deriv_batch(
                _add_deriv_axes(d_alpha, ic, jc)
            )
            if ic == jc:
                u_val = u_val + (1.0 / mu) * _eval_bub_lap_batch(d_alpha)
        elif pde_kind == "stresslet":
            assert len(tensor_comps) == 3
            ic, jc, kc = tensor_comps
            u_val = (-2.0) * _eval_bub_deriv_batch(
                _add_deriv_axes(d_alpha, ic, jc, kc)
            )
            for a_i, b_i, c_i in ((ic, jc, kc), (ic, kc, jc), (jc, kc, ic)):
                if a_i == b_i:
                    u_val = u_val + _eval_bub_lap_batch(
                        _add_deriv_axes(d_alpha, c_i)
                    )
        else:
            raise ValueError(f"unsupported pde_kind={pde_kind!r}")
        u_valid_by_alpha[d_alpha] = u_val.astype(work_dtype, copy=False)

    n_par = 1 << dim
    par_weights = np.array([1 << ax for ax in range(dim)], dtype=np.int32)
    w_par = ((w_valid & 1) @ par_weights).astype(np.int32)
    mode_par = ((modes_arr & 1) @ par_weights).astype(np.int32)
    piv_global: list[int] = []
    act_global: list[int] = []
    u_row_order: list[np.ndarray] = []
    # Invert each parity sector's pivot block independently (2^d^3 x fewer FLOPs!)
    sector_blocks: list[tuple[list[int], list[int], np.ndarray, np.ndarray]] = []
    resid = 0.0

    for p in range(n_par):
        p_idx = np.flatnonzero(mode_par == p).tolist()
        p_brows = np.flatnonzero(w_par == p)
        if p_brows.size == 0:
            act_global.extend(p_idx)
            continue
        m_sub = np.ascontiguousarray(m_valid[np.ix_(p_brows, p_idx)].T)
        k_p = m_sub.shape[1]
        sec_order = sorted(
            range(len(p_idx)),
            key=lambda r: (
                -sum(c * c for c in modes_key[p_idx[r]]),
                -sum(modes_key[p_idx[r]]),
                -max(modes_key[p_idx[r]]),
            ),
        )
        col_sc = np.maximum(np.linalg.norm(m_sub, axis=0), 1e-30)
        _basis_pkg = sys.modules.get("volumential.fmm.pde_conforming.basis")
        _pivots_fn = getattr(
            _basis_pkg, "_degree_priority_pivots", _degree_priority_pivots
        )
        piv_local = _pivots_fn(
            m_sub / col_sc[None, :],
            [r for r in sec_order if sum(modes_key[p_idx[r]]) >= min_deg],
            k_p,
        )
        if len(piv_local) != k_p:
            raise RuntimeError(
                f"Failed to locate {k_p} linearly independent muted-bubble pivots"
            )
        piv_set = set(piv_local)
        act_local = [r for r in range(len(p_idx)) if r not in piv_set]
        piv_g = [p_idx[r] for r in piv_local]
        act_g = [p_idx[r] for r in act_local]
        b_p = np.linalg.inv(m_sub[piv_local, :])
        m_act_b = m_sub[act_local, :] @ b_p
        r_piv = float(np.max(np.abs(m_sub[piv_local, :] @ b_p - np.eye(k_p))))
        resid = max(resid, r_piv)
        sector_blocks.append((piv_g, act_g, b_p, m_act_b))
        piv_global.extend(piv_g)
        act_global.extend(act_g)
        u_row_order.append(p_brows)

    if resid >= 1e-10:
        raise RuntimeError(
            "Oblique muted-bubble projector identity check failed "
            f"(residual {resid:.2e})"
        )

    act_global.sort()
    act_pos = {g: i for i, g in enumerate(act_global)}
    n_act, n_mut = len(act_global), len(piv_global)

    p_mut = np.zeros((n_mut, n_src), dtype=work_dtype)
    r_act = np.zeros((n_src, n_act), dtype=work_dtype)
    r_act[act_global, np.arange(n_act)] = 1.0
    p_act = np.zeros((n_act, n_src), dtype=work_dtype)
    p_act[np.arange(n_act), act_global] = 1.0

    mut_off = 0
    for piv_g, act_g, b_p, m_act_b in sector_blocks:
        k_p = len(piv_g)
        p_mut[mut_off : mut_off + k_p, piv_g] = b_p
        if act_g:
            a_rows = [act_pos[g] for g in act_g]
            p_act[np.ix_(a_rows, piv_g)] = -m_act_b
        mut_off += k_p

    p_act_norm = float(np.max(np.sum(np.abs(p_act), axis=1)))
    if p_act_norm > _MAX_P_ACT_NORM:
        raise RuntimeError(
            "Oblique muted-bubble projector is ill-conditioned "
            f"(||P_act||_inf = {p_act_norm:.2e} > {_MAX_P_ACT_NORM:g})"
        )

    p_act = np.ascontiguousarray(p_act)
    r_act = np.ascontiguousarray(r_act)
    p_mut = np.ascontiguousarray(p_mut)
    row_perm = np.concatenate(u_row_order)
    u_items: list[tuple[tuple[int, ...], np.ndarray]] = []
    for a in alphas_key:
        arr = np.ascontiguousarray(u_valid_by_alpha[a][row_perm].T, dtype=work_dtype)
        arr.setflags(write=False)
        u_items.append((a, arr))
    for arr in (p_act, r_act, p_mut):
        arr.setflags(write=False)
    return p_act, r_act, p_mut, tuple(u_items)


def _strip_muted_bubbles_basis(
    dim: int,
    modes_src: list[tuple[int, ...]],
    pts_unit: np.ndarray,
    *,
    sigma_hat: float | complex = 0.0,
    deriv_alphas: list[tuple[int, ...]] | None = None,
    pde_kind: str = "laplace",
    tensor_comps: tuple[int, ...] = (),
    mu: float | complex | None = None,
    nu: float | complex | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, dict[tuple[int, ...], np.ndarray]]:
    """Build exact parity-preserving oblique active/muted bubble decomposition."""
    unique_alphas = tuple(
        dict.fromkeys([(0,) * dim] if deriv_alphas is None else deriv_alphas)
    )
    p_act, r_act, p_mut, u_items = _strip_muted_bubbles_basis_cached(
        int(dim),
        tuple(modes_src),
        _pts_cache_key(pts_unit),
        sigma_hat,
        unique_alphas,
        str(pde_kind),
        tuple(tensor_comps),
        mu,
        nu,
    )
    return (
        p_act.copy(),
        r_act.copy(),
        p_mut.copy(),
        {a: arr.copy() for a, arr in u_items},
    )


def _whole_density_particular_operator(
    s_up: np.ndarray,
    r_act: np.ndarray,
    p_act: np.ndarray,
    u_mut: np.ndarray,
    p_mut: np.ndarray,
    q_h: np.ndarray,
    p_h: np.ndarray,
) -> np.ndarray:
    """Return the own-box operator that takes ``u_p`` of the whole density.

    The own box returns ``S c + Q_H P_H (T V - S) c`` for source modes ``c``,
    with ``S`` = *s_up* the polynomial particular solution, ``T V`` the exact
    self table on modes, and ``Q_H P_H`` = *q_h* ``@`` *p_h* the projection
    onto the homogeneous target space. *q_h* must be orthonormal in the
    quadrature weights, with *p_h* its adjoint, as
    :func:`build_bd_equivariant_target_basis` returns them: a basis with
    near-null directions on the grid amplifies rounding by the inverse of its
    smallest singular value. The stored self core only holds
    ``P_H (T V - S) R_act``, acting on ``P_act c``. On the muted modes the
    exact self potential is ``T V M_mut = U_mut``, so their share of the
    projection is known in closed form and is folded into the operator
    returned here:

    ``S - Q_H P_H (S - S R_act P_act - U_mut P_mut)``.

    Without that share, ``u_p`` would be ``S R_act P_act + U_mut P_mut``, the
    particular solution of the active part alone. The active part has
    high-degree content even when the density has none. The two forms differ by
    a homogeneous solution (degree up to ``3*q - 3`` for 3D Laplace), which a
    target space of lower degree cannot represent.

    The price is that a density made only of muted bubbles is no longer exact:
    its self potential now carries the projection error of ``S`` on it, as
    every other density's does. A smooth density has little of that error,
    because its high-degree modes are small.
    """
    if p_mut.shape[0] == 0:
        return np.ascontiguousarray(s_up)
    gap = s_up - (s_up @ r_act) @ p_act - u_mut @ p_mut
    return np.ascontiguousarray(s_up - q_h @ (p_h @ gap))
