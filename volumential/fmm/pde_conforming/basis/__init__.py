# SPDX-License-Identifier: MIT
"""Modal bases, particular-solution operators, muted bubbles, and octant folding."""

from __future__ import annotations

import math
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from functools import lru_cache, reduce
from itertools import permutations, product
from typing import TYPE_CHECKING, Any

import numpy as np
from numpy.polynomial.chebyshev import chebder, chebvander
from numpy.polynomial.legendre import leggauss
from numpy.polynomial.polynomial import polyder


if TYPE_CHECKING:
    import pyopencl as cl
    import pyopencl.array

_Arr = np.ndarray
_MI = tuple[int, ...]
_PtsKey = tuple[_MI, str, bytes]
_C = np.ascontiguousarray

_MAX_3D_SECOND_ORDER_HARM_DEG = 28
_MAX_3D_RECURRENCE_HARM_DEG = 48
_RECURRENCE_3D_PDE_KINDS = frozenset({"laplace", "yukawa", "helmholtz"})
_FOURTH_ORDER_PDES = frozenset(
    {"biharmonic", "stokeslet", "elasticity", "stresslet", "brinkmanlet"}
)
_PROJECTOR_RANK_RTOL = 1e-12
_MAX_P_ACT_NORM = 1e3

#: Lexicographically ordered axis permutations :math:`S_d` for ``dim in (2, 3)``.
_BD_PERMS: dict[int, tuple[_MI, ...]] = {
    2: tuple(permutations(range(2))),
    3: tuple(permutations(range(3))),
}
_BD_PERM_TO_IDX: dict[_MI, int] = {
    p: idx for perms in _BD_PERMS.values() for idx, p in enumerate(perms)
}


def _freeze(*arrs: _Arr) -> None:
    """Mark all arrays in *arrs* read-only."""
    for arr in arrs:
        arr.setflags(write=False)


def _array_parities(arr: _Arr, dim: int) -> _Arr:
    """Compute axis-parity bitmasks for integer multi-index rows *arr*."""
    w = np.array([1 << a for a in range(dim)], np.int32)
    return ((arr & 1) @ w).astype(np.int32)


def _axis_powers(pts: _Arr, max_deg: int) -> list[_Arr]:
    """Return per-axis Vandermonde power tables ``pts[ax] ** k`` up to *max_deg*."""
    return [
        np.vstack([pts[a] ** k for k in range(max_deg + 1)])
        for a in range(pts.shape[0])
    ]


def _eval_tensor_prod(tables: Sequence[_Arr], exps: _Arr) -> _Arr:
    """Evaluate product ``prod_a tables[a][exps[:, a]]`` across all axes."""
    out = tables[0][exps[:, 0]]
    for ax in range(1, len(tables)):
        out = out * tables[ax][exps[:, ax]]
    return out


def _prep_pts_alphas(
    dim: int, pts_unit: _Arr, deriv_alphas: list[_MI] | None
) -> tuple[_PtsKey, tuple[_MI, ...]]:
    """Build hashable ``(pts_key, unique_alphas)`` for cached basis builders."""
    arr = _C(pts_unit, dtype=np.float64)
    alphas = tuple(
        dict.fromkeys([(0,) * dim] if deriv_alphas is None else deriv_alphas)
    )
    return (arr.shape, arr.dtype.str, arr.tobytes()), alphas


def select_chebyshev_mode_indices(
    dim: int, q_order: int, truncation: str = "max"
) -> list[_MI]:
    """Return sorted 2D/3D Chebyshev multi-indices for *truncation*."""
    if dim not in (2, 3):
        raise NotImplementedError(f"dim={dim} not supported")
    if truncation not in ("max", "euclidean", "total"):
        raise ValueError(f"unknown truncation={truncation!r}")
    r, all_mi = q_order - 1, product(range(q_order), repeat=dim)
    if truncation == "max":
        return list(all_mi)
    if truncation == "euclidean":
        return [mi for mi in all_mi if sum(c * c for c in mi) <= r * r]
    return [mi for mi in all_mi if sum(mi) <= r]


def _mode_parity(mi: _MI) -> int:
    """Return the axis-parity bitmask of multi-index *mi*."""
    return sum((1 << ax) for ax, v in enumerate(mi) if int(v) & 1)


@lru_cache(maxsize=64)
def _cheb_to_monomial_1d(max_deg: int) -> _Arr:
    """Return ``(max_deg+1, max_deg+1)`` Chebyshev-to-monomial matrix."""
    mat = np.zeros((max_deg + 1, max_deg + 1), dtype=np.float64)
    mat[0, 0] = 1.0
    if max_deg >= 1:
        mat[1, 1] = 1.0
    for k in range(2, max_deg + 1):
        mat[1 : k + 1, k] = 2.0 * mat[:k, k - 1]
        mat[: k - 1, k] -= mat[: k - 1, k - 2]
    _freeze(mat)
    return mat


@lru_cache(maxsize=64)
def _build_1d_gl_to_cheb_cached(q: int) -> tuple[_Arr, _Arr, _Arr, _Arr]:
    """Cached 1D Gauss--Legendre-to-Chebyshev matrices on ``[-1/2, 1/2]``."""
    t_gl, w_std = leggauss(q)
    v_cheb = _C(chebvander(t_gl, q - 1))
    res = (_C(0.5 * t_gl), _C(0.5 * w_std), v_cheb, _C(np.linalg.inv(v_cheb)))
    _freeze(*res)
    return res


def _build_1d_gl_to_cheb(q: int) -> tuple[_Arr, _Arr, _Arr, _Arr]:
    """Return ``(xi, w_1d, V_cheb, C_gl_to_cheb)`` on ``[-1/2, 1/2]``."""
    a, b, c, d = _build_1d_gl_to_cheb_cached(int(q))
    return a.copy(), b.copy(), c.copy(), d.copy()


@lru_cache(maxsize=256)
def _homogeneous_monomial_layer_data(
    dim: int, deg: int
) -> tuple[_Arr, tuple[_Arr, ...]]:
    """Cached ``(exps, idx_by_parity)`` for total-degree-*deg* monomials."""
    lay = (
        [(a, deg - a) for a in range(deg + 1)] if dim == 2
        else [
            (a, b, deg - a - b)
            for a in range(deg + 1) for b in range(deg - a + 1)
        ]
    )
    exps = np.asarray(lay, dtype=np.int32)
    par = _array_parities(exps, dim)
    by_par = tuple(np.flatnonzero(par == p) for p in range(1 << dim))
    _freeze(exps, *by_par)
    return exps, by_par


@lru_cache(maxsize=256)
def _laplacian_parity_blocks(
    dim: int, deg: int
) -> dict[int, tuple[_Arr, _Arr, _Arr]]:
    """Cached parity-block minimum-norm right-inverses of ``-Delta``."""
    exps_f, f_by_par = _homogeneous_monomial_layer_data(dim, deg)
    exps_u, u_by_par = _homogeneous_monomial_layer_data(dim, deg + 2)
    n_f, sectors = int(exps_f.shape[0]), {}
    for p in range(1 << dim):
        r_idx, c_idx = f_by_par[p], u_by_par[p]
        if not r_idx.size:
            continue
        inv_r = np.empty(n_f, dtype=np.int32)
        inv_r[r_idx] = np.arange(r_idx.size, dtype=np.int32)
        e_u = exps_u[c_idx]
        lap_p = np.zeros((r_idx.size, c_idx.size), dtype=np.float64)
        for ax in range(dim):
            a_ax = e_u[:, ax]
            if not np.any(mask := a_ax >= 2):
                continue
            be = e_u[mask].copy()
            be[:, ax] -= 2
            ba = be[:, 0]
            fg = ba if dim == 2 else ba * (deg + 1) - (ba * (ba - 1)) // 2 + be[:, 1]
            af = a_ax[mask].astype(np.float64)
            lap_p[inv_r[fg], np.flatnonzero(mask)] += -4.0 * af * (af - 1.0)
        try:
            if deg <= 40:
                s_p = np.linalg.solve(lap_p @ lap_p.T, lap_p).T
            else:
                q_m, r_m = np.linalg.qr(lap_p.T, mode="reduced")
                s_p = np.linalg.solve(r_m, q_m.T).T
        except np.linalg.LinAlgError:
            s_p = np.linalg.pinv(lap_p, rcond=1e-14)
        s_p = _C(s_p)
        _freeze(s_p)
        sectors[p] = (r_idx, c_idx, s_p)
    return sectors


def _add_deriv_axes(alpha: _MI, *axes: int) -> _MI:
    """Return *alpha* incremented by one along each axis in *axes*."""
    out = list(alpha)
    for ax in axes:
        out[ax] += 1
    return tuple(out)


@lru_cache(maxsize=64)
def _octant_host_tables(dim: int, q: int) -> tuple[_Arr, _Arr, _Arr]:
    """Cached host ``(oct_flat, node_oct, par_signs)`` for a ``q^d`` grid."""
    q_h = (q + 1) // 2
    off, n_par, n_q = q - q_h, 1 << dim, q**dim
    og = np.meshgrid(*([np.arange(off, q, dtype=np.int64)] * dim), indexing="ij")
    oct_flat = _C(
        sum(og[a].ravel() * (q ** (dim - 1 - a)) for a in range(dim)), np.int64
    )
    fg = np.meshgrid(*([np.arange(q, dtype=np.int64)] * dim), indexing="ij")
    node_oct = np.zeros(n_q, dtype=np.int32)
    smask = np.zeros(n_q, dtype=np.int32)
    for a in range(dim):
        ia = fg[a].ravel()
        mir = np.maximum(ia, q - 1 - ia) - off
        node_oct += (mir * (q_h ** (dim - 1 - a))).astype(np.int32)
        smask |= np.where(ia < off, 1 << a, 0).astype(np.int32)
    bits = smask[:, None] & np.arange(n_par, dtype=np.int32)[None, :]
    pop = (bits & 1) + ((bits >> 1) & 1) + ((bits >> 2) & 1)
    par_signs = _C(np.where((pop & 1) == 0, 1.0, -1.0))
    _freeze(oct_flat, node_oct, par_signs)
    return oct_flat, node_oct, par_signs


def _fmmlib_expansion_degrees(dim: int, eqn_letter: str, nterms: int) -> _Arr:
    """Return per-flattened-coefficient harmonic degree array for Laplace FMMLib."""
    if eqn_letter == "l" and dim in (2, 3):
        deg = np.arange(nterms + 1, dtype=np.int32)
        if dim == 2:
            return deg
        return np.broadcast_to(deg[None, :], (2 * nterms + 1, nterms + 1)).ravel()
    raise ValueError(
        f"Degree scaling only defined for Laplace, got ({dim}, {eqn_letter!r})"
    )


@dataclass(frozen=True)
class _OctantButterflyMeta:
    """Lookup tables mapping positive-octant parity values to ``q^d`` nodes."""

    n_par: int
    n_oct: int
    n_q: int
    oct_flat_idx: _Arr
    node_oct_idx_host: _Arr
    node_par_signs_host: _Arr
    node_oct_idx_dev: pyopencl.array.Array
    node_par_signs_dev: pyopencl.array.Array


def _build_octant_butterfly_meta(
    queue: cl.CommandQueue, dim: int, q: int, dtype: np.dtype
) -> _OctantButterflyMeta:
    """Build exact even/odd octant folding metadata for both even and odd *q*."""
    import pyopencl.array as cla

    oct_f, node_oct, par_s = _octant_host_tables(int(dim), int(q))
    return _OctantButterflyMeta(
        1 << dim, int(oct_f.size), int(node_oct.size),
        oct_f.copy(), node_oct.copy(), par_s.copy(),
        cla.to_device(queue, _C(node_oct)),
        cla.to_device(queue, _C(par_s, dtype=dtype)),
    )


def _fold_octant_core(
    mat_full: _Arr, oct_meta: _OctantButterflyMeta,
    col_parities: list[int] | None, verify_tol: float, label: str,
) -> _Arr:
    """Fold ``(n_q, n_in)`` matrix into ``(n_par * n_oct, n_in)`` parity sectors."""
    n_q, n_in = mat_full.shape
    n_par, n_oct = oct_meta.n_par, oct_meta.n_oct
    if n_q != oct_meta.n_q or (
        col_parities is not None and len(col_parities) != n_in
    ):
        raise ValueError("Matrix shape does not match octant metadata or parities")
    dt = np.complex128 if np.iscomplexobj(mat_full) else np.float64
    m_oct = np.zeros((n_par * n_oct, n_in), dtype=dt)
    node_oct, par_s = oct_meta.node_oct_idx_host, oct_meta.node_par_signs_host
    dim = round(math.log2(n_par))
    cols_by_p = None if col_parities is None else [
        np.flatnonzero(np.asarray(col_parities, np.int32) == p) for p in range(n_par)
    ]
    for oi in range(n_oct):
        if not (orb := np.flatnonzero(node_oct == oi)).size:
            continue
        inv_sz = 1.0 / float(orb.size)
        if cols_by_p is not None:
            for p, cp in enumerate(cols_by_p):
                if cp.size:
                    m_oct[p * n_oct + oi, cp] = inv_sz * (
                        par_s[orb, p] @ mat_full[orb][:, cp]
                    )
        else:
            amask = sum(
                (1 << a) for a in range(dim) if np.any(par_s[orb, 1 << a] < 0)
            )
            for p in range(n_par):
                if (p & ~amask) == 0:
                    m_oct[p * n_oct + oi] = inv_sz * (par_s[orb, p] @ mat_full[orb])
    if mat_full.size:
        recon = sum(
            par_s[:, p : p + 1] * m_oct[p * n_oct + node_oct] for p in range(n_par)
        )
        err = float(np.max(np.abs(recon - mat_full))) / max(
            float(np.max(np.abs(mat_full))), 1.0
        )
        if err > verify_tol:
            raise RuntimeError(f"{label} (rel err={err:.2e} > {verify_tol:.2e})")
    return m_oct


def _fold_modal_to_octant_matrix(
    mat_full: _Arr, col_parities: list[int], oct_meta: _OctantButterflyMeta, *,
    verify_tol: float = 1e-11,
) -> _Arr:
    """Pack modal-to-nodal ``(n_q, n_in)`` into ``(n_par * n_oct, n_in)``."""
    return _fold_octant_core(
        mat_full, oct_meta, col_parities, verify_tol,
        "Modal-to-nodal matrix violated expected 2^d parity symmetry",
    )


def _fold_general_to_octant_matrix(
    mat_full: _Arr, oct_meta: _OctantButterflyMeta, *, verify_tol: float = 1e-11,
) -> _Arr:
    """Fold an arbitrary ``(n_q, n_in)`` matrix into positive-octant sectors."""
    return _fold_octant_core(
        mat_full, oct_meta, None, verify_tol,
        "General octant parity decomposition failed verification",
    )


def _residual_fold_tol(
    residual: _Arr, minuend: _Arr, a: _Arr, b: _Arr, *, base_tol: float = 1e-11,
) -> float:
    """Return parity tolerance of ``minuend - a @ b`` relative to residual."""
    if not (residual.size and a.size and b.size):
        return base_tol
    m = a.shape[-1] + 2
    u = float(np.finfo(np.result_type(a.dtype, b.dtype)).eps) / 2
    allow = base_tol * max(float(np.max(np.abs(minuend))), 1.0)
    allow += 2.0 * (m * u / (1.0 - m * u)) * float(np.max(np.abs(a) @ np.abs(b)))
    return max(base_tol, allow / max(float(np.max(np.abs(residual))), 1.0))


@dataclass(frozen=True)
class _ParitySparseMatrixDev:
    """Compact CSR representation of a structurally sparse parity-blocked matrix."""

    n_out: int
    n_in: int
    n_nnz: int
    mat_vals_dev: pyopencl.array.Array
    row_starts_dev: pyopencl.array.Array
    col_idx_dev: pyopencl.array.Array
    n_par_blocks: int = 0
    n_block_rows: int = 0
    block_mat_t_dev: pyopencl.array.Array | None = None
    block_col_idx_dev: pyopencl.array.Array | None = None


def _sparsify_projected_matrix(
    d_mat: _Arr, v_basis: _Arr, w_quad: _Arr, *, tol: float = 1e-15,
) -> _Arr:
    """Zero entries of *d_mat* with equilibrated nodal contribution < *tol*."""
    if d_mat.size == 0 or tol <= 0.0:
        return _C(d_mat)
    sw = np.sqrt(w_quad)[:, None]
    d_eq = np.linalg.norm(v_basis * sw, axis=0)[:, None] * np.abs(d_mat)
    col_lim = tol * np.minimum(
        np.max(d_eq, axis=0, keepdims=True),
        np.linalg.norm((v_basis @ d_mat) * sw, axis=0, keepdims=True),
    )
    return _C(np.where(d_eq > col_lim, d_mat, 0))


def _pack_parity_matrix(
    queue: cl.CommandQueue, mat: _Arr, *, tol: float = 1e-14,
    n_par_blocks: int | None = None,
) -> _ParitySparseMatrixDev:
    """Pack parity-blocked matrix into device CSR and optional dense blocks."""
    import pyopencl.array as cla

    n_out, n_in = mat.shape
    if not mat.size:
        nz = np.zeros((n_out, n_in), dtype=bool)
    elif tol <= 0.0:
        nz = mat != 0
    else:
        am = np.abs(mat)
        lim = tol * np.minimum(am.max(1, keepdims=True), am.max(0, keepdims=True))
        nz = am > lim
    nz_r, nz_c = np.nonzero(nz)
    starts = np.zeros(n_out + 1, dtype=np.int32)
    np.cumsum(np.sum(nz, axis=1, dtype=np.int32), out=starts[1:])
    vals, cols = _C(mat[nz_r, nz_c], mat.dtype), _C(nz_c, np.int32)

    b_par = b_rows = 0
    b_mat = b_col = None
    if (
        n_par_blocks and n_out > 0 and n_in > 0
        and n_out % n_par_blocks == 0 and (rp := n_out // n_par_blocks) >= 4
    ):
        scols = [
            np.flatnonzero(np.any(nz[s * rp : (s + 1) * rp], 0)).astype(np.int32)
            for s in range(n_par_blocks)
        ]
        if (k_max := max((int(c.size) for c in scols), default=0)) > 0:
            mt = np.zeros((n_par_blocks, k_max, rp), dtype=mat.dtype)
            ci = np.zeros((n_par_blocks, k_max), dtype=np.int32)
            for s, cs in enumerate(scols):
                if cs.size:
                    ci[s, : cs.size] = cs
                    sl = slice(s * rp, (s + 1) * rp)
                    mt[s, : cs.size] = np.where(nz[sl, cs], mat[sl, cs], 0).T
            b_par, b_rows = int(n_par_blocks), int(rp)
            b_mat, b_col = cla.to_device(queue, _C(mt)), cla.to_device(queue, _C(ci))
    return _ParitySparseMatrixDev(
        n_out, n_in, int(vals.size), cla.to_device(queue, vals),
        cla.to_device(queue, starts), cla.to_device(queue, cols),
        b_par, b_rows, b_mat, b_col,
    )


def _combine_pde_derivs(
    pde_kind: str, d_alpha: _MI, eval_u1: Callable[[_MI], _Arr],
    eval_u2: Callable[[_MI], _Arr], tensor_comps: _MI,
    mu: float | complex | None, nu: float | complex | None,
) -> _Arr:
    """Combine scalar/biharmonic derivative evaluations for any supported PDE."""
    if pde_kind in ("laplace", "helmholtz", "yukawa"):
        return eval_u1(d_alpha)
    if pde_kind == "biharmonic":
        return eval_u2(d_alpha)
    if pde_kind in ("stokeslet", "brinkmanlet", "elasticity"):
        assert mu is not None and len(tensor_comps) == 2
        ic, jc = tensor_comps
        c2 = (
            -1.0 / (2.0 * mu * (1.0 - nu))
            if pde_kind == "elasticity" and nu is not None else -1.0 / mu
        )
        mat = c2 * eval_u2(_add_deriv_axes(d_alpha, ic, jc))
        return mat + ((-1.0 / mu) * eval_u1(d_alpha)) if ic == jc else mat
    if pde_kind == "stresslet":
        assert len(tensor_comps) == 3
        ic, jc, kc = tensor_comps
        mat = (-2.0) * eval_u2(_add_deriv_axes(d_alpha, ic, jc, kc))
        for a_i, b_i, c_i in ((ic, jc, kc), (ic, kc, jc), (jc, kc, ic)):
            if a_i == b_i:
                mat = mat - eval_u1(_add_deriv_axes(d_alpha, c_i))
        return mat
    raise ValueError(f"unsupported pde_kind={pde_kind!r}")


@lru_cache(maxsize=64)
def _build_particular_solver_derivatives_cached(
    dim: int, modes_key: tuple[_MI, ...], pts_key: _PtsKey,
    sigma_hat: float | complex, alphas_key: tuple[_MI, ...],
    max_neumann_terms: int, pde_kind: str, tensor_comps: _MI,
    mu: float | complex | None, nu: float | complex | None,
) -> tuple[tuple[_MI, _Arr], ...]:
    """Cached parity-blocked core of :func:`_build_particular_solver_derivatives`."""
    pts_unit = np.frombuffer(pts_key[2], np.dtype(pts_key[1])).reshape(pts_key[0])
    n_src, n_q, n_par = len(modes_key), pts_unit.shape[1], 1 << dim
    is_c = any(isinstance(v, complex) and v.imag != 0.0 for v in (sigma_hat, mu, nu))
    w_dt = np.complex128 if is_c else np.float64
    m_arr = np.asarray(modes_key, dtype=np.int32)
    max_1d, max_src = int(m_arr.max()), int(m_arr.sum(axis=1).max())
    c2m, m_par = _cheb_to_monomial_1d(max_1d), _array_parities(m_arr, dim)
    cols_by_p = [np.flatnonzero(m_par == p) for p in range(n_par)]

    f_by_p: list[dict[int, _Arr]] = [{} for _ in range(n_par)]
    for p, cp in enumerate(cols_by_p):
        if not cp.size:
            continue
        p_axes = [c2m[:, m_arr[cp, ax]] for ax in range(dim)]
        for d in range(max_src + 1):
            exps_d, by_par = _homogeneous_monomial_layer_data(dim, d)
            if not (r_idx := by_par[p]).size:
                continue
            in_b = np.all(exps_d[r_idx] <= max_1d, axis=1)
            if np.any(in_b) and np.any(
                vals := _eval_tensor_prod(p_axes, exps_d[r_idx][in_b])
            ):
                blk = np.zeros((r_idx.size, cp.size), dtype=w_dt)
                blk[in_b] = vals
                f_by_p[p][d] = blk

    use_neu = sigma_hat != 0.0 and pde_kind in (
        "laplace", "helmholtz", "yukawa", "brinkmanlet"
    )
    u1_by_p: list[dict[int, _Arr]] = [{} for _ in range(n_par)]
    for p, f_p in enumerate(f_by_p):
        if not f_p:
            continue
        cur, u1_p, last_max = f_p, u1_by_p[p], 0.0
        for j in range(max_neumann_terms if use_neu else 1):
            nxt: dict[int, _Arr] = {}
            max_nrm = 0.0
            for d, c_p in cur.items():
                u_p = _laplacian_parity_blocks(dim, d)[p][2] @ c_p
                if j > 0:
                    u_p = (-sigma_hat) * u_p
                if u_p.size:
                    max_nrm = max(max_nrm, float(np.max(np.abs(u_p))))
                du = d + 2
                nxt[du] = u_p if du not in nxt else (nxt[du] + u_p)
                u1_p[du] = u_p.copy() if du not in u1_p else (u1_p[du] + u_p)
            cur, last_max = nxt, max_nrm
            if use_neu and max_nrm < 1e-16:
                break
        if use_neu and last_max > 1e-10:
            raise RuntimeError(
                f"Neumann solver failed for sigma_hat={sigma_hat!r} ({last_max:.2e})"
            )

    u2_by_p: list[dict[int, _Arr]] = [{} for _ in range(n_par)]
    if pde_kind in _FOURTH_ORDER_PDES:
        for p in range(n_par):
            for d, c_p in u1_by_p[p].items():
                u2 = _laplacian_parity_blocks(dim, d)[p][2] @ c_p
                d2 = d + 2
                u2_by_p[p][d2] = u2 if d2 not in u2_by_p[p] else u2_by_p[p][d2] + u2

    max_u = max((max(dm, default=0) for dm in (*u1_by_p, *u2_by_p)), default=0)
    q_est = round(n_q ** (1.0 / dim))
    node_oct, par_signs, t_eval = None, None, 2.0 * pts_unit
    if q_est >= 2 and q_est**dim == n_q:
        oct_f, n_oct, p_sgn = _octant_host_tables(dim, q_est)
        pts_o = pts_unit[:, oct_f]
        if all(
            np.allclose(
                pts_unit[a], p_sgn[:, 1 << a] * pts_o[a, n_oct], atol=1e-14, rtol=0
            )
            for a in range(dim)
        ):
            node_oct, par_signs, t_eval = n_oct, p_sgn, 2.0 * pts_o
    pows = _axis_powers(t_eval, max_u)

    def _eval_mon(u_by_p: list[dict[int, _Arr]], d_a: _MI) -> _Arr:
        """Evaluate monomial derivative *d_a* across all parity sectors."""
        d_ord, a_arr, a_par = sum(d_a), np.asarray(d_a, np.int32), _mode_parity(d_a)
        mat = np.zeros((n_q, n_src), dtype=w_dt)
        for p, cp in enumerate(cols_by_p):
            if not cp.size or not u_by_p[p]:
                continue
            vbs, cbs = [], []
            for d, c_p in u_by_p[p].items():
                if d < d_ord:
                    continue
                exps_d, by_par = _homogeneous_monomial_layer_data(dim, d)
                e_p = exps_d[by_par[p]]
                if not np.any(mask := np.all(e_p >= a_arr[None, :], axis=1)):
                    continue
                ek = e_p[mask]
                fac = np.full(ek.shape[0], 2.0**d_ord, dtype=np.float64)
                for ax in range(dim):
                    for m_i in range(d_a[ax]):
                        fac *= ek[:, ax].astype(np.float64) - m_i
                vbs.append(_eval_tensor_prod(pows, ek - a_arr[None, :]))
                cbs.append(fac[:, None] * c_p[mask])
            if not vbs:
                continue
            sub = np.vstack(vbs).T @ np.vstack(cbs)
            if node_oct is not None and par_signs is not None:
                po = p ^ a_par
                mat[:, cp] = par_signs[:, po : po + 1] * sub[node_oct]
            else:
                mat[:, cp] = sub
        return mat

    out = []
    for d_a in alphas_key:
        arr = _C(
            _combine_pde_derivs(
                pde_kind, d_a, lambda a: _eval_mon(u1_by_p, a),
                lambda a: _eval_mon(u2_by_p, a), tensor_comps, mu, nu,
            )
        )
        _freeze(arr)
        out.append((d_a, arr))
    return tuple(out)


def _build_particular_solver_derivatives(
    dim: int, modes_src: list[_MI], pts_unit: _Arr, *,
    sigma_hat: float | complex = 0.0, deriv_alphas: list[_MI] | None = None,
    max_neumann_terms: int = 24, pde_kind: str = "laplace",
    tensor_comps: _MI = (), mu: float | complex | None = None,
    nu: float | complex | None = None,
) -> dict[_MI, _Arr]:
    """Build exact :math:`O_h`-symmetric particular matrices ``S_up[alpha]``."""
    pk, alphas = _prep_pts_alphas(dim, pts_unit, deriv_alphas)
    cached = _build_particular_solver_derivatives_cached(
        int(dim), tuple(modes_src), pk, sigma_hat, alphas,
        int(max_neumann_terms), str(pde_kind), tuple(tensor_comps), mu, nu,
    )
    return {a: v.copy() for a, v in cached}


def _build_exact_oh_symmetric_particular_solver_cheb(
    dim: int, modes_src: list[_MI], pts_unit: _Arr,
) -> _Arr:
    """Laplace wrapper returning ``S_up (n_q, n_src)`` for ``-Delta u_p = f_m``."""
    return _build_particular_solver_derivatives(
        dim, modes_src, pts_unit, sigma_hat=0.0, deriv_alphas=[(0,) * dim]
    )[(0,) * dim]


def _degree_priority_pivots(
    M_norm: _Arr, order: list[int], k: int, tau: float = 0.5,  # noqa: N803
) -> list[int]:
    """Choose *k* pivot rows of *M_norm* by degree-prioritized Gram--Schmidt."""
    if not order:
        return []
    cand = np.asarray(order, dtype=np.int64)
    r_mat = np.array(M_norm[cand], dtype=np.result_type(M_norm.dtype, np.float64))
    taken, piv = np.zeros(len(cand), dtype=bool), []
    for _ in range(k):
        nr = np.linalg.norm(r_mat, axis=1)
        nr[taken] = -1.0
        if (mx := float(nr.max())) <= 1e-10:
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
    dim: int, modes_key: tuple[_MI, ...], pts_key: _PtsKey,
    sigma_hat: float | complex, alphas_key: tuple[_MI, ...], pde_kind: str,
    tensor_comps: _MI, mu: float | complex | None, nu: float | complex | None,
) -> tuple[_Arr, _Arr, _Arr, tuple[tuple[_MI, _Arr], ...]]:
    """Cached core implementation of :func:`_strip_muted_bubbles_basis`."""
    pts_unit = np.frombuffer(pts_key[2], np.dtype(pts_key[1])).reshape(pts_key[0])
    n_src, n_q = len(modes_key), pts_unit.shape[1]
    is_c = any(isinstance(v, complex) and v.imag != 0.0 for v in (sigma_hat, mu, nu))
    w_dt = np.complex128 if is_c else np.float64
    is_4th = pde_kind in _FOURTH_ORDER_PDES
    min_deg, max_d = (8 if is_4th else 4), max(max(m) for m in modes_key)

    def _empty() -> tuple[Any, ...]:
        """Return identity active split when no muted bubbles exist."""
        eye = np.eye(n_src, dtype=w_dt)
        pm, ue = np.zeros((0, n_src), w_dt), np.zeros((n_q, 0), w_dt)
        _freeze(eye, pm, ue)
        return eye, eye, pm, tuple((a, ue) for a in alphas_key)

    if max_d < min_deg:
        return _empty()
    gs = max_d + 1
    m_arr = np.asarray(modes_key, dtype=np.int64)
    m_flat = (m_arr @ np.array([gs ** (dim - 1 - a) for a in range(dim)])).astype(
        np.int64
    )
    vgrid = np.zeros(gs**dim, dtype=bool)
    vgrid[m_flat] = True
    inv_flat = np.flatnonzero(~vgrid)

    d2 = np.zeros((gs, gs), dtype=np.float64)
    if gs > 2:
        d2[:-2] = chebder(np.eye(gs), m=2, scl=2.0)
    phi = np.array(
        [1, 0, -4, 0, 6, 0, -4, 0, 1] if is_4th else [1, 0, -2, 0, 1], np.float64
    )
    c2m, n_w = _cheb_to_monomial_1d(max_d), max_d - min_deg + 1
    bub_poly = np.zeros((gs, n_w), dtype=np.float64)
    for k_w in range(n_w):
        pb = np.convolve(c2m[: k_w + 1, k_w], phi)
        bub_poly[: len(pb), k_w] = pb
    b_ch = _C((np.linalg.inv(c2m) @ bub_poly).T)
    d2b, d4b = _C(b_ch @ d2.T), (_C(b_ch @ (d2 @ d2).T) if is_4th else None)

    def _op_row(op: _Arr, axes: tuple[int, ...]) -> list[_Arr]:
        """Build 1D factor list placing *op* on *axes* and *b_ch* elsewhere."""
        return [op if a in axes else b_ch for a in range(dim)]

    terms: list[tuple[list[_Arr], Any]]
    if not is_4th:
        terms = [(_op_row(d2b, (ax,)), -1.0) for ax in range(dim)]
        if sigma_hat != 0.0:
            terms.append(([b_ch] * dim, sigma_hat))
    else:
        assert d4b is not None
        terms = [(_op_row(d4b, (ax,)), 1.0) for ax in range(dim)] + [
            (_op_row(d2b, (a1, a2)), 2.0)
            for a1 in range(dim) for a2 in range(a1 + 1, dim)
        ]
        if sigma_hat != 0.0:
            terms += [(_op_row(d2b, (ax,)), -sigma_hat) for ax in range(dim)]

    m_all = np.zeros((n_w**dim, n_src), dtype=w_dt)
    vbub = np.ones(n_w**dim, dtype=bool)
    for mats, sc in terms:
        tv = reduce(np.kron, (np.where(np.abs(m) > 1e-14, m, 0.0) for m in mats))
        if inv_flat.size:
            vbub &= ~np.any(tv[:, inv_flat] != 0.0, axis=1)
        m_all += sc * tv[:, m_flat]

    vidx = np.flatnonzero(vbub & (np.linalg.norm(m_all, axis=1) > 1e-12))
    if not vidx.size:
        return _empty()
    w_val = np.array(list(product(range(n_w), repeat=dim)), np.int32)[vidx]
    m_val = m_all[vidx]

    pad = (
        3 if pde_kind == "stresslet"
        else (2 if pde_kind in ("stokeslet", "elasticity", "brinkmanlet") else 0)
    )
    max_da = max((max(a) for a in alphas_key), default=0) + pad
    t_pows = _axis_powers(2.0 * pts_unit, gs - 1)
    d_polys = [
        polyder(bub_poly, m=d_o, scl=2.0, axis=0) if d_o else bub_poly
        for d_o in range(max_da + 1)
    ]
    b1d = {
        (ax, d_o): d_polys[d_o].T @ t_pows[ax][: d_polys[d_o].shape[0]]
        for ax in range(dim) for d_o in range(max_da + 1)
    }

    def _ev_b(a: _MI) -> _Arr:
        """Evaluate tensor-product bubble derivative *a* at nodes."""
        return _eval_tensor_prod([b1d[(ax, a[ax])] for ax in range(dim)], w_val)

    def _ev_nl(a: _MI) -> _Arr:
        """Evaluate negative Laplacian of bubble derivative *a*."""
        return -reduce(
            np.add, (_ev_b(_add_deriv_axes(a, ax, ax)) for ax in range(dim))
        )

    u_val = {
        da: (
            _ev_b(da) if not is_4th
            else _combine_pde_derivs(
                pde_kind, da, _ev_nl, _ev_b, tensor_comps, mu, nu
            )
        ).astype(w_dt, copy=False)
        for da in alphas_key
    }

    w_par, m_par = _array_parities(w_val, dim), _array_parities(m_arr, dim)
    piv_g_all, act_g_all, u_rows, sec_blks, resid = [], [], [], [], 0.0
    for p in range(1 << dim):
        p_idx = np.flatnonzero(m_par == p).tolist()
        p_br = np.flatnonzero(w_par == p)
        if not p_br.size:
            act_g_all.extend(p_idx)
            continue
        m_sub = _C(m_val[np.ix_(p_br, np.asarray(p_idx, np.intp))].T)
        k_p = m_sub.shape[1]
        s_ord = sorted(
            range(len(p_idx)),
            key=lambda r: (
                -sum(c * c for c in modes_key[p_idx[r]]),
                -sum(modes_key[p_idx[r]]), -max(modes_key[p_idx[r]]),
            ),
        )
        csc = np.maximum(np.linalg.norm(m_sub, axis=0), 1e-30)
        piv_l = _degree_priority_pivots(
            m_sub / csc[None, :],
            [r for r in s_ord if sum(modes_key[p_idx[r]]) >= min_deg], k_p,
        )
        if len(piv_l) != k_p:
            raise RuntimeError(f"Failed to locate {k_p} muted-bubble pivots")
        pset = set(piv_l)
        act_l = [r for r in range(len(p_idx)) if r not in pset]
        piv_g, act_g = [p_idx[r] for r in piv_l], [p_idx[r] for r in act_l]
        b_p = np.linalg.inv(m_sub[piv_l])
        resid = max(resid, float(np.max(np.abs(m_sub[piv_l] @ b_p - np.eye(k_p)))))
        sec_blks.append((piv_g, act_g, b_p, m_sub[act_l] @ b_p))
        piv_g_all.extend(piv_g)
        act_g_all.extend(act_g)
        u_rows.append(p_br)

    if resid >= 1e-10:
        raise RuntimeError(f"Oblique muted-bubble identity failed ({resid:.2e})")
    act_g_all.sort()
    act_pos, n_act = {g: i for i, g in enumerate(act_g_all)}, len(act_g_all)
    p_mut = np.zeros((len(piv_g_all), n_src), dtype=w_dt)
    r_act = np.zeros((n_src, n_act), dtype=w_dt)
    p_act = np.zeros((n_act, n_src), dtype=w_dt)
    r_act[act_g_all, np.arange(n_act)] = p_act[np.arange(n_act), act_g_all] = 1.0
    off = 0
    for piv_g, act_g, b_p, m_ab in sec_blks:
        k_p = len(piv_g)
        p_mut[off : off + k_p, piv_g] = b_p
        if act_g:
            p_act[np.ix_([act_pos[g] for g in act_g], piv_g)] = -m_ab
        off += k_p
    if (p_norm := float(np.max(np.sum(np.abs(p_act), axis=1)))) > _MAX_P_ACT_NORM:
        raise RuntimeError(
            f"Oblique muted-bubble projector ill-conditioned ({p_norm:.2e})"
        )
    rperm = np.concatenate(u_rows)
    u_items = tuple((a, _C(u_val[a][rperm].T, w_dt)) for a in alphas_key)
    p_act, r_act, p_mut = _C(p_act), _C(r_act), _C(p_mut)
    _freeze(p_act, r_act, p_mut, *(v for _, v in u_items))
    return p_act, r_act, p_mut, u_items


def _strip_muted_bubbles_basis(
    dim: int, modes_src: list[_MI], pts_unit: _Arr, *,
    sigma_hat: float | complex = 0.0, deriv_alphas: list[_MI] | None = None,
    pde_kind: str = "laplace", tensor_comps: _MI = (),
    mu: float | complex | None = None, nu: float | complex | None = None,
) -> tuple[_Arr, _Arr, _Arr, dict[_MI, _Arr]]:
    """Build exact parity-preserving oblique active/muted bubble decomposition."""
    pk, alphas = _prep_pts_alphas(dim, pts_unit, deriv_alphas)
    pa, ra, pm, u_items = _strip_muted_bubbles_basis_cached(
        int(dim), tuple(modes_src), pk, sigma_hat, alphas,
        str(pde_kind), tuple(tensor_comps), mu, nu,
    )
    return pa.copy(), ra.copy(), pm.copy(), {a: v.copy() for a, v in u_items}


def _whole_density_particular_operator(
    s_up: _Arr, r_act: _Arr, p_act: _Arr, u_mut: _Arr,
    p_mut: _Arr, q_h: _Arr, p_h: _Arr,
) -> _Arr:
    """Return own-box operator taking ``u_p`` of the whole density."""
    if p_mut.shape[0] == 0:
        return _C(s_up)
    gap = s_up - (s_up @ r_act) @ p_act - u_mut @ p_mut
    return _C(s_up - q_h @ (p_h @ gap))


def _solid_harmonic_axis_parities_3d(order: int) -> list[int]:
    """Return 3-bit ``(x, y, z)`` parity masks for 3D solid harmonics."""
    p = int(order)
    par = [0] * ((p + 1) * (p + 1))
    for n in range(p + 1):
        for m in range(-n, n + 1):
            am = abs(m)
            xp, yp = (am & 1, 0) if m >= 0 else ((am + 1) & 1, 1)
            par[n * (n + 1) + m] = xp | (yp << 1) | (((n - am) & 1) << 2)
    return par


def _eval_3d_recurrence_target_basis(
    pts_c_unit: _Arr, deg_h: int, pde_kind: str, *,
    sigma: float | complex = 0.0, box_extent: float | None = None,
    out_dtype: np.dtype[Any] | None = None,
) -> _Arr:
    """Evaluate a well-conditioned 3D second-order PDE basis on ``[-1/2, 1/2]^3``."""
    from volumential.fmm.pde_recurrence import recurrences as _rec

    dt = np.dtype(np.float64 if out_dtype is None else out_dtype)
    pts_t = _C(pts_c_unit.T, dtype=np.float64)
    rad = 0.5 * math.sqrt(3.0)
    box_l = 1.0 if box_extent is None else float(box_extent)
    if pde_kind == "laplace":
        v = _rec.eval_laplace_3d(pts_t, int(deg_h), radius=rad, equilibrate=True)
    elif pde_kind in ("yukawa", "helmholtz"):
        fn = _rec.eval_yukawa_3d if pde_kind == "yukawa" else _rec.eval_helmholtz_3d
        s_re = float(np.real(sigma))
        param = math.sqrt(max(0.0, s_re if pde_kind == "yukawa" else -s_re)) * box_l
        v = fn(pts_t, int(deg_h), param, radius=rad, equilibrate=True)
    else:
        raise ValueError(f"Unsupported 3D recurrence pde_kind={pde_kind!r}")
    assert isinstance(v, np.ndarray)
    return _C(v, dtype=dt)


def _required_harm_deg(
    dim: int, q: int, pde_order: int, *, pde_kind: str | None = None
) -> int | None:
    """Return the 3D target-degree rule ``min(3*q - 5, max_deg)``, or ``None``."""
    if dim == 3 and pde_order == 2 and q >= 3:
        cap = (
            _MAX_3D_RECURRENCE_HARM_DEG if pde_kind in _RECURRENCE_3D_PDE_KINDS
            else _MAX_3D_SECOND_ORDER_HARM_DEG
        )
        return min(3 * q - 5, cap)
    return None


def _default_harm_deg(
    dim: int, q: int, pde_order: int, *, pde_kind: str | None = None
) -> int:
    """Return default conforming target degree for ``(dim, q, pde_order)``."""
    if (req := _required_harm_deg(dim, q, pde_order, pde_kind=pde_kind)) is not None:
        return req
    if pde_order == 2:
        if q >= 4:
            return (2 * q - 1) if q >= 6 else (2 * q - 3)
        return 3 if q == 3 else 1
    if q >= 5:
        return (2 * q - 5) if dim == 2 else min(2 * q - 5, q + 2)
    return max(q - 1, 1)


def _restrict_rows_to_parity(rows: _Arr, parity: int, perms: list[_Arr]) -> _Arr:
    """Return ``rows @ Pi_parity`` with exact axis-reflection symmetry."""
    out = rows
    for ax, perm in enumerate(perms):
        out = 0.5 * (
            out - out[:, perm] if ((parity >> ax) & 1) else out + out[:, perm]
        )
    return out


def _finalize_orth_basis(
    u_cols: list[_Arr], q_par: Sequence[int], n_q: int, w_dt: Any,
    sw: _Arr, *, align: bool,
) -> tuple[_Arr, _Arr, _Arr, bool]:
    """Stack orthonormal columns, optionally align mode 0, and unweight."""
    u_all = _C(np.hstack(u_cols), w_dt) if u_cols else np.zeros((n_q, 0), w_dt)
    rot, n_p0 = False, sum(1 for p in q_par if p == 0)
    if (
        align and n_p0 > 0 and u_all.shape[1] >= n_p0
        and all(q_par[i] == 0 for i in range(n_p0))
    ):
        e0 = (sw / float(np.linalg.norm(sw))).astype(u_all.dtype, copy=False)
        u0 = u_all[:, :n_p0]
        c0 = u0.conj().T @ e0
        if float(np.linalg.norm(e0 - u0 @ c0)) < 1e-11:
            c0 = c0 / float(np.linalg.norm(c0))
            al = (
                -np.exp(1j * np.angle(c0[0])) if np.iscomplexobj(c0)
                else (-1.0 if float(c0[0]) >= 0.0 else 1.0)
            )
            vh = c0.copy()
            vh[0] -= al
            if (vn2 := float(np.real(np.vdot(vh, vh)))) > 1e-30:
                u0r = u0 - (2.0 / vn2) * np.outer(u0 @ vh, vh.conj())
                u0r[:, 0] *= np.conj(al)
                u_all = u_all.copy()
                u_all[:, :n_p0], rot = u0r, True
    return u_all, _C(u_all / sw[:, None]), _C(u_all.conj().T * sw[None, :]), rot


def _equilibrate_columns(v_h: _Arr, sw: _Arr) -> tuple[_Arr, _Arr, _Arr]:
    """Return ``(v_eq, col_sc, live)`` for ``V_H * sw[:, None]``."""
    v_w = v_h * sw[:, None]
    cn = np.linalg.norm(v_w, axis=0)
    live = cn > 1e-300
    cs = np.where(live, cn, 1.0)
    return np.where(live[None, :], v_w / cs[None, :], 0.0), cs, live


def _build_equilibrated_projector_with_orthonormal(
    V_H: _Arr, w_c_unit: _Arr, deg_H: int, q: int, dim: int, *,  # noqa: N803
    col_parities: list[int] | None = None,
) -> tuple[_Arr, _Arr, _Arr, list[int]]:
    """Compute ``(P_H, Q_orth, P_orth, q_par)`` for equilibrated ``V_H``."""
    n_q, n_th = V_H.shape
    sw = np.sqrt(w_c_unit)
    v_eq, col_sc, live = _equilibrate_columns(V_H, sw)
    if not np.any(live):
        raise ValueError(f"Basis H_{deg_H} vanishes on the {q}^{dim} GL grid")
    perms, v_work = None, v_eq
    if col_parities is None:
        sectors = [(-1, np.arange(n_th))]
    else:
        if len(col_parities) != n_th or n_q != q**dim:
            raise ValueError("col_parities does not match V_H or the q^d grid")
        g_idx = np.arange(q**dim).reshape((q,) * dim)
        perms = [_C(np.flip(g_idx, axis=a).ravel()) for a in range(dim)]
        par_arr = np.asarray(col_parities, dtype=np.int64)
        sectors = [
            (int(p), np.flatnonzero(par_arr == p)) for p in np.unique(par_arr)
        ]
        eps = float(np.finfo(np.float64).eps)
        ptol = max(
            1e-12,
            min(1e-7, 16.0 * eps * math.sqrt(n_q) * (2.0 ** (0.5 * max(deg_H, 0)))),
        )
        for ax, perm in enumerate(perms):
            sgn = np.where((par_arr >> ax) & 1, -1.0, 1.0)
            mm = float(np.max(np.abs(v_eq[perm] - sgn[None, :] * v_eq)))
            if mm > ptol:
                raise ValueError(
                    f"Basis H_{deg_H} columns do not have the stated parities "
                    f"({mm:.2e})"
                )
        v_work = v_eq.copy()
        for p, cols in sectors:
            if cols.size:
                v_work[:, cols] = _restrict_rows_to_parity(
                    v_eq[:, cols].T, p, perms
                ).T

    svds = [
        (p, c, *np.linalg.svd(v_work[:, c], full_matrices=False))
        for p, c in sectors if c.size
    ]
    s_max = max(float(sh[0]) for _, _, _, sh, _ in svds)
    w_dt = np.result_type(v_eq.dtype, np.float64)
    p_h, u_cols, q_par, rank = np.zeros((n_th, n_q), w_dt), [], [], 0
    for p, cols, u_h, s_h, vh_h in svds:
        rs = int(np.sum(s_h > _PROJECTOR_RANK_RTOL * s_max))
        rank += rs
        u_p = (
            _restrict_rows_to_parity(u_h[:, :rs].T, p, perms).T
            if (perms and rs) else u_h[:, :rs]
        )
        rows = ((vh_h[:rs].conj().T / s_h[None, :rs]) / col_sc[cols][:, None]) @ (
            u_p.conj().T * sw[None, :]
        )
        p_h[cols] = _restrict_rows_to_parity(rows, p, perms) if perms else rows
        if rs > 0:
            u_cols.append(u_p)
            q_par.extend([p] * rs)

    _, q_orth, p_orth, _ = _finalize_orth_basis(
        u_cols, q_par, n_q, w_dt, sw, align=(perms is not None)
    )
    err = (
        np.max(
            np.abs((col_sc[:, None] * (p_h @ V_H - np.eye(n_th))) / col_sc[None, :])
        )
        if rank == n_th else np.inf
    )
    if not err < 1e-11:
        err = np.max(
            np.abs((q_orth @ (p_orth @ V_H) - V_H) * sw[:, None]) / col_sc[None, :]
        )
        if not err < 1e-8:
            raise RuntimeError(f"P_H equilibrated residual too large: {err:.2e}")
    return _C(p_h), q_orth, p_orth, q_par


def _build_equilibrated_projector(
    V_H: _Arr, w_c_unit: _Arr, deg_H: int, q: int, dim: int, *,  # noqa: N803
    col_parities: list[int] | None = None,
) -> _Arr:
    """Compute column-equilibrated weighted least-squares left inverse ``P_H``."""
    return _build_equilibrated_projector_with_orthonormal(
        V_H, w_c_unit, deg_H, q, dim, col_parities=col_parities
    )[0]


def _mask_cross_parity(
    mat: _Arr, row_parities: list[int], col_parities: list[int]
) -> _Arr:
    """Zero entries of *mat* whose row and column parities differ."""
    rp, cp = np.asarray(row_parities, np.int64), np.asarray(col_parities, np.int64)
    return np.where(rp[:, None] == cp[None, :], mat, 0)


def _eval_conforming_taylor_basis_numpy(
    loc_exp: Any, out_knl: Any, pts_scaled: _Arr, rscale: float, *,
    kernel_extra_kwargs: dict[str, Any] | None = None,
    col_indices: list[int] | None = None, out_dtype: np.dtype[Any] | None = None,
) -> _Arr | None:
    """Evaluate Sumpy ``LinearPDEConformingVolumeTaylorLocalExpansion`` in NumPy."""
    import sumpy.expansion.local as sel
    import sumpy.symbolic as sym

    if (
        not isinstance(loc_exp, sel.LinearPDEConformingVolumeTaylorLocalExpansion)
        or out_knl != out_knl.get_base_kernel()
        or pts_scaled.shape[0] != (dim := int(out_knl.dim))
    ):
        return None
    kkw, bvec = kernel_extra_kwargs or {}, sym.make_sym_vector("b", dim)
    post = out_knl.postprocess_at_target(sym.Integer(1), bvec)
    if getattr(post, "free_symbols", set()) & set(bvec):
        return None
    has_c = any(isinstance(v, complex) and v.imag != 0.0 for v in kkw.values())
    knl_c = bool(out_knl.is_complex_valued) and not (
        type(out_knl).__name__ == "YukawaKernel" and dim == 3 and not has_c
    )
    is_c = (
        knl_c or has_c
        or (out_dtype is not None and np.dtype(out_dtype).kind == "c")
    )
    w_dt = np.complex128 if is_c else np.float64
    subs = {
        sym.Symbol(n): v for k, v in kkw.items()
        for n in (str(k), f"_spatial_constant_{k}")
    }

    def _ev(expr: Any) -> float | complex:
        """Substitute parameters and convert *expr* to Python scalar."""
        if subs and hasattr(expr, "subs"):
            expr = expr.subs(subs)
        if hasattr(expr, "evalf"):
            expr = expr.evalf()
        return complex(expr) if is_c else float(expr)

    try:
        sc = _ev(post * out_knl.get_global_scaling_const())
        rs = float(rscale) if getattr(loc_exp, "use_rscale", True) else 1.0
        wr = loc_exp.expansion_terms_wrangler
        proj = wr.get_projection_matrix(sym.sympify(rs))
        fids = np.asarray(wr.get_full_coefficient_identifiers(), dtype=np.int32)
        pmat = np.zeros(proj.shape, dtype=w_dt)
        for ri in range(proj.shape[0]):
            for ci, co in proj.from_input_coeffs_by_row[ri]:
                pmat[ri, ci] += _ev(co)
            for pr, co in proj.from_output_coeffs_by_row[ri]:
                pmat[ri] += _ev(co) * pmat[pr]
    except (TypeError, ValueError, RuntimeError):
        return None
    if col_indices is not None:
        pmat = _C(pmat[:, col_indices])
    max_d = int(loc_exp.order)
    inv_f = np.array([1.0 / math.factorial(k) for k in range(max_d + 1)])[:, None]
    pows = [t * inv_f for t in _axis_powers(pts_scaled / rs, max_d)]
    mon = _eval_tensor_prod(pows, fids)
    return _C(sc * (mon.T @ pmat), dtype=w_dt)


def _node_projection_lebesgue(V_H: _Arr, P_H: _Arr) -> float:  # noqa: N803
    """Return the max-norm Lebesgue constant of the nodal projection ``V_H P_H``."""
    return float(np.max(np.sum(np.abs(V_H @ P_H), axis=1)))


def encode_bd_code(perm: Sequence[int], refl_mask: int) -> int:
    """Encode hyperoctahedral ``(perm, refl_mask)`` in :math:`B_d` into 6 bits."""
    pt = tuple(int(a) for a in perm)
    if pt not in _BD_PERM_TO_IDX:
        raise ValueError(f"invalid axis permutation {pt!r}")
    mi = int(refl_mask)
    if not (0 <= mi < (1 << len(pt))):
        raise ValueError(f"refl_mask={mi} out of range for dim={len(pt)}")
    return (_BD_PERM_TO_IDX[pt] << 3) | mi


def decode_bd_code(b_code: int, dim: int) -> tuple[_MI, int]:
    """Decode a 6-bit :math:`B_d` code into ``(perm, refl_mask)``."""
    if dim not in _BD_PERMS:
        raise ValueError(f"unsupported dim={dim}; expected 2 or 3")
    code, perms = int(b_code), _BD_PERMS[dim]
    pi, rm = code >> 3, code & 7
    if not (0 <= pi < len(perms)) or rm >= (1 << dim):
        raise ValueError(f"invalid b_code={code} for dim={dim}")
    return perms[pi], rm


def bd_grid_node_perm(q: int, dim: int, perm: Sequence[int], refl_mask: int) -> _Arr:
    """Return canonical ``q^d`` node permutation for ``(perm, refl_mask)``."""
    pt = tuple(int(a) for a in perm)
    if dim not in _BD_PERMS or len(pt) != dim:
        raise ValueError(f"invalid (dim={dim}, perm={pt!r})")
    g = np.arange(int(q) ** dim, dtype=np.int64).reshape((int(q),) * dim)
    for b in range(dim):
        if (int(refl_mask) >> b) & 1:
            g = np.flip(g, axis=b)
    return _C(np.transpose(g, pt).ravel(), dtype=np.int64)


def infer_bd_code_from_node_perm(fwd_c: _Arr, q: int, dim: int) -> int:
    """Extract and verify the 6-bit :math:`B_d` code of node map *fwd_c*."""
    if dim not in _BD_PERMS:
        raise ValueError(f"unsupported dim={dim}; expected 2 or 3")
    qi, arr = int(q), np.asarray(fwd_c, dtype=np.int64).ravel()
    if arr.size != qi**dim:
        raise ValueError(f"expected length {qi**dim}, got {arr.size}")
    if qi < 2:
        return encode_bd_code(tuple(range(dim)), 0)
    xi = np.arange(qi, dtype=np.float64) - 0.5 * (qi - 1)
    pts = np.stack([g.ravel() for g in np.meshgrid(*([xi] * dim), indexing="ij")])
    rot = np.round((pts[:, arr] @ pts.T) / float(np.sum(pts[0] * pts[0]))).astype(
        np.int64
    )
    if not np.array_equal(rot @ rot.T, np.eye(dim, dtype=np.int64)):
        raise ValueError("node permutation is not a hyperoctahedral B_d transform")
    perm_l, rmask = [0] * dim, 0
    for b in range(dim):
        ac = int(np.argmax(np.abs(rot[b])))
        if abs(sgn := int(rot[b, ac])) != 1:
            raise ValueError("node permutation is not a signed permutation")
        perm_l[ac] = b
        rmask |= (1 << b) if sgn < 0 else 0
    code = encode_bd_code(perm_l, rmask)
    if not np.array_equal(arr, bd_grid_node_perm(qi, dim, perm_l, rmask)):
        raise ValueError("node permutation failed exact B_d verification")
    return code


def build_bd_source_mode_maps(
    modes_act: Sequence[_MI], dim: int
) -> tuple[_Arr, _Arr, bool]:
    """Build :math:`B_d` parity and :math:`S_d` gather maps for active modes."""
    if dim not in _BD_PERMS:
        raise ValueError(f"unsupported dim={dim}; expected 2 or 3")
    perms, ns = _BD_PERMS[dim], len(modes_act)
    src_par = np.asarray([_mode_parity(m) for m in modes_act], dtype=np.int32)
    m2i = {tuple(int(c) for c in m): i for i, m in enumerate(modes_act)}
    gather, is_sd = np.zeros((len(perms), ns), dtype=np.int32), True
    for pi_i, pi in enumerate(perms):
        for mi, mc in enumerate(modes_act):
            if (f := m2i.get(tuple(int(mc[pi[a]]) for a in range(dim)))) is None:
                is_sd = False
                break
            gather[pi_i, mi] = f
        if not is_sd:
            break
    if not is_sd:
        gather = np.broadcast_to(
            np.arange(ns, dtype=np.int32), (len(perms), ns)
        ).copy()
    return _C(src_par), _C(gather), is_sd


@dataclass(frozen=True)
class BDEquivariantTargetBasis:
    """Parity-blocked :math:`L^2(w)`-orthonormal :math:`B_d` target basis."""

    dim: int
    q: int
    n_orth: int
    Q_H: _Arr
    P_Q: _Arr
    q_par: _MI
    perm_list: tuple[_MI, ...]
    A_Q_by_perm: tuple[_Arr | None, ...]
    M_H_to_Q: _Arr
    is_sd_equivariant: bool


def _permute_parity_bits(parity: int, pi: _MI) -> int:
    """Return axis-parity bitmask after output axis ``a`` reads input ``pi[a]``."""
    return sum((1 << a) for a, s_a in enumerate(pi) if (parity >> s_a) & 1)


def build_bd_equivariant_target_basis(
    V_H: _Arr, w_c_unit: _Arr, q: int, dim: int,  # noqa: N803
    col_parities: Sequence[int], *, rank_rtol: float = _PROJECTOR_RANK_RTOL,
    verify_tol: float = 1e-11,
) -> BDEquivariantTargetBasis:
    """Construct an :math:`L^2(w)`-orthonormal :math:`B_d`-equivariant basis."""
    if dim not in _BD_PERMS:
        raise ValueError(f"unsupported dim={dim}; expected 2 or 3")
    qi, (n_q, n_th) = int(q), (int(V_H.shape[0]), int(V_H.shape[1]))
    if n_q != qi**dim or len(col_parities) != n_th:
        raise ValueError("V_H shape or col_parities does not match the q^d grid")
    w_dt = np.complex128 if np.iscomplexobj(V_H) else np.float64
    sw = np.sqrt(np.asarray(w_c_unit, dtype=np.float64))
    v_eq, _, _ = _equilibrate_columns(np.asarray(V_H, dtype=w_dt), sw)

    oct_f, n_oct_idx, par_s = _octant_host_tables(dim, qi)
    n_oct, n_par = int(oct_f.size), 1 << dim
    mult = np.bincount(n_oct_idx, minlength=n_oct).astype(np.float64)
    xi = _build_1d_gl_to_cheb_cached(qi)[0]
    pts_g = np.stack([g.ravel() for g in np.meshgrid(*([xi] * dim), indexing="ij")])
    z_ax, ax_bits = np.abs(pts_g[:, oct_f]) < 1e-14, np.arange(dim)
    aoi_list = [
        np.flatnonzero(~np.any(z_ax & (((p >> ax_bits) & 1)[:, None] > 0), axis=0))
        for p in range(n_par)
    ]
    par_arr = np.asarray(col_parities, dtype=np.int64)
    svds, s_max = {}, 0.0
    for p in range(n_par):
        cols, aoi = np.flatnonzero(par_arr == p), aoi_list[p]
        if cols.size and aoi.size:
            uo, so, _ = np.linalg.svd(
                v_eq[oct_f[aoi]][:, cols] * np.sqrt(mult[aoi])[:, None],
                full_matrices=False,
            )
            svds[p] = (uo, so)
            if so.size:
                s_max = max(s_max, float(so[0]))

    def _lift(p: int, aoi: _Arr, vecs: _Arr) -> _Arr:
        """Lift active positive-octant vectors to full ``q^d`` parity-p grid."""
        pad = np.zeros((n_oct, vecs.shape[1]), dtype=w_dt)
        pad[aoi] = vecs / np.sqrt(mult[aoi])[:, None]
        return par_s[:, p : p + 1] * pad[n_oct_idx]

    u_orig, rank_p = {}, {}
    for p in range(n_par):
        if p not in svds:
            u_orig[p], rank_p[p] = np.zeros((n_q, 0), w_dt), 0
        else:
            uo, so = svds[p]
            rs = int(np.sum(so > float(rank_rtol) * s_max))
            rank_p[p], u_orig[p] = rs, _lift(p, aoi_list[p], uo[:, :rs])

    perms = _BD_PERMS[dim]
    g_idx = np.arange(n_q, dtype=np.int64).reshape((qi,) * dim)
    pi_fwd = [_C(np.transpose(g_idx, pi).ravel()) for pi in perms]
    u_cols: list[_Arr] = []
    q_par_l: list[int] = []
    is_sd, a_q_by_p = False, (None,) * len(perms)

    if all(
        rank_p[p] == rank_p[_permute_parity_bits(p, pi)]
        for p in range(n_par) for pi in perms
    ):
        sym_cols, sym_pars, sd_ok, inv_np = [], [], True, 1.0 / len(perms)
        for p in range(n_par):
            if not (rp := rank_p[p]):
                continue
            aoi = aoi_list[p]
            ia, sm = oct_f[aoi], np.sqrt(mult[aoi])
            s_oct = np.zeros((aoi.size, aoi.size), dtype=w_dt)
            for p_i, pi in enumerate(perms):
                inv_pi = tuple(int(np.argsort(pi)[a]) for a in range(dim))
                if (us := u_orig[_permute_parity_bits(p, inv_pi)]).shape[1]:
                    u_sub = us[pi_fwd[p_i][ia]]
                    s_oct += u_sub @ u_sub.conj().T
            s_w = (s_oct * inv_np) * np.outer(sm, sm)
            ev, evec = np.linalg.eigh(0.5 * (s_w + s_w.conj().T))
            if float(ev[-rp]) < 1.0 - 1e-6 or (
                rp < ev.size and float(ev[-rp - 1]) > 1e-6
            ):
                sd_ok = False
                break
            sym_cols.append(_lift(p, aoi, evec[:, -rp:]))
            sym_pars.extend([p] * rp)
        if sd_ok and sym_cols:
            uc = _C(np.hstack(sym_cols))
            amats: list[_Arr | None] = [None]
            for p_i in range(1, len(perms)):
                ap = _C(uc.conj().T @ uc[pi_fwd[p_i]])
                if float(np.max(np.abs(uc[pi_fwd[p_i]] - uc @ ap))) > verify_tol:
                    break
                amats.append(ap)
            else:
                u_cols, q_par_l, is_sd, a_q_by_p = [uc], sym_pars, True, tuple(amats)

    if not is_sd:
        u_cols = [u_orig[p] for p in range(n_par) if rank_p[p] > 0]
        q_par_l = [p for p in range(n_par) for _ in range(rank_p[p])]
    u_all, q_h, p_q, rot = _finalize_orth_basis(
        u_cols, q_par_l, n_q, w_dt, sw, align=True
    )
    if rot and is_sd:
        a_q_by_p = tuple(
            None if p_i == 0 else _C(u_all.conj().T @ u_all[pi_fwd[p_i]])
            for p_i in range(len(perms))
        )
    return BDEquivariantTargetBasis(
        dim, qi, int(q_h.shape[1]), q_h, p_q, tuple(q_par_l), perms, a_q_by_p,
        _C(p_q @ np.asarray(V_H, dtype=w_dt)), is_sd,
    )


__all__ = [
    "BDEquivariantTargetBasis", "bd_grid_node_perm",
    "build_bd_equivariant_target_basis", "build_bd_source_mode_maps",
    "decode_bd_code", "encode_bd_code", "infer_bd_code_from_node_perm",
    "select_chebyshev_mode_indices",
]
