# SPDX-License-Identifier: MIT
"""Modal bases, particular-solution operators, muted bubbles, and octant folding.

Provides the pure-NumPy/OpenCL mathematical building blocks shared by the Sumpy
and FMMLib PDE-conforming leaf engines:

- Chebyshev modal truncation (:func:`select_chebyshev_mode_indices`),
- exact :math:`O_h`-symmetric particular solvers and derivative projections for
  2D/3D Laplace, Helmholtz, Yukawa, Biharmonic, Stokeslet, Stresslet,
  Elasticity (Navier--Cauchy), and Brinkmanlet PDEs,
- parity-preserving oblique muted-bubble stripping,
- :math:`2^d`-way positive-octant butterfly metadata and modal/Walsh--Hadamard
  folding,
- column-equilibrated weighted least-squares projectors and CSR parity packing.
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
from itertools import permutations, product
import math
from collections.abc import Sequence
from typing import Any

import numpy as np
from numpy.polynomial.chebyshev import chebvander
from numpy.polynomial.legendre import leggauss
import pyopencl as cl
import pyopencl.array as cla


def select_chebyshev_mode_indices(
    dim: int, q_order: int, truncation: str = "max"
) -> list[tuple[int, ...]]:
    """Return sorted 2D/3D Chebyshev multi-indices for *truncation*.

    :arg dim: Spatial dimension (``2`` or ``3``).
    :arg q_order: Number of Gauss--Legendre nodes per axis.
    :arg truncation: One of ``"max"``, ``"euclidean"``, or ``"total"``.
    """
    if dim not in (2, 3):
        raise NotImplementedError(f"dim={dim} not supported")
    if truncation not in ("max", "euclidean", "total"):
        raise ValueError(f"unknown truncation={truncation!r}")
    r = q_order - 1
    r2 = r * r
    all_mi = product(range(q_order), repeat=dim)
    if truncation == "max":
        return list(all_mi)
    if truncation == "euclidean":
        return [mi for mi in all_mi if sum(c * c for c in mi) <= r2]
    return [mi for mi in all_mi if sum(mi) <= r]


def _mode_parity(mi: tuple[int, ...]) -> int:
    """Return the axis-parity bitmask of multi-index *mi*."""
    p = 0
    for ax, v in enumerate(mi):
        if int(v) & 1:
            p |= 1 << ax
    return p


@lru_cache(maxsize=64)
def _cheb_to_monomial_1d(max_deg: int) -> np.ndarray:
    """Return ``(max_deg+1, max_deg+1)`` matrix converting Chebyshev ``T_k`` to monomials."""
    mat = np.zeros((max_deg + 1, max_deg + 1), dtype=np.float64)
    mat[0, 0] = 1.0
    if max_deg >= 1:
        mat[1, 1] = 1.0
    for k in range(2, max_deg + 1):
        mat[1 : k + 1, k] = 2.0 * mat[:k, k - 1]
        mat[: k - 1, k] -= mat[: k - 1, k - 2]
    mat.setflags(write=False)
    return mat


@lru_cache(maxsize=64)
def _build_1d_gl_to_cheb_cached(
    q: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Cached read-only 1D Gauss--Legendre-to-Chebyshev matrices on ``[-1/2, 1/2]``."""
    t_gl, w_std = leggauss(q)
    xi = np.ascontiguousarray(0.5 * t_gl)
    w1 = np.ascontiguousarray(0.5 * w_std)
    v_cheb = np.ascontiguousarray(chebvander(t_gl, q - 1))
    c_mat = np.ascontiguousarray(np.linalg.inv(v_cheb))
    for arr in (xi, w1, v_cheb, c_mat):
        arr.setflags(write=False)
    return xi, w1, v_cheb, c_mat


def _build_1d_gl_to_cheb(
    q: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Return ``(xi_unit, w_unit_1d, V_cheb_at_gl, C_gl_to_cheb)`` on ``[-1/2, 1/2]``."""
    xi, w1, v_cheb, c_mat = _build_1d_gl_to_cheb_cached(int(q))
    return xi.copy(), w1.copy(), v_cheb.copy(), c_mat.copy()


@lru_cache(maxsize=256)
def _homogeneous_monomial_layer_data(
    dim: int, deg: int
) -> tuple[
    list[tuple[int, ...]],
    np.ndarray,
    np.ndarray,
    dict[tuple[int, ...], int],
    tuple[np.ndarray, ...],
]:
    """Cached ``(layer_tuples, exps, parities, idx_map, idx_by_parity)`` for ``(dim, deg)``."""
    if dim == 2:
        lay = [(a, deg - a) for a in range(deg + 1)]
    else:
        lay = [
            (a, b, deg - a - b)
            for a in range(deg + 1)
            for b in range(deg - a + 1)
        ]
    exps = np.asarray(lay, dtype=np.int32)
    weights = np.array([1 << ax for ax in range(dim)], dtype=np.int32)
    par = ((exps & 1) @ weights).astype(np.int32)
    by_par = tuple(np.flatnonzero(par == p) for p in range(1 << dim))
    for arr in (exps, par, *by_par):
        arr.setflags(write=False)
    idx_map = {e: i for i, e in enumerate(lay)}
    return lay, exps, par, idx_map, by_par


def _homogeneous_monomial_layer(dim: int, deg: int) -> list[tuple[int, ...]]:
    """Return all *dim*-dimensional monomial multi-indices of total degree *deg*."""
    return list(_homogeneous_monomial_layer_data(dim, deg)[0])


@lru_cache(maxsize=256)
def _laplacian_parity_blocks(
    dim: int, deg: int
) -> dict[int, tuple[np.ndarray, np.ndarray, np.ndarray]]:
    """Cached parity-block minimum-norm right-inverses of ``-Delta`` on ``(dim, deg)``.

    Every parity sector ``L_p`` of ``-Delta: P_{deg+2}^{(p)} -> P_{deg}^{(p)}``
    has full row rank, so normal-equations ``L_p^T (L_p L_p^T)^{-1}`` (with thin
    QR fallback at extreme degrees) matches ``np.linalg.pinv(L_p)`` to machine
    precision (~``1e-16``) at >300x the speed of dense SVD.
    """
    _, exps_f, _, _, f_by_par = _homogeneous_monomial_layer_data(dim, deg)
    _, exps_u, _, _, u_by_par = _homogeneous_monomial_layer_data(dim, deg + 2)
    n_f = int(exps_f.shape[0])
    sectors: dict[int, tuple[np.ndarray, np.ndarray, np.ndarray]] = {}
    for p in range(1 << dim):
        r_idx = f_by_par[p]
        c_idx = u_by_par[p]
        if r_idx.size == 0:
            continue
        inv_r = np.empty(n_f, dtype=np.int32)
        inv_r[r_idx] = np.arange(r_idx.size, dtype=np.int32)
        e_u = exps_u[c_idx]
        L_p = np.zeros((r_idx.size, c_idx.size), dtype=np.float64)
        for ax in range(dim):
            a_ax = e_u[:, ax]
            mask = a_ax >= 2
            if not np.any(mask):
                continue
            j_loc = np.flatnonzero(mask)
            b_exps = e_u[mask].copy()
            b_exps[:, ax] -= 2
            if dim == 2:
                f_glob = b_exps[:, 0]
            else:
                ba = b_exps[:, 0]
                f_glob = ba * (deg + 1) - (ba * (ba - 1)) // 2 + b_exps[:, 1]
            a_f = a_ax[mask].astype(np.float64)
            L_p[inv_r[f_glob], j_loc] += -4.0 * a_f * (a_f - 1.0)
        try:
            if deg <= 40:
                s_p = np.ascontiguousarray(np.linalg.solve(L_p @ L_p.T, L_p).T)
            else:
                q_m, r_m = np.linalg.qr(L_p.T, mode="reduced")
                s_p = np.ascontiguousarray(np.linalg.solve(r_m, q_m.T).T)
        except np.linalg.LinAlgError:
            s_p = np.ascontiguousarray(np.linalg.pinv(L_p, rcond=1e-14))
        s_p.setflags(write=False)
        sectors[p] = (r_idx, c_idx, s_p)
    return sectors


def _add_deriv_axes(alpha: tuple[int, ...], *axes: int) -> tuple[int, ...]:
    """Return *alpha* incremented by one along each axis in *axes*."""
    out = list(alpha)
    for ax in axes:
        out[ax] += 1
    return tuple(out)


_MAX_3D_SECOND_ORDER_HARM_DEG = 28
_MAX_3D_RECURRENCE_HARM_DEG = 48
_RECURRENCE_3D_PDE_KINDS = frozenset({"laplace", "yukawa", "helmholtz"})


def _solid_harmonic_axis_parities_3d(order: int) -> list[int]:
    """Return 3-bit ``(x, y, z)`` parity masks for 3D solid harmonics ``n=0..order``.

    Matches the ``idx(n, m) = n * (n + 1) + m`` ordering of
    :func:`volumential.fmm.pde_recurrence.recurrences.eval_laplace_3d`,
    :func:`~volumential.fmm.pde_recurrence.recurrences.eval_yukawa_3d`, and
    :func:`~volumential.fmm.pde_recurrence.recurrences.eval_helmholtz_3d`.
    """
    p = int(order)
    parities = [0] * ((p + 1) * (p + 1))
    for n in range(p + 1):
        for m in range(-n, n + 1):
            am = abs(m)
            z_par = (n - am) & 1
            if m >= 0:
                x_par = am & 1
                y_par = 0
            else:
                x_par = (am + 1) & 1
                y_par = 1
            parities[n * (n + 1) + m] = x_par | (y_par << 1) | (z_par << 2)
    return parities


def _eval_3d_recurrence_target_basis(
    pts_c_unit: np.ndarray,
    deg_h: int,
    pde_kind: str,
    *,
    sigma: float | complex = 0.0,
    box_extent: float | None = None,
    out_dtype: np.dtype[Any] | None = None,
) -> np.ndarray:
    """Evaluate a well-conditioned 3D second-order PDE basis on ``[-1/2, 1/2]^3``.

    Uses the :math:`L^2(\\hat{B}^3)`-orthonormal solid-harmonic and Miller
    spherical-Bessel recurrences in
    :mod:`volumential.fmm.pde_recurrence.recurrences`, avoiding the high-degree
    monomial Taylor conditioning limit above degree 28.
    """
    from volumential.fmm.pde_recurrence.recurrences import (
        eval_helmholtz_3d,
        eval_laplace_3d,
        eval_yukawa_3d,
    )

    dt = np.dtype(np.float64) if out_dtype is None else np.dtype(out_dtype)
    pts_t = np.ascontiguousarray(pts_c_unit.T, dtype=np.float64)
    rad = 0.5 * math.sqrt(3.0)
    if pde_kind == "laplace":
        v_mat = eval_laplace_3d(pts_t, int(deg_h), radius=rad, equilibrate=True)
    elif pde_kind == "yukawa":
        b_l = 1.0 if box_extent is None else float(box_extent)
        kappa_unit = math.sqrt(max(0.0, float(np.real(sigma)))) * b_l
        v_mat = eval_yukawa_3d(
            pts_t, int(deg_h), kappa_unit, radius=rad, equilibrate=True
        )
    elif pde_kind == "helmholtz":
        b_l = 1.0 if box_extent is None else float(box_extent)
        k_unit = math.sqrt(max(0.0, -float(np.real(sigma)))) * b_l
        v_mat = eval_helmholtz_3d(
            pts_t, int(deg_h), k_unit, radius=rad, equilibrate=True
        )
    else:
        raise ValueError(f"Unsupported 3D recurrence pde_kind={pde_kind!r}")
    assert isinstance(v_mat, np.ndarray)
    return np.ascontiguousarray(v_mat, dtype=dt)


def _required_harm_deg(
    dim: int, q: int, pde_order: int, *, pde_kind: str | None = None
) -> int | None:
    """Return the 3D target-degree rule ``min(3*q - 5, max_deg)``, or ``None``.

    For 3D Laplace/Yukawa/Helmholtz (which use stable spherical-harmonic /
    spherical-Bessel recurrences), ``max_deg = 48`` so ``3*q - 5`` is preserved
    up to ``q = 17``; generic Sumpy monomial Taylor bases cap at ``28``.
    """
    if dim == 3 and pde_order == 2 and q >= 3:
        max_deg = (
            _MAX_3D_RECURRENCE_HARM_DEG
            if pde_kind in _RECURRENCE_3D_PDE_KINDS
            else _MAX_3D_SECOND_ORDER_HARM_DEG
        )
        return min(3 * q - 5, max_deg)
    return None


def _default_harm_deg(
    dim: int, q: int, pde_order: int, *, pde_kind: str | None = None
) -> int:
    """Return default conforming target degree :math:`p` for (*dim*, *q*, *pde_order*)."""
    required = _required_harm_deg(dim, q, pde_order, pde_kind=pde_kind)
    if required is not None:
        return required
    if pde_order == 2:
        if q >= 4:
            return (2 * q - 1) if q >= 6 else (2 * q - 3)
        return 3 if q == 3 else 1
    if q >= 5:
        return (2 * q - 5) if dim == 2 else min(2 * q - 5, q + 2)
    return max(q - 1, 1)


_PROJECTOR_RANK_RTOL = 1e-12
_MAX_P_ACT_NORM = 1e3


def _grid_reflection_perms(q: int, dim: int) -> list[np.ndarray]:
    """Return the node permutations of the *dim* axis reflections of the :math:`q^d` grid."""
    idx = np.arange(q**dim).reshape((q,) * dim)
    return [np.ascontiguousarray(np.flip(idx, axis=a).ravel()) for a in range(dim)]


def _restrict_rows_to_parity(
    rows: np.ndarray, parity: int, perms: list[np.ndarray]
) -> np.ndarray:
    """Return ``rows @ Pi_parity`` with exact symmetry under every axis reflection."""
    out = rows
    for ax, perm in enumerate(perms):
        out = 0.5 * (out - out[:, perm]) if ((parity >> ax) & 1) else 0.5 * (out + out[:, perm])
    return out


def _align_constant_mode_first(
    u_all: np.ndarray,
    q_par_list: Sequence[int],
    sw: np.ndarray,
) -> tuple[np.ndarray, bool]:
    """Rotate parity-0 columns of *u_all* so column 0 aligns with the constant mode.

    Keeps logarithmic 2D Laplace displacement-mass terms landing cleanly on
    column 0 of any :math:`L^2(w)`-orthonormal target basis. Returns
    ``(u_aligned, rotated)``.
    """
    n_p0 = sum(1 for p in q_par_list if p == 0)
    if n_p0 <= 0 or u_all.shape[1] < n_p0:
        return u_all, False
    # Parity-0 columns must be contiguous at the front (as produced by
    # parity-sorted SVD / Reynolds blocks).
    if any(q_par_list[i] != 0 for i in range(n_p0)):
        return u_all, False
    work_dt = u_all.dtype
    e0 = (sw / float(np.linalg.norm(sw))).astype(work_dt, copy=False)
    u0 = u_all[:, :n_p0]
    c0 = u0.conj().T @ e0
    proj_res = float(np.linalg.norm(e0 - u0 @ c0))
    if proj_res >= 1e-11:
        return u_all, False
    c0 = c0 / float(np.linalg.norm(c0))
    alpha = (
        -np.exp(1j * np.angle(c0[0]))
        if np.iscomplexobj(c0)
        else (-1.0 if float(c0[0]) >= 0.0 else 1.0)
    )
    v_h = c0.copy()
    v_h[0] -= alpha
    v_norm2 = float(np.real(np.vdot(v_h, v_h)))
    if v_norm2 <= 1e-30:
        return u_all, False
    u0_rot = u0 - (2.0 / v_norm2) * np.outer(u0 @ v_h, v_h.conj())
    phase = np.conj(alpha)
    u0_rot[:, 0] *= phase
    u_out = u_all.copy()
    u_out[:, :n_p0] = u0_rot
    return u_out, True


def _build_equilibrated_projector_with_orthonormal(
    V_H: np.ndarray,
    w_c_unit: np.ndarray,
    deg_H: int,
    q: int,
    dim: int,
    *,
    col_parities: list[int] | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, list[int]]:
    """Compute ``(P_H, Q_orth, P_orth, q_par)`` for the equilibrated range of ``V_H``.

    ``P_H`` is the column-equilibrated weighted least-squares left inverse of
    ``V_H``. ``(Q_orth, P_orth)`` is a parity-blocked :math:`L^2(w)`-orthonormal
    basis/projector pair spanning the exact same retained range as ``V_H P_H``,
    with condition number ``1`` and exact reflection symmetry, avoiding the
    catastrophic cancellation of forming ``V_H @ (P_H @ x)`` at high degree.
    """
    n_q, n_tgt_H = V_H.shape
    sw = np.sqrt(w_c_unit)
    V_H_w = V_H * sw[:, None]
    col_norms = np.linalg.norm(V_H_w, axis=0)
    live = col_norms > 1e-300
    if not np.any(live):
        raise ValueError(f"Basis H_{deg_H} vanishes on the {q}^{dim} GL grid")
    col_sc = np.where(live, col_norms, 1.0)
    V_eq = np.where(live[None, :], V_H_w / col_sc[None, :], 0.0)

    perms: list[np.ndarray] | None = None
    if col_parities is None:
        sectors: list[tuple[int, np.ndarray]] = [(-1, np.arange(n_tgt_H))]
    else:
        if len(col_parities) != n_tgt_H or n_q != q**dim:
            raise ValueError("col_parities does not match V_H or the q^d grid")
        perms = _grid_reflection_perms(q, dim)
        par_arr = np.asarray(col_parities, dtype=np.int64)
        sectors = [(int(p), np.flatnonzero(par_arr == p)) for p in np.unique(par_arr)]
        for ax, perm in enumerate(perms):
            sign_ax = np.where((par_arr >> ax) & 1, -1.0, 1.0)
            mism = np.max(np.abs(V_eq[perm, :] - sign_ax[None, :] * V_eq))
            if mism > 1e-12:
                raise ValueError(
                    f"Basis H_{deg_H} columns do not have the stated parities "
                    f"on the {q}^{dim} grid (mismatch {mism:.2e})"
                )

    svds = [
        (p, cols, *np.linalg.svd(V_eq[:, cols], full_matrices=False))
        for p, cols in sectors
        if cols.size
    ]
    s_max = max(float(s_h[0]) for _, _, _, s_h, _ in svds)
    work_dt = np.result_type(V_eq.dtype, np.float64)
    P_H = np.zeros((n_tgt_H, n_q), dtype=work_dt)
    u_cols: list[np.ndarray] = []
    q_par: list[int] = []
    rank = 0
    for p, cols, U_h, s_h, Vh_h in svds:
        r_s = int(np.sum(s_h > _PROJECTOR_RANK_RTOL * s_max))
        rank += r_s
        u_p = U_h[:, :r_s]
        if perms is not None and r_s > 0:
            u_p = _restrict_rows_to_parity(u_p.T, p, perms).T
        rows = ((Vh_h[:r_s].conj().T / s_h[None, :r_s]) / col_sc[cols][:, None]) @ (
            u_p.conj().T * sw[None, :]
        )
        if perms is not None:
            rows = _restrict_rows_to_parity(rows, p, perms)
        P_H[cols] = rows
        if r_s > 0:
            u_cols.append(u_p)
            q_par.extend([p] * r_s)

    u_all = (
        np.ascontiguousarray(np.hstack(u_cols), dtype=work_dt)
        if u_cols
        else np.zeros((n_q, 0), dtype=work_dt)
    )
    if perms is not None:
        u_all, _ = _align_constant_mode_first(u_all, q_par, sw)
    Q_orth = np.ascontiguousarray(u_all / sw[:, None])
    P_orth = np.ascontiguousarray(u_all.conj().T * sw[None, :])

    err_eq = (
        np.max(
            np.abs((col_sc[:, None] * (P_H @ V_H - np.eye(n_tgt_H))) / col_sc[None, :])
        )
        if rank == n_tgt_H
        else np.inf
    )
    if not err_eq < 1e-11:
        err_eq = np.max(
            np.abs((Q_orth @ (P_orth @ V_H) - V_H) * sw[:, None]) / col_sc[None, :]
        )
        if not err_eq < 1e-8:
            raise RuntimeError(f"P_H equilibrated residual too large: {err_eq:.2e}")
    return np.ascontiguousarray(P_H), Q_orth, P_orth, q_par


def _build_equilibrated_projector(
    V_H: np.ndarray,
    w_c_unit: np.ndarray,
    deg_H: int,
    q: int,
    dim: int,
    *,
    col_parities: list[int] | None = None,
) -> np.ndarray:
    """Compute the column-equilibrated weighted least-squares left inverse ``P_H`` of ``V_H``."""
    P_H, _, _, _ = _build_equilibrated_projector_with_orthonormal(
        V_H, w_c_unit, deg_H, q, dim, col_parities=col_parities
    )
    return P_H


def _mask_cross_parity(
    mat: np.ndarray, row_parities: list[int], col_parities: list[int]
) -> np.ndarray:
    """Zero entries of *mat* whose row and column parities differ."""
    rp = np.asarray(row_parities, dtype=np.int64)
    cp = np.asarray(col_parities, dtype=np.int64)
    return np.where(rp[:, None] == cp[None, :], mat, 0)


def _eval_conforming_taylor_basis_numpy(
    loc_exp: Any,
    out_knl: Any,
    pts_scaled: np.ndarray,
    rscale: float,
    *,
    kernel_extra_kwargs: dict[str, Any] | None = None,
    col_indices: list[int] | None = None,
    out_dtype: np.dtype[Any] | None = None,
) -> np.ndarray | None:
    """Evaluate a Sumpy ``LinearPDEConformingVolumeTaylorLocalExpansion`` in NumPy."""
    import sumpy.expansion.local as sel
    import sumpy.symbolic as sym

    if not isinstance(loc_exp, sel.LinearPDEConformingVolumeTaylorLocalExpansion):
        return None
    if out_knl != out_knl.get_base_kernel():
        return None
    dim = int(out_knl.dim)
    if pts_scaled.shape[0] != dim:
        return None

    kkw = kernel_extra_kwargs or {}
    bvec = sym.make_sym_vector("b", dim)
    post = out_knl.postprocess_at_target(sym.Integer(1), bvec)
    if getattr(post, "free_symbols", set()) & set(bvec):
        return None

    # Sumpy's 3D YukawaKernel inherits is_complex_valued=True from
    # HelmholtzKernel even though e^{-lam*r}/(4*pi*r) and its Taylor
    # projection are purely real whenever lam is real.
    has_cplx_param = any(
        isinstance(v, complex) and v.imag != 0.0 for v in kkw.values()
    )
    knl_is_cplx = bool(out_knl.is_complex_valued) and not (
        type(out_knl).__name__ == "YukawaKernel" and dim == 3 and not has_cplx_param
    )
    is_cplx = (
        knl_is_cplx
        or has_cplx_param
        or (out_dtype is not None and np.dtype(out_dtype).kind == "c")
    )
    work_dt = np.complex128 if is_cplx else np.float64
    subs: dict[Any, Any] = {}
    for k, v in kkw.items():
        ks = str(k)
        subs[sym.Symbol(ks)] = v
        subs[sym.Symbol(f"_spatial_constant_{ks}")] = v

    def _eval_scalar(expr: Any) -> float | complex:
        if subs and hasattr(expr, "subs"):
            expr = expr.subs(subs)
        if hasattr(expr, "evalf"):
            expr = expr.evalf()
        return complex(expr) if is_cplx else float(expr)

    try:
        scale_val = _eval_scalar(post * out_knl.get_global_scaling_const())
    except (TypeError, ValueError, RuntimeError):
        return None

    rs = float(rscale) if getattr(loc_exp, "use_rscale", True) else 1.0
    wr = loc_exp.expansion_terms_wrangler
    proj = wr.get_projection_matrix(sym.sympify(rs))
    full_ids = np.asarray(wr.get_full_coefficient_identifiers(), dtype=np.int32)
    n_full, n_stored = proj.shape

    proj_mat = np.zeros((n_full, n_stored), dtype=work_dt)
    try:
        for row_idx in range(n_full):
            for col_idx, coeff in proj.from_input_coeffs_by_row[row_idx]:
                proj_mat[row_idx, col_idx] += _eval_scalar(coeff)
            for prev_row, coeff in proj.from_output_coeffs_by_row[row_idx]:
                proj_mat[row_idx, :] += _eval_scalar(coeff) * proj_mat[prev_row, :]
    except (TypeError, ValueError, RuntimeError):
        return None

    if col_indices is not None:
        proj_mat = np.ascontiguousarray(proj_mat[:, col_indices])

    pts_rs = pts_scaled / rs
    max_d = int(loc_exp.order)
    inv_fact = np.array(
        [1.0 / math.factorial(k) for k in range(max_d + 1)], dtype=np.float64
    )
    pows = [
        np.vstack([pts_rs[ax] ** k * inv_fact[k] for k in range(max_d + 1)])
        for ax in range(dim)
    ]
    monomials = pows[0][full_ids[:, 0]]
    for ax in range(1, dim):
        monomials = monomials * pows[ax][full_ids[:, ax]]
    return np.ascontiguousarray(scale_val * (monomials.T @ proj_mat), dtype=work_dt)


def _node_projection_lebesgue(V_H: np.ndarray, P_H: np.ndarray) -> float:
    """Return the max-norm Lebesgue constant of the nodal projection ``V_H P_H``."""
    return float(np.max(np.sum(np.abs(V_H @ P_H), axis=1)))


def _pts_cache_key(pts_unit: np.ndarray) -> tuple[tuple[int, ...], str, bytes]:
    """Build a deterministic hashable key for a small quadrature-node array."""
    arr = np.ascontiguousarray(pts_unit, dtype=np.float64)
    return arr.shape, arr.dtype.str, arr.tobytes()


@lru_cache(maxsize=64)
def _octant_host_tables(
    dim: int, q: int
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Cached host ``(oct_flat_idx, node_oct_idx, node_par_signs)`` for a ``q^d`` grid."""
    q_h = (q + 1) // 2
    offset = q - q_h
    n_par = 1 << dim
    n_q = q**dim

    oct_grids = np.meshgrid(
        *([np.arange(offset, q, dtype=np.int64)] * dim), indexing="ij"
    )
    oct_flat = np.ascontiguousarray(
        sum(oct_grids[a].ravel() * (q ** (dim - 1 - a)) for a in range(dim)),
        dtype=np.int64,
    )

    full_grids = np.meshgrid(*([np.arange(q, dtype=np.int64)] * dim), indexing="ij")
    node_oct = np.zeros(n_q, dtype=np.int32)
    node_smask = np.zeros(n_q, dtype=np.int32)
    for a in range(dim):
        ia = full_grids[a].ravel()
        mirrored = np.maximum(ia, q - 1 - ia) - offset
        node_oct += (mirrored * (q_h ** (dim - 1 - a))).astype(np.int32)
        node_smask |= np.where(ia < offset, 1 << a, 0).astype(np.int32)

    p_vec = np.arange(n_par, dtype=np.int32)[None, :]
    bits = node_smask[:, None] & p_vec
    pop = (bits & 1) + ((bits >> 1) & 1) + ((bits >> 2) & 1)
    par_signs = np.ascontiguousarray(np.where((pop & 1) == 0, 1.0, -1.0))
    for arr in (oct_flat, node_oct, par_signs):
        arr.setflags(write=False)
    return oct_flat, node_oct, par_signs


def _detect_symmetric_tensor_octant(
    pts_unit: np.ndarray, dim: int
) -> tuple[np.ndarray, np.ndarray, np.ndarray] | None:
    """Return ``(oct_flat, node_oct, par_signs)`` if *pts_unit* is a reflection-symmetric ``q^d`` grid."""
    n_q = int(pts_unit.shape[1])
    q = int(round(n_q ** (1.0 / dim)))
    if q < 2 or q**dim != n_q:
        return None
    oct_flat, node_oct, par_signs = _octant_host_tables(dim, q)
    pts_oct = pts_unit[:, oct_flat]
    for ax in range(dim):
        if not np.allclose(
            pts_unit[ax], par_signs[:, 1 << ax] * pts_oct[ax, node_oct], atol=1e-14, rtol=0.0
        ):
            return None
    return oct_flat, node_oct, par_signs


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
            for d, C_p in cur.items():
                _, _, S_p = _laplacian_parity_blocks(dim, d)[p]
                U_p = S_p @ C_p
                if j > 0:
                    U_p = (-sigma_hat) * U_p
                nrm = float(np.max(np.abs(U_p))) if U_p.size else 0.0
                if nrm > max_nrm:
                    max_nrm = nrm
                d_u = d + 2
                nxt[d_u] = U_p if d_u not in nxt else (nxt[d_u] + U_p)
                u1_p[d_u] = U_p.copy() if d_u not in u1_p else (u1_p[d_u] + U_p)
            cur = nxt
            last_max = max_nrm
            if use_neumann and max_nrm < 1e-16:
                break
        if use_neumann and last_max > 1e-10:
            raise RuntimeError(
                f"Neumann particular solver did not converge for sigma_hat={sigma_hat!r} "
                f"(tail={last_max:.2e}); box size exceeds supported wave-resolution limit."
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
            for d, C_p in u1_by_par_deg[p].items():
                _, _, S_p = _laplacian_parity_blocks(dim, d)[p]
                U2_p = S_p @ C_p
                d_u2 = d + 2
                u2_p = u2_by_par_deg[p]
                u2_p[d_u2] = U2_p if d_u2 not in u2_p else (u2_p[d_u2] + U2_p)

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
            for d, C_p in u_p.items():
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
                c_blocks.append(fac[:, None] * C_p[mask, :])
            if not v_blocks:
                continue
            v_all = np.vstack(v_blocks)  # (n_mon_p, n_eval)
            c_all = np.vstack(c_blocks)  # (n_mon_p, n_src_p)
            sub_eval = v_all.T @ c_all  # (n_eval, n_src_p)
            if sym_oct is not None:
                assert node_oct is not None and par_signs is not None
                p_out = p ^ alpha_par
                mat[:, cols_p] = par_signs[:, p_out : p_out + 1] * sub_eval[node_oct, :]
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
            mat = _eval_monomial_deriv(u2_by_par_deg, _add_deriv_axes(d_alpha, ic, jc))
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
                mat = mat + (-1.0 / mu) * _eval_monomial_deriv(u1_by_par_deg, d_alpha)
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
    """Build exact :math:`O_h`-symmetric particular-solution matrices ``S_up[alpha]``."""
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
    """Laplace wrapper returning ``S_up (n_q, n_src)`` for :math:`(-\\Delta_{\\text{unit}}) u_p = f_m`."""
    return _build_particular_solver_derivatives(
        dim, modes_src, pts_unit, sigma_hat=0.0, deriv_alphas=[(0,) * dim]
    )[(0,) * dim]


def _degree_priority_pivots(
    M_norm: np.ndarray, order: list[int], k: int, tau: float = 0.5
) -> list[int]:
    """Choose *k* pivot rows of *M_norm* by pivoted Gram--Schmidt with degree priority."""
    if not order:
        return []
    cand = np.asarray(order, dtype=np.int64)
    R = np.array(M_norm[cand], dtype=np.result_type(M_norm.dtype, np.float64))
    taken = np.zeros(len(cand), dtype=bool)
    piv: list[int] = []
    for _ in range(k):
        nr = np.linalg.norm(R, axis=1)
        nr[taken] = -1.0
        mx = float(np.max(nr))
        if mx <= 1e-10:
            break
        j = int(np.flatnonzero(nr >= tau * mx)[0])
        taken[j] = True
        piv.append(int(cand[j]))
        v = R[j] / nr[j]
        for _rep in range(2):
            R -= np.outer(R @ v.conj(), v)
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
    np.ndarray, np.ndarray, np.ndarray, tuple[tuple[tuple[int, ...], np.ndarray], ...]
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
    strides = np.array([grid_sz ** (dim - 1 - a) for a in range(dim)], dtype=np.int64)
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
            terms.append(([d2b_cheb if a == diff_ax else b_cheb for a in range(dim)], -1.0))
        if sigma_hat != 0.0:
            terms.append(([b_cheb] * dim, sigma_hat))
    else:
        assert d4b_cheb is not None
        for ax in range(dim):
            terms.append(([d4b_cheb if a == ax else b_cheb for a in range(dim)], 1.0))
        for ax1 in range(dim):
            for ax2 in range(ax1 + 1, dim):
                terms.append(
                    ([d2b_cheb if a in (ax1, ax2) else b_cheb for a in range(dim)], 2.0)
                )
        if sigma_hat != 0.0:
            for diff_ax in range(dim):
                terms.append(
                    ([d2b_cheb if a == diff_ax else b_cheb for a in range(dim)], -sigma_hat)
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
    t_pows = [
        np.vstack([t[ax] ** k for k in range(grid_sz)]) for ax in range(dim)
    ]
    deriv_polys: list[np.ndarray] = []
    p_cur = bub_poly_mat.copy()
    for d_ord in range(max_da_1d + 1):
        deriv_polys.append((2.0**d_ord) * p_cur)
        p_next = np.zeros_like(p_cur)
        if grid_sz > 1:
            p_next[:-1, :] = p_cur[1:, :] * np.arange(1, grid_sz, dtype=np.float64)[:, None]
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
                    u_val = u_val + _eval_bub_lap_batch(_add_deriv_axes(d_alpha, c_i))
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
        M_sub = np.ascontiguousarray(m_valid[np.ix_(p_brows, p_idx)].T)
        k_p = M_sub.shape[1]
        sec_order = sorted(
            range(len(p_idx)),
            key=lambda r: (
                -sum(c * c for c in modes_key[p_idx[r]]),
                -sum(modes_key[p_idx[r]]),
                -max(modes_key[p_idx[r]]),
            ),
        )
        col_sc = np.maximum(np.linalg.norm(M_sub, axis=0), 1e-30)
        piv_local = _degree_priority_pivots(
            M_sub / col_sc[None, :],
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
        B_p = np.linalg.inv(M_sub[piv_local, :])
        m_act_b = M_sub[act_local, :] @ B_p
        r_piv = float(np.max(np.abs(M_sub[piv_local, :] @ B_p - np.eye(k_p))))
        resid = max(resid, r_piv)
        sector_blocks.append((piv_g, act_g, B_p, m_act_b))
        piv_global.extend(piv_g)
        act_global.extend(act_g)
        u_row_order.append(p_brows)

    if resid >= 1e-10:
        raise RuntimeError(
            f"Oblique muted-bubble projector identity check failed (residual {resid:.2e})"
        )

    act_global.sort()
    act_pos = {g: i for i, g in enumerate(act_global)}
    n_act, n_mut = len(act_global), len(piv_global)

    P_mut = np.zeros((n_mut, n_src), dtype=work_dtype)
    R_act = np.zeros((n_src, n_act), dtype=work_dtype)
    R_act[act_global, np.arange(n_act)] = 1.0
    P_act = np.zeros((n_act, n_src), dtype=work_dtype)
    P_act[np.arange(n_act), act_global] = 1.0

    mut_off = 0
    for piv_g, act_g, B_p, m_act_b in sector_blocks:
        k_p = len(piv_g)
        P_mut[mut_off : mut_off + k_p, piv_g] = B_p
        if act_g:
            a_rows = [act_pos[g] for g in act_g]
            P_act[np.ix_(a_rows, piv_g)] = -m_act_b
        mut_off += k_p

    p_act_norm = float(np.max(np.sum(np.abs(P_act), axis=1)))
    if p_act_norm > _MAX_P_ACT_NORM:
        raise RuntimeError(
            "Oblique muted-bubble projector is ill-conditioned "
            f"(||P_act||_inf = {p_act_norm:.2e} > {_MAX_P_ACT_NORM:g})"
        )

    P_act = np.ascontiguousarray(P_act)
    R_act = np.ascontiguousarray(R_act)
    P_mut = np.ascontiguousarray(P_mut)
    row_perm = np.concatenate(u_row_order)
    u_items: list[tuple[tuple[int, ...], np.ndarray]] = []
    for a in alphas_key:
        arr = np.ascontiguousarray(u_valid_by_alpha[a][row_perm].T, dtype=work_dtype)
        arr.setflags(write=False)
        u_items.append((a, arr))
    for arr in (P_act, R_act, P_mut):
        arr.setflags(write=False)
    return P_act, R_act, P_mut, tuple(u_items)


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
    P_act, R_act, P_mut, u_items = _strip_muted_bubbles_basis_cached(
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
        P_act.copy(),
        R_act.copy(),
        P_mut.copy(),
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


@dataclass(frozen=True)
class _OctantButterflyMeta:
    """Lookup tables mapping positive-octant parity values to all ``q^d`` GL nodes."""

    n_par: int
    n_oct: int
    n_q: int
    oct_flat_idx: np.ndarray
    node_oct_idx_host: np.ndarray
    node_par_signs_host: np.ndarray
    node_oct_idx_dev: cla.Array
    node_par_signs_dev: cla.Array


def _build_octant_butterfly_meta(
    queue: cl.CommandQueue, dim: int, q: int, dtype: np.dtype
) -> _OctantButterflyMeta:
    """Build exact even/odd octant folding metadata for both even and odd *q*."""
    oct_flat, node_oct_c, par_signs_f64 = _octant_host_tables(int(dim), int(q))
    n_par = 1 << dim
    n_oct = int(oct_flat.size)
    n_q = int(node_oct_c.size)
    par_signs_dev = cla.to_device(
        queue, np.ascontiguousarray(par_signs_f64, dtype=dtype)
    )
    return _OctantButterflyMeta(
        n_par=n_par,
        n_oct=n_oct,
        n_q=n_q,
        oct_flat_idx=oct_flat.copy(),
        node_oct_idx_host=node_oct_c.copy(),
        node_par_signs_host=par_signs_f64.copy(),
        node_oct_idx_dev=cla.to_device(queue, np.ascontiguousarray(node_oct_c)),
        node_par_signs_dev=par_signs_dev,
    )


def _verify_octant_reconstruction(
    mat_full: np.ndarray,
    m_oct: np.ndarray,
    oct_meta: _OctantButterflyMeta,
    verify_tol: float,
    label: str,
) -> None:
    """Verify exact reconstruction of *mat_full* from its octant parity sectors *m_oct*."""
    if not mat_full.size:
        return
    node_oct = oct_meta.node_oct_idx_host
    par_signs = oct_meta.node_par_signs_host
    n_oct = oct_meta.n_oct
    recon = sum(
        par_signs[:, p : p + 1] * m_oct[p * n_oct + node_oct, :]
        for p in range(oct_meta.n_par)
    )
    scale = max(float(np.max(np.abs(mat_full))), 1.0)
    err = float(np.max(np.abs(recon - mat_full))) / scale
    if err > verify_tol:
        raise RuntimeError(f"{label} (rel err={err:.2e}, tolerance {verify_tol:.2e})")


def _fold_modal_to_octant_matrix(
    mat_full: np.ndarray,
    col_parities: list[int],
    oct_meta: _OctantButterflyMeta,
    *,
    verify_tol: float = 1e-11,
) -> np.ndarray:
    """Pack a modal-to-nodal matrix ``(n_q, n_in)`` into ``(n_par * n_oct, n_in)``."""
    n_q, n_in = mat_full.shape
    n_par, n_oct = oct_meta.n_par, oct_meta.n_oct
    if n_q != oct_meta.n_q or len(col_parities) != n_in:
        raise ValueError(
            "Matrix shape does not match octant metadata or column parities"
        )
    work_dtype = np.complex128 if np.iscomplexobj(mat_full) else np.float64
    M_oct = np.zeros((n_par * n_oct, n_in), dtype=work_dtype)
    oct_rows = mat_full[oct_meta.oct_flat_idx, :]
    par_arr = np.asarray(col_parities, dtype=np.int32)
    for p in range(n_par):
        cols_p = np.flatnonzero(par_arr == p)
        if cols_p.size:
            M_oct[p * n_oct : (p + 1) * n_oct, cols_p] = oct_rows[:, cols_p]
    _verify_octant_reconstruction(
        mat_full,
        M_oct,
        oct_meta,
        verify_tol,
        "Modal-to-nodal matrix violated expected 2^d parity symmetry",
    )
    return M_oct


def _residual_fold_tol(
    residual: np.ndarray,
    minuend: np.ndarray,
    a: np.ndarray,
    b: np.ndarray,
    *,
    base_tol: float = 1e-11,
) -> float:
    """Return the parity tolerance of ``residual = minuend - a @ b`` for
    :func:`_fold_modal_to_octant_matrix`, relative to the residual's scale.

    The fold measures asymmetry relative to ``max(max|matrix|, 1)``, and
    *base_tol* is what it allows a matrix that is evaluated directly. A
    residual is far smaller than the matrices it is the difference of, and it
    inherits their asymmetry: *minuend*'s, which *base_tol* bounds relative to
    *minuend*'s own scale, and the rounding of the product. By the standard
    bound each entry of ``fl(a @ b)`` is within ``gamma * (|a| @ |b|)`` of the
    exact one, with ``gamma = m u / (1 - m u)`` for ``m`` the inner dimension
    plus two (complex products) and ``u`` the unit roundoff. The rows that the
    parity symmetry pairs are rounded independently, depending on the BLAS
    kernel the CPU dispatches to, so their difference can reach twice that.
    """
    if not (residual.size and a.size and b.size):
        return base_tol
    m = a.shape[-1] + 2
    u = float(np.finfo(np.result_type(a.dtype, b.dtype)).eps) / 2
    gamma = m * u / (1.0 - m * u)
    allowed = base_tol * max(float(np.max(np.abs(minuend))), 1.0)
    allowed += 2.0 * gamma * float(np.max(np.abs(a) @ np.abs(b)))
    return max(base_tol, allowed / max(float(np.max(np.abs(residual))), 1.0))


def _fold_general_to_octant_matrix(
    mat_full: np.ndarray,
    oct_meta: _OctantButterflyMeta,
    *,
    verify_tol: float = 1e-11,
) -> np.ndarray:
    """Fold an arbitrary ``(n_q, n_in)`` nodal matrix into positive-octant parity sectors."""
    n_q, n_in = mat_full.shape
    n_par, n_oct = oct_meta.n_par, oct_meta.n_oct
    if n_q != oct_meta.n_q:
        raise ValueError("Matrix row count does not match octant metadata")

    work_dtype = np.complex128 if np.iscomplexobj(mat_full) else np.float64
    m_oct = np.zeros((n_par * n_oct, n_in), dtype=work_dtype)
    node_oct = oct_meta.node_oct_idx_host
    par_signs = oct_meta.node_par_signs_host
    dim = int(round(math.log2(n_par)))

    for oi in range(n_oct):
        orbit_nodes = np.flatnonzero(node_oct == oi)
        if orbit_nodes.size == 0:
            continue
        active_mask = sum(
            (1 << ax) for ax in range(dim) if np.any(par_signs[orbit_nodes, 1 << ax] < 0)
        )
        inv_size = 1.0 / float(orbit_nodes.size)
        for p in range(n_par):
            if (p & ~active_mask) == 0:
                m_oct[p * n_oct + oi, :] = inv_size * (
                    par_signs[orbit_nodes, p] @ mat_full[orbit_nodes, :]
                )
    _verify_octant_reconstruction(
        mat_full,
        m_oct,
        oct_meta,
        verify_tol,
        "General octant parity decomposition failed verification",
    )
    return m_oct


def _fmmlib_expansion_degrees(dim: int, eqn_letter: str, nterms: int) -> np.ndarray:
    """Return per-flattened-coefficient harmonic degree array for Laplace FMMLib."""
    if eqn_letter == "l" and dim == 2:
        return np.arange(nterms + 1, dtype=np.int32)
    if eqn_letter == "l" and dim == 3:
        return np.broadcast_to(
            np.arange(nterms + 1, dtype=np.int32)[None, :],
            (2 * nterms + 1, nterms + 1),
        ).ravel()
    raise ValueError(
        f"Degree scaling only defined for Laplace, got ({dim}, {eqn_letter!r})"
    )


@dataclass(frozen=True)
class _ParitySparseMatrixDev:
    """Compact CSR representation of a structurally sparse parity-blocked matrix."""

    n_out: int
    n_in: int
    n_nnz: int
    mat_vals_dev: cla.Array
    row_starts_dev: cla.Array
    col_idx_dev: cla.Array
    n_par_blocks: int = 0
    n_block_rows: int = 0
    block_mat_t_dev: cla.Array | None = None
    block_col_idx_dev: cla.Array | None = None


def _sparsify_projected_matrix(
    d_mat: np.ndarray,
    v_basis: np.ndarray,
    w_quad: np.ndarray,
    *,
    tol: float = 1e-15,
) -> np.ndarray:
    """Zero entries of *d_mat* whose equilibrated nodal contribution is below *tol*."""
    if d_mat.size == 0 or tol <= 0.0:
        return np.ascontiguousarray(d_mat)
    sw = np.sqrt(w_quad)[:, None]
    row_scales = np.linalg.norm(v_basis * sw, axis=0)
    d_eq = row_scales[:, None] * np.abs(d_mat)
    col_max = np.max(d_eq, axis=0, keepdims=True)
    col_nodal = np.linalg.norm((v_basis @ d_mat) * sw, axis=0, keepdims=True)
    col_thresh = tol * np.minimum(col_max, col_nodal)
    return np.ascontiguousarray(np.where(d_eq > col_thresh, d_mat, 0))


def _pack_parity_matrix(
    queue: cl.CommandQueue,
    mat: np.ndarray,
    *,
    tol: float = 1e-14,
    n_par_blocks: int | None = None,
) -> _ParitySparseMatrixDev:
    """Pack a real or complex parity-blocked matrix into device CSR and optional dense blocks.

    When *tol* is positive, entries are kept whenever ``|mat[i, j]| > tol *
    min(max_k |mat[i, k]|, max_r |mat[r, j]|)`` so rows or columns spanning
    many orders of magnitude across expansion degrees (such as high-order P2M
    multipole moments) are never truncated against larger lower-degree entries.
    """
    n_out, n_in = mat.shape
    if mat.size:
        if tol <= 0.0:
            nz_mask = mat != 0
        else:
            abs_mat = np.abs(mat)
            row_max = np.max(abs_mat, axis=1, keepdims=True)
            col_max = np.max(abs_mat, axis=0, keepdims=True)
            nz_mask = abs_mat > (tol * np.minimum(row_max, col_max))
    else:
        nz_mask = np.zeros((n_out, n_in), dtype=bool)
    nz_r, nz_c = np.nonzero(nz_mask)
    starts = np.empty(n_out + 1, dtype=np.int32)
    starts[0] = 0
    np.cumsum(np.sum(nz_mask, axis=1, dtype=np.int32), out=starts[1:])
    vals_arr = np.ascontiguousarray(mat[nz_r, nz_c], dtype=mat.dtype)
    cols_arr = np.ascontiguousarray(nz_c, dtype=np.int32)

    blk_par, blk_rows = 0, 0
    block_mat_t_dev: cla.Array | None = None
    block_col_idx_dev: cla.Array | None = None
    if (
        n_par_blocks is not None
        and n_par_blocks > 0
        and n_out > 0
        and n_in > 0
        and n_out % n_par_blocks == 0
    ):
        r_per = n_out // n_par_blocks
        if r_per >= 4:
            sector_cols = [
                np.flatnonzero(
                    np.any(nz_mask[s * r_per : (s + 1) * r_per, :], axis=0)
                ).astype(np.int32)
                for s in range(n_par_blocks)
            ]
            k_max = max((int(c.size) for c in sector_cols), default=0)
            if k_max > 0:
                mat_t = np.zeros((n_par_blocks, k_max, r_per), dtype=mat.dtype)
                cidx = np.zeros((n_par_blocks, k_max), dtype=np.int32)
                for s, cols_s in enumerate(sector_cols):
                    if cols_s.size > 0:
                        cidx[s, : cols_s.size] = cols_s
                        sl = slice(s * r_per, (s + 1) * r_per)
                        mat_t[s, : cols_s.size, :] = np.where(
                            nz_mask[sl, cols_s], mat[sl, cols_s], 0
                        ).T
                blk_par, blk_rows = int(n_par_blocks), int(r_per)
                block_mat_t_dev = cla.to_device(queue, np.ascontiguousarray(mat_t))
                block_col_idx_dev = cla.to_device(queue, np.ascontiguousarray(cidx))

    return _ParitySparseMatrixDev(
        n_out=n_out,
        n_in=n_in,
        n_nnz=int(vals_arr.size),
        mat_vals_dev=cla.to_device(queue, vals_arr),
        row_starts_dev=cla.to_device(queue, starts),
        col_idx_dev=cla.to_device(queue, cols_arr),
        n_par_blocks=blk_par,
        n_block_rows=blk_rows,
        block_mat_t_dev=block_mat_t_dev,
        block_col_idx_dev=block_col_idx_dev,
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
    """Encode a hyperoctahedral element ``(perm, refl_mask)`` in :math:`B_d` into 6 bits.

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
    """Extract and verify the 6-bit :math:`B_d` code of canonical node map *fwd_c*."""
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
    """Build :math:`B_d` parity and :math:`S_d` gather maps for active Chebyshev modes.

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
    """Parity-blocked :math:`L^2(w)`-orthonormal :math:`B_d`-equivariant target basis.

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
    """Return the axis-parity bitmask after output axis ``a`` reads input ``pi[a]``."""
    out = 0
    for a, src_a in enumerate(pi):
        if (parity >> src_a) & 1:
            out |= 1 << a
    return out


def build_bd_equivariant_target_basis(
    V_H: np.ndarray,
    w_c_unit: np.ndarray,
    q: int,
    dim: int,
    col_parities: Sequence[int],
    *,
    rank_rtol: float = _PROJECTOR_RANK_RTOL,
    verify_tol: float = 1e-11,
) -> BDEquivariantTargetBasis:
    """Construct an :math:`L^2(w)`-orthonormal :math:`B_d`-equivariant basis of ``span(V_H)``.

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
    pi_fwd = [np.ascontiguousarray(np.transpose(grid_idx, pi).ravel()) for pi in perms]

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

    u_all = np.ascontiguousarray(np.hstack(u_cols)) if u_cols else np.zeros((n_q, 0), dtype=work_dt)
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


__all__ = [
    "BDEquivariantTargetBasis",
    "bd_grid_node_perm",
    "build_bd_equivariant_target_basis",
    "build_bd_source_mode_maps",
    "decode_bd_code",
    "encode_bd_code",
    "infer_bd_code_from_node_perm",
    "select_chebyshev_mode_indices",
]
