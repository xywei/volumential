# SPDX-License-Identifier: MIT
"""Harmonic degree selection, PDE-conforming Taylor bases, and projectors."""

from __future__ import annotations

import math
from collections.abc import Sequence
from typing import Any

import numpy as np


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
    """Return default conforming target degree :math:`p` for
    (*dim*, *q*, *pde_order*).
    """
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
    """Return the node permutations of the *dim* axis reflections of the
    :math:`q^d` grid.
    """
    idx = np.arange(q**dim).reshape((q,) * dim)
    return [np.ascontiguousarray(np.flip(idx, axis=a).ravel()) for a in range(dim)]


def _restrict_rows_to_parity(
    rows: np.ndarray, parity: int, perms: list[np.ndarray]
) -> np.ndarray:
    """Return ``rows @ Pi_parity`` with exact symmetry under every axis
    reflection.
    """
    out = rows
    for ax, perm in enumerate(perms):
        out = (
            0.5 * (out - out[:, perm])
            if ((parity >> ax) & 1)
            else 0.5 * (out + out[:, perm])
        )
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
    V_H: np.ndarray,  # noqa: N803
    w_c_unit: np.ndarray,
    deg_H: int,  # noqa: N803
    q: int,
    dim: int,
    *,
    col_parities: list[int] | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, list[int]]:
    """Compute ``(P_H, Q_orth, P_orth, q_par)`` for the equilibrated range of
    ``V_H``.

    ``P_H`` is the column-equilibrated weighted least-squares left inverse of
    ``V_H``. ``(Q_orth, P_orth)`` is a parity-blocked :math:`L^2(w)`-orthonormal
    basis/projector pair spanning the exact same retained range as ``V_H P_H``,
    with condition number ``1`` and exact reflection symmetry, avoiding the
    catastrophic cancellation of forming ``V_H @ (P_H @ x)`` at high degree.
    """
    n_q, n_tgt_h = V_H.shape
    sw = np.sqrt(w_c_unit)
    v_h_w = V_H * sw[:, None]
    col_norms = np.linalg.norm(v_h_w, axis=0)
    live = col_norms > 1e-300
    if not np.any(live):
        raise ValueError(f"Basis H_{deg_H} vanishes on the {q}^{dim} GL grid")
    col_sc = np.where(live, col_norms, 1.0)
    v_eq = np.where(live[None, :], v_h_w / col_sc[None, :], 0.0)

    perms: list[np.ndarray] | None = None
    v_eq_work = v_eq
    if col_parities is None:
        sectors: list[tuple[int, np.ndarray]] = [(-1, np.arange(n_tgt_h))]
    else:
        if len(col_parities) != n_tgt_h or n_q != q**dim:
            raise ValueError("col_parities does not match V_H or the q^d grid")
        perms = _grid_reflection_perms(q, dim)
        par_arr = np.asarray(col_parities, dtype=np.int64)
        sectors = [
            (int(p), np.flatnonzero(par_arr == p)) for p in np.unique(par_arr)
        ]
        # High-degree monomial harmonic bases (e.g. 2D H_35..H_43 for q >= 18)
        # suffer ~2^(deg_H / 2) * eps floating-point cancellation across
        # reflected nodes. Scale the sanity check with this roundoff bound
        # (still orders of magnitude below an actual parity mismatch O(1))
        # and project each parity sector exactly onto its parity subspace
        # before SVD so downstream bases have machine-zero parity leakage.
        eps_f64 = float(np.finfo(np.float64).eps)
        parity_tol = max(
            1e-12,
            min(
                1e-7,
                16.0
                * eps_f64
                * math.sqrt(float(n_q))
                * (2.0 ** (0.5 * max(int(deg_H), 0))),
            ),
        )
        for ax, perm in enumerate(perms):
            sign_ax = np.where((par_arr >> ax) & 1, -1.0, 1.0)
            mism = np.max(np.abs(v_eq[perm, :] - sign_ax[None, :] * v_eq))
            if mism > parity_tol:
                raise ValueError(
                    f"Basis H_{deg_H} columns do not have the stated parities "
                    f"on the {q}^{dim} grid (mismatch {mism:.2e}, "
                    f"tolerance {parity_tol:.2e})"
                )
        v_eq_work = v_eq.copy()
        for p, cols in sectors:
            if cols.size:
                v_eq_work[:, cols] = _restrict_rows_to_parity(
                    v_eq[:, cols].T, p, perms
                ).T

    svds = [
        (p, cols, *np.linalg.svd(v_eq_work[:, cols], full_matrices=False))
        for p, cols in sectors
        if cols.size
    ]
    s_max = max(float(s_h[0]) for _, _, _, s_h, _ in svds)
    work_dt = np.result_type(v_eq.dtype, np.float64)
    p_h = np.zeros((n_tgt_h, n_q), dtype=work_dt)
    u_cols: list[np.ndarray] = []
    q_par: list[int] = []
    rank = 0
    for p, cols, u_h, s_h, vh_h in svds:
        r_s = int(np.sum(s_h > _PROJECTOR_RANK_RTOL * s_max))
        rank += r_s
        u_p = u_h[:, :r_s]
        if perms is not None and r_s > 0:
            u_p = _restrict_rows_to_parity(u_p.T, p, perms).T
        rows = ((vh_h[:r_s].conj().T / s_h[None, :r_s]) / col_sc[cols][:, None]) @ (
            u_p.conj().T * sw[None, :]
        )
        if perms is not None:
            rows = _restrict_rows_to_parity(rows, p, perms)
        p_h[cols] = rows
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
    q_orth = np.ascontiguousarray(u_all / sw[:, None])
    p_orth = np.ascontiguousarray(u_all.conj().T * sw[None, :])

    err_eq = (
        np.max(
            np.abs(
                (col_sc[:, None] * (p_h @ V_H - np.eye(n_tgt_h))) / col_sc[None, :]
            )
        )
        if rank == n_tgt_h
        else np.inf
    )
    if not err_eq < 1e-11:
        err_eq = np.max(
            np.abs((q_orth @ (p_orth @ V_H) - V_H) * sw[:, None]) / col_sc[None, :]
        )
        if not err_eq < 1e-8:
            raise RuntimeError(f"P_H equilibrated residual too large: {err_eq:.2e}")
    return np.ascontiguousarray(p_h), q_orth, p_orth, q_par


def _build_equilibrated_projector(
    V_H: np.ndarray,  # noqa: N803
    w_c_unit: np.ndarray,
    deg_H: int,  # noqa: N803
    q: int,
    dim: int,
    *,
    col_parities: list[int] | None = None,
) -> np.ndarray:
    """Compute the column-equilibrated weighted least-squares left inverse
    ``P_H`` of ``V_H``.
    """
    p_h, _, _, _ = _build_equilibrated_projector_with_orthonormal(
        V_H, w_c_unit, deg_H, q, dim, col_parities=col_parities
    )
    return p_h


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
    """Evaluate a Sumpy ``LinearPDEConformingVolumeTaylorLocalExpansion`` in
    NumPy.
    """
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


def _node_projection_lebesgue(
    V_H: np.ndarray,  # noqa: N803
    P_H: np.ndarray,  # noqa: N803
) -> float:
    """Return the max-norm Lebesgue constant of the nodal projection ``V_H P_H``."""
    return float(np.max(np.sum(np.abs(V_H @ P_H), axis=1)))
