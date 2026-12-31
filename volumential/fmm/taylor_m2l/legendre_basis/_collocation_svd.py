# SPDX-License-Identifier: MIT
"""Two-shell collocation M2L/M2P/P2L, Legendre SVD operators, and basis policy."""

from __future__ import annotations

import math
from collections.abc import Mapping
from functools import lru_cache
from typing import Any

import numpy as np
from numpy.polynomial.legendre import leggauss

from volumential.fmm.taylor_m2l.basis import (
    ParsedTaylorKernel,
    _check_taylor_dim,
    _quantize_sigma,
)
from volumential.fmm.taylor_m2l.legendre_basis._ops_1d import (
    LegendreBasisSpec,
    _quantize_pde_terms,
    _rotate_pde_terms,
    adjoint_pde_terms,
    is_self_adjoint_pde,
    normalize_pde_terms,
)
from volumential.fmm.taylor_m2l.legendre_basis._pde_basis import (
    _build_legendre_basis_cached,
    _build_legendre_basis_general_cached,
    build_legendre_basis,
    eval_legendre_basis,
)
from volumential.fmm.taylor_m2l.legendre_basis._transforms import (
    _build_legendre_axis_swaps_general_cached,
    build_legendre_axis_swaps,
)
from volumential.fmm.taylor_m2l.operators import (
    SVDOperators,
    select_taylor_m2l_order,
    symbolic_kernel_axis_refl_signs,
)
from volumential.fmm.taylor_m2l.operators._svd import (
    _assemble_svd_operators,
    _collocation_m2l_matrices,
    _collocation_m2p_mat,
    _collocation_p2l_mat,
    _pack_svd_axis_swaps,
    _two_shell_face_nodes,
)


def _volume_gl_pinv_legendre(
    basis: LegendreBasisSpec, q: int
) -> tuple[np.ndarray, np.ndarray]:
    """Build exact orthonormal tensor Gauss--Legendre volume ``(pts, V^+)``."""
    d = basis.dim
    dt = np.complex128 if basis.is_complex else np.float64
    t_gl, w_gl = leggauss(q)
    u_1d, w_1d = 0.5 * t_gl, 0.5 * w_gl
    if d == 1:
        pts, w_all = u_1d[:, None], w_1d
    else:
        grids = np.meshgrid(*([u_1d] * d), indexing="ij")
        w_grids = np.meshgrid(*([w_1d] * d), indexing="ij")
        pts = np.column_stack([g.ravel() for g in grids])
        w_all = np.prod(w_grids, axis=0).ravel()
    v_raw = eval_legendre_basis(basis, pts)
    v_pinv = np.ascontiguousarray(v_raw.conj().T * w_all[None, :], dtype=dt)
    pts = np.ascontiguousarray(pts, dtype=np.float64)
    pts.setflags(write=False)
    v_pinv.setflags(write=False)
    return pts, v_pinv


@lru_cache(maxsize=128)
def _collocation_nodes_and_pinv(
    order: int, pde_order: int, sigma_key: float, dim: int
) -> tuple[np.ndarray, np.ndarray]:
    """Build symmetric collocation ``(pts, V_pinv)`` for built-in Legendre."""
    basis = _build_legendre_basis_cached(order, pde_order, sigma_key, None, dim)
    p, d = int(order), int(dim)
    if d == 1:
        return _volume_gl_pinv_legendre(basis, max(p + 2, 4))
    if pde_order == 0:
        return _volume_gl_pinv_legendre(basis, p + 1)
    if d == 2:
        m_out = max(p + 2, 6)
        m_in = max(p // 2 + 3, 5) if (sigma_key != 0.0 or pde_order == 4) else 0
    else:
        m_out = max((2 * p) // 3 + 3, 6)
        m_in = (
            max(p // 2 + 3, 5)
            if pde_order == 4
            else (max(p // 3 + 3, 4) if sigma_key != 0.0 else 0)
        )
    pts = _two_shell_face_nodes(d, m_out, m_in)
    v_pinv = np.ascontiguousarray(
        np.linalg.pinv(eval_legendre_basis(basis, pts)), dtype=np.float64
    )
    pts.setflags(write=False)
    v_pinv.setflags(write=False)
    return pts, v_pinv


@lru_cache(maxsize=128)
def _collocation_nodes_and_pinv_general(
    order: int,
    pde_order: int,
    sigma_key: float,
    shift_key: tuple[complex, ...] | None,
    pde_terms_key: tuple[tuple[tuple[int, ...], complex], ...] | None,
    dim: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Build symmetric collocation ``(pts, V_pinv)`` for any Legendre basis."""
    if pde_terms_key is None and shift_key is None:
        return _collocation_nodes_and_pinv(order, pde_order, sigma_key, dim)
    basis = (
        _build_legendre_basis_general_cached(order, pde_terms_key, dim)
        if pde_terms_key is not None
        else _build_legendre_basis_cached(
            order, pde_order, sigma_key, shift_key, dim
        )
    )
    p, d = int(order), int(dim)
    if d == 1 or basis.pde_order not in (2, 4):
        return _volume_gl_pinv_legendre(basis, max(p + 1, 2))
    m_out = max(p + 2, 6) if d == 2 else max((2 * p) // 3 + 3, 6)
    m_in = (
        max(p // 2 + 3, 5)
        if (d == 2 or basis.pde_order == 4)
        else max(p // 3 + 3, 4)
    )
    pts = _two_shell_face_nodes(d, m_out, m_in)
    if pts.shape[0] < basis.n_modes:
        return _volume_gl_pinv_legendre(basis, max(p + 1, 2))
    u_svd, s_svd, vh_svd = np.linalg.svd(
        eval_legendre_basis(basis, pts), full_matrices=False
    )
    if s_svd.size < basis.n_modes or float(s_svd[-1]) < 1e-6 * max(
        float(s_svd[0]), 1e-300
    ):
        return _volume_gl_pinv_legendre(basis, max(p + 1, 2))
    dt = np.complex128 if basis.is_complex else np.float64
    v_pinv = np.ascontiguousarray(
        (vh_svd.conj().T / s_svd[None, :]) @ u_svd.conj().T, dtype=dt
    )
    pts.setflags(write=False)
    v_pinv.setflags(write=False)
    return pts, v_pinv


def _collocation_for_basis(
    basis: LegendreBasisSpec,
) -> tuple[np.ndarray, np.ndarray]:
    """Return cached ``(pts, V_pinv)`` for *basis*."""
    return _collocation_nodes_and_pinv_general(
        basis.order,
        basis.pde_order,
        _quantize_sigma(basis.sigma_b),
        basis.shift_vec,
        basis.pde_terms,
        basis.dim,
    )


def _resolve_source_basis(basis: LegendreBasisSpec) -> LegendreBasisSpec:
    """Return the formal-adjoint source basis matching target *basis*."""
    if basis.pde_terms is not None:
        terms_d = dict(basis.pde_terms)
        if not is_self_adjoint_pde(terms_d):
            adj_key = _quantize_pde_terms(adjoint_pde_terms(terms_d), basis.dim)
            return _build_legendre_basis_general_cached(
                basis.order, adj_key, basis.dim
            )
    elif basis.shift_vec is not None:
        return _build_legendre_basis_cached(
            basis.order,
            basis.pde_order,
            _quantize_sigma(basis.sigma_b),
            tuple(-c for c in basis.shift_vec),
            basis.dim,
        )
    return basis


def build_legendre_m2l_matrices(
    parsed: ParsedTaylorKernel,
    basis: LegendreBasisSpec,
    d_arr: np.ndarray,
    *,
    source_basis: LegendreBasisSpec | None = None,
    box_extent: float = 1.0,
) -> np.ndarray:
    """Build exact M2L matrices ``T_all (M, n_tgt, n_src)`` in Legendre basis."""
    if parsed.dim != basis.dim:
        raise ValueError(
            f"parsed.dim={parsed.dim} does not match basis.dim={basis.dim}"
        )
    src = _resolve_source_basis(basis) if source_basis is None else source_basis
    if src.dim != basis.dim:
        raise ValueError(
            f"source_basis.dim={src.dim} does not match basis.dim={basis.dim}"
        )
    pts_t, vp_t = _collocation_for_basis(basis)
    pts_s, vp_s = (pts_t, vp_t) if src is basis else _collocation_for_basis(src)
    return _collocation_m2l_matrices(
        parsed,
        pts_t,
        vp_t,
        pts_s,
        vp_s,
        d_arr,
        box_extent,
        is_complex=(parsed.is_complex or basis.is_complex or src.is_complex),
    )


def eval_legendre_m2p_kernel_mat(
    parsed: ParsedTaylorKernel,
    basis: LegendreBasisSpec,
    w_pts: np.ndarray,
    box_extent: float,
) -> np.ndarray:
    """Build derivative-free M2P matrix ``(N_pts, n_modes)`` in Legendre basis."""
    pts, v_pinv = _collocation_for_basis(basis)
    return _collocation_m2p_mat(
        parsed,
        pts,
        v_pinv,
        w_pts,
        box_extent,
        is_complex=(parsed.is_complex or basis.is_complex),
    )


def eval_legendre_p2l_kernel_mat(
    parsed: ParsedTaylorKernel,
    basis: LegendreBasisSpec,
    w_pts: np.ndarray,
    box_extent: float,
) -> np.ndarray:
    """Build derivative-free P2L matrix ``(n_modes, N_pts)`` in Legendre basis."""
    pts, v_pinv = _collocation_for_basis(basis)
    return _collocation_p2l_mat(
        parsed,
        pts,
        v_pinv,
        w_pts,
        box_extent,
        is_complex=(parsed.is_complex or basis.is_complex),
    )


def _kernel_has_axis_refl_symmetry(parsed: ParsedTaylorKernel) -> bool:
    """Return whether *parsed* has definite even/odd symmetry along every axis."""
    if parsed.is_isotropic or parsed.kind in ("stokeslet", "elasticity"):
        return True
    if parsed.dim == 1:
        return parsed.is_isotropic
    try:
        symbolic_kernel_axis_refl_signs(parsed)
    except ValueError:
        return False
    return True


@lru_cache(maxsize=64)
def _build_legendre_svd_ops_cached(
    order: int,
    parsed: ParsedTaylorKernel,
    tol_key: float,
    box_extent_key: float,
    pde_terms_phys_key: tuple[tuple[tuple[int, ...], complex], ...] | None = None,
) -> SVDOperators:
    """Build and cache ``SVDOperators`` in the orthonormal Legendre basis."""
    d, p = parsed.dim, int(order)
    sigma_b = parsed.sigma_at_extent(box_extent_key)
    if pde_terms_phys_key is not None:
        scaled_0 = normalize_pde_terms(
            dict(pde_terms_phys_key), dim=d, box_extent=box_extent_key
        )
        scaled_k0: tuple[tuple[tuple[int, ...], complex], ...] | None = (
            _quantize_pde_terms(scaled_0, d)
        )
        basis = _build_legendre_basis_general_cached(p, scaled_k0, d)
        adj_k0 = (
            scaled_k0
            if is_self_adjoint_pde(scaled_0)
            else _quantize_pde_terms(adjoint_pde_terms(scaled_0), d)
        )
    else:
        scaled_k0 = adj_k0 = None
        basis = build_legendre_basis(
            p, pde_order=parsed.pde_order, sigma_b=sigma_b, dim=d
        )

    use_full = False
    if pde_terms_phys_key is not None:
        use_full = (
            (not basis.has_full_orthant_parity)
            or (adj_k0 != scaled_k0)
            or (not _kernel_has_axis_refl_symmetry(parsed))
        )
    elif (
        d in (2, 3)
        and not parsed.is_isotropic
        and parsed.kind == "symbolic"
        and not _kernel_has_axis_refl_symmetry(parsed)
    ):
        use_full = True

    def _axis_bases(ax: int) -> tuple[LegendreBasisSpec, LegendreBasisSpec]:
        if scaled_k0 is None:
            return basis, basis
        bt = _build_legendre_basis_general_cached(
            p, _rotate_pde_terms(scaled_k0, ax, d), d
        )
        assert adj_k0 is not None
        bs = (
            bt
            if adj_k0 == scaled_k0
            else _build_legendre_basis_general_cached(
                p, _rotate_pde_terms(adj_k0, ax, d), d
            )
        )
        return bt, bs

    if d in (2, 3):
        if scaled_k0 is not None:
            assert adj_k0 is not None
            wt = _build_legendre_axis_swaps_general_cached(p, scaled_k0, d)
            ws = (
                wt
                if adj_k0 == scaled_k0
                else _build_legendre_axis_swaps_general_cached(p, adj_k0, d)
            )
        else:
            wt = build_legendre_axis_swaps(
                p, pde_order=parsed.pde_order, sigma_b=sigma_b, dim=d
            )
            ws = wt
        swaps = (
            _pack_svd_axis_swaps(3, ws[0], ws[1], wt[0].T, wt[1].T, prefix="leg_svd")
            if d == 3
            else _pack_svd_axis_swaps(
                2, ws[0], None, wt[0].T, None, prefix="leg_svd"
            )
        )
    else:
        swaps = _pack_svd_axis_swaps(1, None, None, None, None, prefix="leg_svd")

    return _assemble_svd_operators(
        basis=basis,
        parsed=parsed,
        tol_key=tol_key,
        box_extent_key=box_extent_key,
        m2l_builder=build_legendre_m2l_matrices,
        swaps_packed=swaps,
        use_full_signed=use_full,
        axis_bases_fn=_axis_bases,
        has_custom_pde=(scaled_k0 is not None),
    )


def build_legendre_svd_operators(
    order: int,
    parsed: ParsedTaylorKernel,
    *,
    tol: float = 1e-9,
    box_extent: float = 1.0,
    pde_terms_phys: Mapping[tuple[int, ...], float | complex] | None = None,
) -> SVDOperators:
    """Return cached ``SVDOperators`` in :class:`LegendreBasisSpec`."""
    terms_key = (
        _quantize_pde_terms(pde_terms_phys, parsed.dim)
        if pde_terms_phys is not None
        else None
    )
    eff_ext = (
        1.0
        if (parsed.is_homogeneous and terms_key is None)
        else float(f"{float(box_extent):.12g}")
    )
    return _build_legendre_svd_ops_cached(
        int(order), parsed, float(f"{float(tol):.6g}"), eff_ext, terms_key
    )


def select_adaptive_orders_by_level(
    nlevels: int,
    root_extent: float,
    *,
    tol: float,
    kind: str = "laplace",
    param: float = 0.0,
    dim: int = 3,
    min_order: int = 4,
    max_order: int = 48,
) -> tuple[int, ...]:
    """Select per-level expansion orders :math:`p(L)` for ``L = 0..nlevels-1``."""
    nlev = int(nlevels)
    if nlev < 1:
        raise ValueError(f"nlevels must be >= 1, got {nlevels!r}")
    d = _check_taylor_dim(dim)
    tol_f = max(float(tol), 1e-13)
    log_eps = max(2.0, -math.log10(tol_f))
    p_lap = select_taylor_m2l_order(tol_f, kind="laplace", param_b=0.0, dim=d)
    orders: list[int] = []
    for lev in range(nlev):
        eff_lev = max(lev, min(2, nlev - 1))
        kb = abs(float(param)) * float(root_extent) * (0.5**eff_lev)
        if kind == "helmholtz" and kb > 0.0:
            kr = 0.5 * math.sqrt(float(d)) * kb
            p_l = p_lap + math.ceil(1.15 * kr + 0.35 * (kr ** (1.0 / 3.0)) * log_eps)
        elif kind == "yukawa" and kb > 0.5:
            p_l = p_lap + min(8, math.ceil(0.35 * kb))
        else:
            p_l = p_lap
        orders.append(max(int(min_order), min(int(max_order), int(p_l))))
    return tuple(orders)


#: Default switch order above which ``basis="auto"`` selects ``"legendre"``.
AUTO_LEGENDRE_ORDER_THRESHOLD: int = 18

#: Default wavenumber threshold above which ``basis="auto"`` selects ``"legendre"``.
AUTO_LEGENDRE_KB_THRESHOLD: float = 3.0


def resolve_basis_kind(
    basis: str,
    *,
    max_order: int,
    max_param_b: float = 0.0,
    tol: float = 1e-9,
    has_adaptive_orders: bool = False,
    has_custom_pde: bool = False,
    pde: Any = None,
    dim: int = 3,
    pde_kwargs: dict[str, Any] | None = None,
) -> str:
    """Resolve ``basis in ('monomial', 'legendre', 'recurrence', 'auto')``."""
    b = str(basis).strip().lower()
    if b in ("monomial", "legendre", "recurrence"):
        return b
    if b != "auto":
        raise ValueError(
            f"unknown basis={basis!r}; expected 'monomial', 'legendre', "
            "'recurrence', or 'auto'"
        )
    if pde is not None and int(dim) in (2, 3):
        from volumential.fmm.pde_recurrence.symmetry import select_pde_basis

        return select_pde_basis(
            pde,
            order=int(max_order),
            dim=int(dim),
            domain="cube",
            **(pde_kwargs or {}),
        )
    if (
        has_custom_pde
        or has_adaptive_orders
        or int(max_order) >= AUTO_LEGENDRE_ORDER_THRESHOLD
        or float(max_param_b) >= AUTO_LEGENDRE_KB_THRESHOLD
        or float(tol) < 1e-10
    ):
        return "legendre"
    return "monomial"
