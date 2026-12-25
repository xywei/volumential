# SPDX-License-Identifier: MIT
"""Wave-14d :math:`L^2(B^d)` PDE-Recurrence Basis & Operators for ``TaylorM2L``.

Bridges :mod:`volumential.fmm.pde_recurrence` into
:class:`~volumential.fmm.taylor_m2l.engine.TaylorM2LFarFieldEngine` so that
``basis="recurrence"`` and ``basis="auto"`` use exact closed-form
:math:`L^2(\\hat{B}^d)` recurrence bases (zero monomials, zero dense Legendre
PDE nullspace SVD) across 2D/3D symmetric scalar PDEs:

- Laplace, Yukawa, Helmholtz, Biharmonic / Polyharmonic, Screened Biharmonic,
- Anisotropic SPD elliptic and convection--diffusion PDEs via exact affine +
  exponential gauge reduction.
"""

from __future__ import annotations

import math
from collections.abc import Mapping
from dataclasses import dataclass
from functools import lru_cache

import numpy as np
from numpy.polynomial.legendre import leggauss
from scipy.special import spherical_jn

from volumential.fmm.pde_recurrence import (
    PDESymmetryResult,
    detect_pde_symmetry,
    eval_pde_recurrence_basis,
)
from volumential.fmm.taylor_m2l.basis import (
    ParsedTaylorKernel,
    _check_taylor_dim,
    eval_kernel_direct,
    pack_sparse_block_verified,
)
from volumential.fmm.taylor_m2l.legendre_basis import (
    LegendreBesselExpOperators,
    _compress_cone_pair_svd_unblocked,
    _kernel_has_axis_refl_symmetry,
    _pack_bessel_t2e_e2t_tables,
    _quantize_pde_terms,
    _rotate_parsed_kernel_for_axis,
    _rotate_pde_terms,
    adjoint_pde_terms,
    build_legendre_basis,
    eval_legendre_basis,
    is_self_adjoint_pde,
    legendre_exp_moments_1d,
    normalize_pde_terms,
    pde_order_from_terms,
)
from volumential.fmm.taylor_m2l.operators import (
    SVDConePairOps,
    SVDOperators,
    _canonical_quadrant_offsets,
    _compress_cone_pair_svd,
    build_taylor_quadrature,
    canonical_list2_cone_tables,
    symbolic_kernel_axis_refl_signs,
)


@dataclass(frozen=True)
class RecurrenceBasisSpec:
    """Closed-form :math:`L^2(\\hat{B}^d)` PDE-recurrence basis specification
    on the dimensionless reference box :math:`[-\\tfrac{1}{2}, \\tfrac{1}{2}]^d`.
    """

    order: int
    dim: int
    pde_order: int
    box_extent: float
    radius: float
    symmetry: PDESymmetryResult
    parities: np.ndarray
    has_full_orthant_parity: bool
    degrees: np.ndarray
    b_norms: np.ndarray
    pde_terms: tuple[tuple[tuple[int, ...], complex], ...] | None = None
    pde_kind: str | None = None
    param_b: float = 0.0
    basis_kind: str = "recurrence"
    is_so3: bool = False
    is_complex: bool = False

    @property
    def n_modes(self) -> int:
        """Total number of PDE-conforming recurrence basis modes."""
        return int(self.parities.size)


def _quantize_float(val: float) -> float:
    """Quantize a floating parameter for deterministic LRU caching."""
    v = float(val)
    if abs(v) < 1e-14:
        return 0.0
    return float(f"{v:.12g}")


def _detect_recurrence_parities(
    order: int,
    dim: int,
    sym: PDESymmetryResult,
    radius: float,
) -> tuple[np.ndarray, bool]:
    """Detect exact :math:`B_d` axis-reflection parities for recurrence modes."""
    rng = np.random.default_rng(20261225)
    probe = rng.uniform(0.11, 0.37, size=(12, dim))
    v0 = eval_pde_recurrence_basis(probe, order, sym, radius=radius)
    assert isinstance(v0, np.ndarray)
    n_modes = int(v0.shape[1])
    norms = np.linalg.norm(v0, axis=0)
    safe_norms = np.maximum(norms, 1e-300)

    parities = np.zeros(n_modes, dtype=np.int32)
    full_parity = True
    tol = 1e-9
    for ax in range(dim):
        p_refl = probe.copy()
        p_refl[:, ax] = -p_refl[:, ax]
        vr = eval_pde_recurrence_basis(p_refl, order, sym, radius=radius)
        assert isinstance(vr, np.ndarray)
        err_even = np.linalg.norm(vr - v0, axis=0) / safe_norms
        err_odd = np.linalg.norm(vr + v0, axis=0) / safe_norms
        is_even = err_even <= tol
        is_odd = err_odd <= tol
        if not bool(np.all(is_even | is_odd)):
            full_parity = False
        parities |= np.where(is_odd, 1 << ax, 0).astype(np.int32)
    return np.ascontiguousarray(parities, dtype=np.int32), full_parity


def _build_scaled_symmetry(
    *,
    dim: int,
    box_extent: float,
    pde_kind: str | None,
    param_b: float,
    pde_terms_scaled: tuple[tuple[tuple[int, ...], complex], ...] | None,
) -> tuple[PDESymmetryResult, int]:
    """Build box-scaled :class:`PDESymmetryResult` and integer PDE order."""
    if pde_terms_scaled is not None:
        terms_d = dict(pde_terms_scaled)
        sym = detect_pde_symmetry(terms_d, dim=dim)
        pde_ord = pde_order_from_terms(terms_d)
        return sym, pde_ord

    kind = str(pde_kind or "laplace").strip().lower()
    if kind == "laplace":
        return detect_pde_symmetry("laplace", dim=dim), 2
    if kind == "yukawa":
        if abs(param_b) <= 1e-14:
            return detect_pde_symmetry("laplace", dim=dim), 2
        return detect_pde_symmetry("yukawa", dim=dim, kappa=abs(param_b)), 2
    if kind == "helmholtz":
        if abs(param_b) <= 1e-14:
            return detect_pde_symmetry("laplace", dim=dim), 2
        return detect_pde_symmetry("helmholtz", dim=dim, k=abs(param_b)), 2
    if kind == "biharmonic":
        return detect_pde_symmetry("biharmonic", dim=dim), 4
    if kind in ("modified_biharmonic", "screened_biharmonic"):
        if abs(param_b) <= 1e-14:
            return detect_pde_symmetry("biharmonic", dim=dim), 4
        return (
            detect_pde_symmetry("screened_biharmonic", dim=dim, kappa=abs(param_b)),
            4,
        )
    raise ValueError(
        f"Unsupported recurrence pde_kind={pde_kind!r} (box_extent={box_extent})"
    )


@lru_cache(maxsize=256)
def _build_recurrence_basis_cached(
    order: int,
    dim: int,
    pde_kind: str | None,
    param_b_key: float,
    pde_terms_scaled: tuple[tuple[tuple[int, ...], complex], ...] | None,
    box_extent_key: float,
) -> RecurrenceBasisSpec:
    """Build and cache a :class:`RecurrenceBasisSpec`."""
    d = _check_taylor_dim(dim)
    if d not in (2, 3):
        raise ValueError(f"RecurrenceBasisSpec requires dim in (2, 3), got {d}")
    p = int(order)
    if p < 1:
        raise ValueError(f"order must be >= 1, got {order!r}")
    sym, pde_ord = _build_scaled_symmetry(
        dim=d,
        box_extent=box_extent_key,
        pde_kind=pde_kind,
        param_b=param_b_key,
        pde_terms_scaled=pde_terms_scaled,
    )
    if not sym.has_recurrence:
        raise ValueError(
            f"PDE does not admit an L2(B^d) recurrence basis: {sym.reason}"
        )
    radius = 0.5 * math.sqrt(float(d))
    parities, full_parity = _detect_recurrence_parities(p, d, sym, radius)
    n_modes = int(parities.size)
    degrees = np.full(n_modes, p, dtype=np.int32)
    b_norms = np.ones(n_modes, dtype=np.float64)
    for arr in (parities, degrees, b_norms):
        arr.setflags(write=False)
    return RecurrenceBasisSpec(
        order=p,
        dim=d,
        pde_order=pde_ord,
        box_extent=box_extent_key,
        radius=radius,
        symmetry=sym,
        parities=parities,
        has_full_orthant_parity=full_parity,
        degrees=degrees,
        b_norms=b_norms,
        pde_terms=pde_terms_scaled,
        pde_kind=pde_kind,
        param_b=param_b_key,
    )


def build_recurrence_basis(
    order: int,
    *,
    pde_kind: str | None = None,
    param_b: float = 0.0,
    pde_terms: Mapping[tuple[int, ...], float | complex] | None = None,
    box_extent: float = 1.0,
    dim: int = 3,
) -> RecurrenceBasisSpec:
    """Build a cached :class:`RecurrenceBasisSpec` on :math:`[-1/2, 1/2]^d`."""
    d = _check_taylor_dim(dim)
    b_ext = float(box_extent)
    if pde_terms is not None:
        scaled = normalize_pde_terms(pde_terms, dim=d, box_extent=b_ext)
        scaled_key = _quantize_pde_terms(scaled, d)
        return _build_recurrence_basis_cached(
            int(order), d, None, 0.0, scaled_key, _quantize_float(b_ext)
        )
    return _build_recurrence_basis_cached(
        int(order),
        d,
        str(pde_kind or "laplace").strip().lower(),
        _quantize_float(param_b),
        None,
        _quantize_float(b_ext),
    )


def eval_recurrence_basis(
    basis: RecurrenceBasisSpec,
    x: np.ndarray,
    y: np.ndarray | None = None,
    z: np.ndarray | None = None,
) -> np.ndarray:
    """Evaluate :class:`RecurrenceBasisSpec` at box coordinates in
    :math:`[-\\tfrac{1}{2}, \\tfrac{1}{2}]^d`.
    """
    d = basis.dim
    if d == 2:
        if y is None:
            pts = np.asarray(x, dtype=np.float64)
            if pts.ndim != 2 or pts.shape[1] != 2:
                raise ValueError(
                    "2D eval_recurrence_basis requires (x, y) or (N, 2)"
                )
        else:
            pts = np.column_stack(
                (
                    np.asarray(x, dtype=np.float64).ravel(),
                    np.asarray(y, dtype=np.float64).ravel(),
                )
            )
    elif y is None or z is None:
        pts = np.asarray(x, dtype=np.float64)
        if pts.ndim != 2 or pts.shape[1] != 3:
            raise ValueError("3D eval_recurrence_basis requires (x, y, z) or (N, 3)")
    else:
        pts = np.column_stack(
            (
                np.asarray(x, dtype=np.float64).ravel(),
                np.asarray(y, dtype=np.float64).ravel(),
                np.asarray(z, dtype=np.float64).ravel(),
            )
        )
    vals = eval_pde_recurrence_basis(
        pts, basis.order, basis.symmetry, radius=basis.radius
    )
    assert isinstance(vals, np.ndarray)
    return np.ascontiguousarray(vals, dtype=np.float64)


@lru_cache(maxsize=16)
def _collocation_for_recurrence_cached(
    order: int,
    dim: int,
    pde_kind: str | None,
    param_b_key: float,
    pde_terms_scaled: tuple[tuple[tuple[int, ...], complex], ...] | None,
    box_extent_key: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Build cached 2-shell symmetric collocation ``(pts, V_pinv)``."""
    basis = _build_recurrence_basis_cached(
        order, dim, pde_kind, param_b_key, pde_terms_scaled, box_extent_key
    )
    p = basis.order
    d = basis.dim

    def _volume_gl_pinv() -> tuple[np.ndarray, np.ndarray]:
        q = max(p + 2, 4)
        t_gl, _ = leggauss(q)
        u_1d = 0.5 * t_gl
        grids = np.meshgrid(*([u_1d] * d), indexing="ij")
        pts_v = np.ascontiguousarray(
            np.column_stack([g.ravel() for g in grids]), dtype=np.float64
        )
        v_raw = eval_recurrence_basis(basis, pts_v)
        v_pinv_v = np.ascontiguousarray(np.linalg.pinv(v_raw), dtype=np.float64)
        pts_v.setflags(write=False)
        v_pinv_v.setflags(write=False)
        return pts_v, v_pinv_v

    if basis.pde_order not in (2, 4):
        return _volume_gl_pinv()

    pts_list: list[np.ndarray] = []
    if d == 2:
        m_out = max(p + 3, 6)
        m_in = max(p // 2 + 3, 5)
        for m_s, rad in ((m_out, 0.5), (m_in, 0.31)):
            t_gl, _ = leggauss(m_s)
            u_s = rad * t_gl
            for sgn in (-rad, rad):
                pts_list.append(np.column_stack([np.full(m_s, sgn), u_s]))
                pts_list.append(np.column_stack([u_s, np.full(m_s, sgn)]))
    else:
        m_out = max((2 * p) // 3 + 3, 6)
        m_in = max(p // 2 + 3, 5) if basis.pde_order == 4 else max(p // 3 + 3, 4)
        for m_s, rad in ((m_out, 0.5), (m_in, 0.31)):
            t_gl, _ = leggauss(m_s)
            u_s = rad * t_gl
            g1, g2 = np.meshgrid(u_s, u_s, indexing="ij")
            g1_f, g2_f = g1.ravel(), g2.ravel()
            for ax in range(3):
                for sgn in (-rad, rad):
                    arr = np.empty((g1_f.size, 3), dtype=np.float64)
                    if ax == 0:
                        arr[:, 0], arr[:, 1], arr[:, 2] = sgn, g1_f, g2_f
                    elif ax == 1:
                        arr[:, 0], arr[:, 1], arr[:, 2] = g1_f, sgn, g2_f
                    else:
                        arr[:, 0], arr[:, 1], arr[:, 2] = g1_f, g2_f, sgn
                    pts_list.append(arr)

    pts = np.ascontiguousarray(np.vstack(pts_list), dtype=np.float64)
    if pts.shape[0] < basis.n_modes:
        return _volume_gl_pinv()
    v_mat = eval_recurrence_basis(basis, pts)
    u_svd, s_svd, vh_svd = np.linalg.svd(v_mat, full_matrices=False)
    if s_svd.size < basis.n_modes or float(s_svd[-1]) < 1e-10 * max(
        float(s_svd[0]), 1e-300
    ):
        return _volume_gl_pinv()
    v_pinv = np.ascontiguousarray(
        (vh_svd.T / s_svd[None, :]) @ u_svd.T, dtype=np.float64
    )
    pts.setflags(write=False)
    v_pinv.setflags(write=False)
    return pts, v_pinv


def _collocation_for_recurrence(
    basis: RecurrenceBasisSpec,
) -> tuple[np.ndarray, np.ndarray]:
    """Return cached ``(pts, V_pinv)`` for *basis*."""
    return _collocation_for_recurrence_cached(
        basis.order,
        basis.dim,
        basis.pde_kind,
        _quantize_float(basis.param_b),
        basis.pde_terms,
        _quantize_float(basis.box_extent),
    )


def build_recurrence_octant_m2m(
    basis_parent: RecurrenceBasisSpec,
    basis_child: RecurrenceBasisSpec,
) -> np.ndarray:
    """Build exact canonical ``(+,...,+)`` orthant M2M matrix ``(n_par, n_ch)``
    in the :class:`RecurrenceBasisSpec`.
    """
    pts_c, v_pinv_c = _collocation_for_recurrence(basis_child)
    pts_p = 0.5 * pts_c + 0.25
    v_par = eval_recurrence_basis(basis_parent, pts_p)
    # V_par (N, n_par) = V_child (N, n_ch) @ T_m2m.T => T_m2m = (V_pinv_c @ V_par).T
    return np.ascontiguousarray((v_pinv_c @ v_par).T, dtype=np.float64)


def build_recurrence_all_orthant_m2m(
    basis_parent: RecurrenceBasisSpec,
    basis_child: RecurrenceBasisSpec,
) -> np.ndarray:
    """Build explicit per-orthant M2M matrices ``(2^d, n_par, n_ch)`` for
    anisotropic or convection--diffusion recurrence bases.
    """
    d = basis_child.dim
    n_orth = 1 << d
    pts_c, v_pinv_c = _collocation_for_recurrence(basis_child)
    out = np.empty(
        (n_orth, basis_parent.n_modes, basis_child.n_modes), dtype=np.float64
    )
    for oct_id in range(n_orth):
        # FMM octant-bit convention: bit ``ax`` is 0 for +1/4 and 1 for -1/4.
        shift = np.array(
            [-0.25 if ((oct_id >> ax) & 1) else 0.25 for ax in range(d)],
            dtype=np.float64,
        )
        v_par = eval_recurrence_basis(basis_parent, 0.5 * pts_c + shift[None, :])
        out[oct_id] = (v_pinv_c @ v_par).T
    return np.ascontiguousarray(out, dtype=np.float64)


def build_recurrence_axis_swaps(
    basis: RecurrenceBasisSpec,
) -> tuple[np.ndarray, ...]:
    """Build exact cyclic axis-swap matrices for *basis*.

    Returns ``(W_y2x, W_x2y)`` in 2D and ``(W_z2y, W_z2x, W_y2z, W_x2z)`` in
    3D satisfying :math:`B_{\\text{rot}}(\\text{rot}(\\mathbf{u})) =
    W_{\\text{fwd}}\\, B_0(\\mathbf{u})` and backward local swap
    :math:`W_{\\text{bwd}} = W_{\\text{fwd}}^T`.
    """
    d = basis.dim
    pts, v_pinv = _collocation_for_recurrence(basis)

    def _rot_basis(ax: int) -> RecurrenceBasisSpec:
        if basis.pde_terms is None:
            return basis
        rot_terms = _rotate_pde_terms(basis.pde_terms, ax, d)
        return _build_recurrence_basis_cached(
            basis.order, d, None, 0.0, rot_terms, _quantize_float(basis.box_extent)
        )

    if d == 2:
        bas1 = _rot_basis(1)
        v_rot = eval_recurrence_basis(bas1, pts[:, [1, 0]])
        w_y2x = np.ascontiguousarray((v_pinv @ v_rot).T, dtype=np.float64)
        w_x2y = np.ascontiguousarray(w_y2x.T, dtype=np.float64)
        return (w_y2x, w_x2y)

    bas1 = _rot_basis(1)
    bas2 = _rot_basis(2)
    v_z2y = eval_recurrence_basis(bas1, pts[:, [2, 0, 1]])
    v_z2x = eval_recurrence_basis(bas2, pts[:, [1, 2, 0]])
    w_z2y = np.ascontiguousarray((v_pinv @ v_z2y).T, dtype=np.float64)
    w_z2x = np.ascontiguousarray((v_pinv @ v_z2x).T, dtype=np.float64)
    w_y2z = np.ascontiguousarray(w_z2y.T, dtype=np.float64)
    w_x2z = np.ascontiguousarray(w_z2x.T, dtype=np.float64)
    return (w_z2y, w_z2x, w_y2z, w_x2z)


def _resolve_recurrence_source_basis(
    basis: RecurrenceBasisSpec,
) -> RecurrenceBasisSpec:
    """Return formal-adjoint source basis matching target *basis*."""
    if basis.pde_terms is not None:
        terms_d = dict(basis.pde_terms)
        if not is_self_adjoint_pde(terms_d):
            adj_key = _quantize_pde_terms(adjoint_pde_terms(terms_d), basis.dim)
            return _build_recurrence_basis_cached(
                basis.order,
                basis.dim,
                None,
                0.0,
                adj_key,
                _quantize_float(basis.box_extent),
            )
    return basis


def build_recurrence_m2l_matrices(
    parsed: ParsedTaylorKernel,
    basis: RecurrenceBasisSpec,
    d_arr: np.ndarray,
    *,
    source_basis: RecurrenceBasisSpec | None = None,
    box_extent: float = 1.0,
) -> np.ndarray:
    """Build exact M2L matrices ``T_all (M, n_tgt, n_src)`` via 2-shell
    collocation in :class:`RecurrenceBasisSpec`.
    """
    src_basis = (
        _resolve_recurrence_source_basis(basis)
        if source_basis is None
        else source_basis
    )
    d_f64 = np.ascontiguousarray(d_arr, dtype=np.float64)
    m_offs = int(d_f64.shape[0])
    pts_t, v_pinv_t = _collocation_for_recurrence(basis)
    if src_basis is basis:
        pts_s, v_pinv_s = pts_t, v_pinv_t
    else:
        pts_s, v_pinv_s = _collocation_for_recurrence(src_basis)
    dt = np.complex128 if parsed.is_complex else np.float64
    t_all = np.empty((m_offs, basis.n_modes, src_basis.n_modes), dtype=dt)
    b_ext = float(box_extent)
    delta_pts = pts_t[:, None, :] - pts_s[None, :, :]
    v_pinv_s_t = v_pinv_s.T
    for m_i in range(m_offs):
        disp = b_ext * (d_f64[m_i][None, None, :] + delta_pts)
        g_mat = np.asarray(eval_kernel_direct(parsed, disp), dtype=dt)
        t_all[m_i] = (v_pinv_t @ g_mat) @ v_pinv_s_t
    return np.ascontiguousarray(t_all)


def eval_recurrence_m2p_kernel_mat(
    parsed: ParsedTaylorKernel,
    basis: RecurrenceBasisSpec,
    w_pts: np.ndarray,
    box_extent: float,
) -> np.ndarray:
    """Build M2P matrix ``(N_pts, n_modes)`` from :class:`RecurrenceBasisSpec`
    multipoles to target displacements *w_pts* (dimensionless box units).
    """
    pts, v_pinv = _collocation_for_recurrence(basis)
    w_f64 = np.ascontiguousarray(w_pts, dtype=np.float64)
    disp = float(box_extent) * (w_f64[:, None, :] - pts[None, :, :])
    dt = np.complex128 if parsed.is_complex else np.float64
    g_mat = np.asarray(eval_kernel_direct(parsed, disp), dtype=dt)
    return np.ascontiguousarray(g_mat @ v_pinv.T)


def eval_recurrence_p2l_kernel_mat(
    parsed: ParsedTaylorKernel,
    basis: RecurrenceBasisSpec,
    w_pts: np.ndarray,
    box_extent: float,
) -> np.ndarray:
    """Build P2L matrix ``(n_modes, N_pts)`` from source displacements *w_pts*
    to :class:`RecurrenceBasisSpec` local expansions.
    """
    pts, v_pinv = _collocation_for_recurrence(basis)
    w_f64 = np.ascontiguousarray(w_pts, dtype=np.float64)
    disp = float(box_extent) * (pts[:, None, :] - w_f64[None, :, :])
    dt = np.complex128 if parsed.is_complex else np.float64
    g_mat = np.asarray(eval_kernel_direct(parsed, disp), dtype=dt)
    return np.ascontiguousarray(v_pinv @ g_mat)


@lru_cache(maxsize=64)
def _build_recurrence_bessel_exp_ops_cached(
    order: int,
    kind: str,
    tol_key: float,
    box_extent_key: float,
    param_key: float,
    dim: int = 2,
) -> LegendreBesselExpOperators:
    """Build 2D Bessel exponential M2L operators directly in
    :class:`RecurrenceBasisSpec` (exact change-of-basis from 2D Legendre).
    """
    if dim != 2:
        raise ValueError(
            "Recurrence Bessel exponential M2L is for dim=2 "
            f"(3D uses SO3); got {dim}"
        )
    p = int(order)
    pde_order = 4 if kind == "biharmonic" else 2
    kb = param_key * box_extent_key if kind == "yukawa" else 0.0
    sigma_b = kb * kb if kind == "yukawa" else 0.0

    bas_rec = build_recurrence_basis(
        p, pde_kind=kind, param_b=kb, box_extent=box_extent_key, dim=2
    )
    bas_leg = build_legendre_basis(p, pde_order=pde_order, sigma_b=sigma_b, dim=2)
    rule = build_taylor_quadrature(tol_key, kind=kind, kappa_b=kb, dim=2)
    pts_r, v_pinv_r = _collocation_for_recurrence(bas_rec)
    v_leg = eval_legendre_basis(bas_leg, pts_r)
    # B_leg(u)^T a_leg = B_rec(u)^T (V_pinv_r @ V_leg) a_leg
    t_leg_to_rec = np.ascontiguousarray(v_pinv_r @ v_leg, dtype=np.float64)

    n_lam = rule.n_lam
    n_modes = bas_rec.n_modes
    n_m = 3
    n_ch_p = 2 * n_m
    n_gamma = pde_order

    ids_arr = np.asarray(bas_leg.full_ids, dtype=np.int32)
    n_vec = np.arange(p + 1, dtype=np.int32)
    s2 = np.sqrt(2.0 * n_vec.astype(np.float64) + 1.0)
    a_sign = np.where(
        (n_vec & 1) == 0,
        np.where(((n_vec >> 1) & 1) == 0, 1.0, -1.0),
        np.where((((n_vec - 1) >> 1) & 1) == 0, -1.0, 1.0),
    )
    full_a = ids_arr[:, 0]
    full_g = ids_arr[:, 1]
    r0_rec = np.zeros((n_lam, n_ch_p, n_modes), dtype=np.float64)
    even_x = (bas_rec.parities & 1) == 0
    for j in range(n_lam):
        lj = float(rule.lam[j])
        sj = float(rule.s_decay[j])
        ja = (
            s2 * np.asarray(spherical_jn(n_vec, 0.5 * lj), dtype=np.float64) * a_sign
        )
        ig, _ = legendre_exp_moments_1d(p, sj)
        vec_full = ja[full_a] * ig[full_g]
        proj_leg = vec_full @ bas_leg.q_mat
        proj_rec = t_leg_to_rec @ proj_leg
        r0_rec[j, 0, even_x] = proj_rec[even_x]
        r0_rec[j, 1, ~even_x] = proj_rec[~even_x]

    mode_pz = ((bas_rec.parities >> 1) & 1).astype(np.int32)
    mode_channels = [
        [0 if (int(bas_rec.parities[mu]) & 1) == 0 else 1] for mu in range(n_modes)
    ]
    (
        w_ev0,
        w_od0,
        w_ev1,
        w_od1,
        idx_ev,
        idx_od,
        e2t_w0,
        e2t_w1,
        e2t_ch,
        e2t_pz_sgn,
    ) = _pack_bessel_t2e_e2t_tables(
        r0_rec, None, mode_pz, mode_channels, n_ch_p, n_modes
    )
    w_y2x, w_x2y = build_recurrence_axis_swaps(bas_rec)
    s_y2x_v, s_y2x_c = pack_sparse_block_verified(
        w_y2x,
        tol=1e-14,
        mode="relative",
        allow_dropped_columns=False,
        name="rec_pre_ax1",
    )
    s_x2y_v, s_x2y_c = pack_sparse_block_verified(
        w_x2y,
        tol=1e-14,
        mode="relative",
        allow_dropped_columns=False,
        name="rec_post_ax1",
    )
    for arr in (
        w_ev0,
        w_od0,
        idx_ev,
        idx_od,
        e2t_w0,
        e2t_ch,
        e2t_pz_sgn,
        s_y2x_v,
        s_y2x_c,
        s_x2y_v,
        s_x2y_c,
    ):
        arr.setflags(write=False)

    global_scale = 1.0 / (2.0 * math.pi)
    monopole_const = (
        rule.bih_const_c - math.log(float(box_extent_key))
        if kind == "laplace"
        else 0.0
    )
    val0 = float(eval_recurrence_basis(bas_rec, np.zeros((1, 2)))[0, 0])
    monopole_b_norm = 1.0 / max(abs(val0), 1e-300)

    return LegendreBesselExpOperators(
        basis=bas_rec,  # type: ignore[arg-type]
        rule=rule,
        n_gamma=n_gamma,
        n_m=n_m,
        use_lz_decoupling=False,
        w_ev0=w_ev0,
        w_od0=w_od0,
        w_ev1=w_ev1,
        w_od1=w_od1,
        idx_ev=idx_ev,
        idx_od=idx_od,
        e2t_w0=e2t_w0,
        e2t_w1=e2t_w1,
        e2t_ch=e2t_ch,
        e2t_pz_sgn=e2t_pz_sgn,
        pre_val_by_axis=(None, s_y2x_v),
        pre_col_by_axis=(None, s_y2x_c),
        post_val_by_axis=(None, s_x2y_v),
        post_col_by_axis=(None, s_x2y_c),
        global_scale=global_scale,
        monopole_b_norm=monopole_b_norm,
        monopole_const=float(monopole_const),
        dim=2,
    )


def build_recurrence_bessel_exp_operators(
    order: int,
    *,
    kind: str = "laplace",
    tol: float = 1e-9,
    box_extent: float = 1.0,
    param: float = 0.0,
    dim: int = 2,
) -> LegendreBesselExpOperators:
    """Return cached 2D Bessel exponential M2L operators in
    :class:`RecurrenceBasisSpec`.
    """
    return _build_recurrence_bessel_exp_ops_cached(
        int(order),
        str(kind).strip().lower(),
        float(f"{float(tol):.6g}"),
        float(f"{float(box_extent):.12g}"),
        float(f"{float(param):.12g}"),
        int(dim),
    )


@lru_cache(maxsize=8)
def _build_recurrence_svd_ops_cached(
    order: int,
    parsed: ParsedTaylorKernel,
    tol_key: float,
    box_extent_key: float,
    pde_terms_phys_key: tuple[tuple[tuple[int, ...], complex], ...] | None = None,
) -> SVDOperators:
    """Build and cache :class:`SVDOperators` in :class:`RecurrenceBasisSpec`."""
    d = parsed.dim
    p = int(order)
    if pde_terms_phys_key is not None:
        scaled_0 = normalize_pde_terms(
            dict(pde_terms_phys_key), dim=d, box_extent=box_extent_key
        )
        scaled_key_0: tuple[tuple[tuple[int, ...], complex], ...] | None = (
            _quantize_pde_terms(scaled_0, d)
        )
        basis = _build_recurrence_basis_cached(
            p, d, None, 0.0, scaled_key_0, _quantize_float(box_extent_key)
        )
        if not is_self_adjoint_pde(scaled_0):
            adj_key_0: tuple[tuple[tuple[int, ...], complex], ...] | None = (
                _quantize_pde_terms(adjoint_pde_terms(scaled_0), d)
            )
        else:
            adj_key_0 = scaled_key_0
    else:
        scaled_key_0 = None
        adj_key_0 = None
        basis = build_recurrence_basis(
            p,
            pde_kind=parsed.kind,
            param_b=parsed.param_at_extent(box_extent_key),
            box_extent=box_extent_key,
            dim=d,
        )

    use_full_signed = False
    if pde_terms_phys_key is not None:
        use_full_signed = (
            (not basis.has_full_orthant_parity)
            or (adj_key_0 != scaled_key_0)
            or (not _kernel_has_axis_refl_symmetry(parsed))
        )
    elif (
        not parsed.is_isotropic
        and parsed.kind == "symbolic"
        and d in (2, 3)
        and not _kernel_has_axis_refl_symmetry(parsed)
    ):
        use_full_signed = True

    q_offs = _canonical_quadrant_offsets(d)
    if use_full_signed:
        cone_offs, _, _ = canonical_list2_cone_tables(d)
        cps_full: list[SVDConePairOps] = []
        for ax in range(d):
            pk_ax = _rotate_parsed_kernel_for_axis(parsed, ax)
            if scaled_key_0 is not None:
                bas_tgt_ax = _build_recurrence_basis_cached(
                    p,
                    d,
                    None,
                    0.0,
                    _rotate_pde_terms(scaled_key_0, ax, d),
                    _quantize_float(box_extent_key),
                )
                assert adj_key_0 is not None
                bas_src_ax = (
                    bas_tgt_ax
                    if adj_key_0 == scaled_key_0
                    else _build_recurrence_basis_cached(
                        p,
                        d,
                        None,
                        0.0,
                        _rotate_pde_terms(adj_key_0, ax, d),
                        _quantize_float(box_extent_key),
                    )
                )
            else:
                bas_tgt_ax = basis
                bas_src_ax = basis
            offs_pos = cone_offs[2 * ax].astype(np.float64)
            offs_neg = cone_offs[2 * ax + 1].astype(np.float64).copy()
            offs_neg[:, -1] *= -1.0
            all_offs = np.ascontiguousarray(np.vstack([offs_pos, offs_neg]))
            t_all = build_recurrence_m2l_matrices(
                pk_ax,
                bas_tgt_ax,
                all_offs,
                source_basis=bas_src_ax,
                box_extent=box_extent_key,
            )
            cps_full.append(_compress_cone_pair_svd_unblocked(t_all, tol_key))
        cone_pairs: tuple[SVDConePairOps, ...] = tuple(cps_full)
    elif parsed.is_isotropic and scaled_key_0 is None:
        t_quad = build_recurrence_m2l_matrices(
            parsed, basis, q_offs.astype(np.float64), box_extent=box_extent_key
        )
        cp0 = _compress_cone_pair_svd(t_quad, basis, tol_key)  # type: ignore[arg-type]
        cone_pairs = tuple(cp0 for _ in range(d))
    else:
        if parsed.kind == "symbolic" and d in (2, 3):
            symbolic_kernel_axis_refl_signs(parsed)
        cps: list[SVDConePairOps] = []
        for ax in range(d):
            pk_ax = _rotate_parsed_kernel_for_axis(parsed, ax)
            if scaled_key_0 is not None:
                bas_ax = _build_recurrence_basis_cached(
                    p,
                    d,
                    None,
                    0.0,
                    _rotate_pde_terms(scaled_key_0, ax, d),
                    _quantize_float(box_extent_key),
                )
            else:
                bas_ax = basis
            t_quad_ax = build_recurrence_m2l_matrices(
                pk_ax, bas_ax, q_offs.astype(np.float64), box_extent=box_extent_key
            )
            cps.append(_compress_cone_pair_svd(t_quad_ax, bas_ax, tol_key))  # type: ignore[arg-type]
        cone_pairs = tuple(cps)

    dummy_v = np.zeros((1, 1), dtype=np.float64)
    dummy_c = np.zeros((1, 1), dtype=np.int32)
    src_basis = _resolve_recurrence_source_basis(basis)
    if d == 3:
        w_tgt_z2y, w_tgt_z2x, w_tgt_y2z, w_tgt_x2z = build_recurrence_axis_swaps(
            basis
        )
        if src_basis is basis:
            w_src_z2y, w_src_z2x = w_tgt_z2y, w_tgt_z2x
        else:
            w_src_z2y, w_src_z2x, _, _ = build_recurrence_axis_swaps(src_basis)
        s_z2y_v, s_z2y_c = pack_sparse_block_verified(
            w_src_z2y,
            tol=1e-14,
            mode="relative",
            allow_dropped_columns=False,
            name="rec_svd_z2y",
        )
        s_z2x_v, s_z2x_c = pack_sparse_block_verified(
            w_src_z2x,
            tol=1e-14,
            mode="relative",
            allow_dropped_columns=False,
            name="rec_svd_z2x",
        )
        s_y2z_v, s_y2z_c = pack_sparse_block_verified(
            w_tgt_y2z,
            tol=1e-14,
            mode="relative",
            allow_dropped_columns=False,
            name="rec_svd_y2z_t",
        )
        s_x2z_v, s_x2z_c = pack_sparse_block_verified(
            w_tgt_x2z,
            tol=1e-14,
            mode="relative",
            allow_dropped_columns=False,
            name="rec_svd_x2z_t",
        )
    else:
        w_tgt_y2x, w_tgt_x2y = build_recurrence_axis_swaps(basis)
        if src_basis is basis:
            w_src_y2x = w_tgt_y2x
        else:
            w_src_y2x, _ = build_recurrence_axis_swaps(src_basis)
        s_z2y_v, s_z2y_c = pack_sparse_block_verified(
            w_src_y2x,
            tol=1e-14,
            mode="relative",
            allow_dropped_columns=False,
            name="rec_svd_y2x",
        )
        s_y2z_v, s_y2z_c = pack_sparse_block_verified(
            w_tgt_x2y,
            tol=1e-14,
            mode="relative",
            allow_dropped_columns=False,
            name="rec_svd_x2y_t",
        )
        s_z2x_v, s_z2x_c = dummy_v.copy(), dummy_c.copy()
        s_x2z_v, s_x2z_c = dummy_v.copy(), dummy_c.copy()

    for arr in (
        q_offs,
        s_z2y_v,
        s_z2y_c,
        s_z2x_v,
        s_z2x_c,
        s_y2z_v,
        s_y2z_c,
        s_x2z_v,
        s_x2z_c,
    ):
        arr.setflags(write=False)

    return SVDOperators(
        basis=basis,  # type: ignore[arg-type]
        parsed=parsed,
        tol=tol_key,
        is_complex=parsed.is_complex or basis.is_complex,
        cone_pair_ops=cone_pairs,
        swap_z2y_val=s_z2y_v,
        swap_z2y_col=s_z2y_c,
        swap_z2x_val=s_z2x_v,
        swap_z2x_col=s_z2x_c,
        swap_y2z_t_val=s_y2z_v,
        swap_y2z_t_col=s_y2z_c,
        swap_x2z_t_val=s_x2z_v,
        swap_x2z_t_col=s_x2z_c,
        quad_offsets=q_offs,
        dim=d,
        full_signed_cones=use_full_signed,
    )


def build_recurrence_svd_operators(
    order: int,
    parsed: ParsedTaylorKernel,
    *,
    tol: float = 1e-9,
    box_extent: float = 1.0,
    pde_terms_phys: Mapping[tuple[int, ...], float | complex] | None = None,
) -> SVDOperators:
    """Return cached :class:`~volumential.fmm.taylor_m2l.operators.SVDOperators`
    in :class:`RecurrenceBasisSpec`.
    """
    pde_key = (
        _quantize_pde_terms(
            normalize_pde_terms(pde_terms_phys, dim=parsed.dim, box_extent=1.0),
            parsed.dim,
        )
        if pde_terms_phys is not None
        else None
    )
    eff_ext = (
        1.0
        if (parsed.is_homogeneous and pde_key is None)
        else float(f"{float(box_extent):.12g}")
    )
    return _build_recurrence_svd_ops_cached(
        int(order), parsed, float(f"{float(tol):.6g}"), eff_ext, pde_key
    )


__all__ = [
    "RecurrenceBasisSpec",
    "build_recurrence_all_orthant_m2m",
    "build_recurrence_axis_swaps",
    "build_recurrence_basis",
    "build_recurrence_bessel_exp_operators",
    "build_recurrence_m2l_matrices",
    "build_recurrence_octant_m2m",
    "build_recurrence_svd_operators",
    "eval_recurrence_basis",
    "eval_recurrence_m2p_kernel_mat",
    "eval_recurrence_p2l_kernel_mat",
]
