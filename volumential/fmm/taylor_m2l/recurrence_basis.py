# SPDX-License-Identifier: MIT
"""Wave-14d :math:`L^2(B^d)` PDE-Recurrence Basis & Operators for ``TaylorM2L``."""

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
    pack_sparse_block_verified,
)
from volumential.fmm.taylor_m2l.basis._polynomial import _unpack_coords
from volumential.fmm.taylor_m2l.legendre_basis import (
    LegendreBesselExpOperators,
    _kernel_has_axis_refl_symmetry,
    _pack_bessel_t2e_e2t_tables,
    _quantize_pde_terms,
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
    SVDOperators,
    build_taylor_quadrature,
)
from volumential.fmm.taylor_m2l.operators._svd import (
    _assemble_svd_operators,
    _collocation_m2l_matrices,
    _collocation_m2p_mat,
    _collocation_p2l_mat,
    _pack_svd_axis_swaps,
    _two_shell_face_nodes,
)


@dataclass(frozen=True)
class RecurrenceBasisSpec:
    """Closed-form :math:`L^2(\\hat{B}^d)` PDE-recurrence basis specification."""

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
    return 0.0 if abs(v) < 1e-14 else float(f"{v:.12g}")


def _detect_recurrence_parities(
    order: int, dim: int, sym: PDESymmetryResult, radius: float
) -> tuple[np.ndarray, bool]:
    """Detect exact :math:`B_d` axis-reflection parities for recurrence modes."""
    probe = np.random.default_rng(20261225).uniform(0.11, 0.37, size=(12, dim))
    v0 = eval_pde_recurrence_basis(probe, order, sym, radius=radius)
    assert isinstance(v0, np.ndarray)
    safe_norms = np.maximum(np.linalg.norm(v0, axis=0), 1e-300)
    parities = np.zeros(int(v0.shape[1]), dtype=np.int32)
    full_parity = True
    for ax in range(dim):
        p_refl = probe.copy()
        p_refl[:, ax] *= -1.0
        vr = eval_pde_recurrence_basis(p_refl, order, sym, radius=radius)
        assert isinstance(vr, np.ndarray)
        is_ev = (np.linalg.norm(vr - v0, axis=0) / safe_norms) <= 1e-9
        is_od = (np.linalg.norm(vr + v0, axis=0) / safe_norms) <= 1e-9
        if not bool(np.all(is_ev | is_od)):
            full_parity = False
        parities |= np.where(is_od, 1 << ax, 0).astype(np.int32)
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
        return detect_pde_symmetry(terms_d, dim=dim), pde_order_from_terms(terms_d)
    kind = str(pde_kind or "laplace").strip().lower()
    if kind == "laplace":
        return detect_pde_symmetry("laplace", dim=dim), 2
    if kind == "yukawa":
        return (
            (detect_pde_symmetry("laplace", dim=dim), 2)
            if abs(param_b) <= 1e-14
            else (detect_pde_symmetry("yukawa", dim=dim, kappa=abs(param_b)), 2)
        )
    if kind == "helmholtz":
        return (
            (detect_pde_symmetry("laplace", dim=dim), 2)
            if abs(param_b) <= 1e-14
            else (detect_pde_symmetry("helmholtz", dim=dim, k=abs(param_b)), 2)
        )
    if kind == "biharmonic":
        return detect_pde_symmetry("biharmonic", dim=dim), 4
    if kind in ("modified_biharmonic", "screened_biharmonic"):
        return (
            (detect_pde_symmetry("biharmonic", dim=dim), 4)
            if abs(param_b) <= 1e-14
            else (
                detect_pde_symmetry(
                    "screened_biharmonic", dim=dim, kappa=abs(param_b)
                ),
                4,
            )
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
    d, p = _check_taylor_dim(dim), int(order)
    if d not in (2, 3):
        raise ValueError(f"RecurrenceBasisSpec requires dim in (2, 3), got {d}")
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
    d, b_ext = _check_taylor_dim(dim), float(box_extent)
    if pde_terms is not None:
        scaled = normalize_pde_terms(pde_terms, dim=d, box_extent=b_ext)
        return _build_recurrence_basis_cached(
            int(order),
            d,
            None,
            0.0,
            _quantize_pde_terms(scaled, d),
            _quantize_float(b_ext),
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
    """Evaluate :class:`RecurrenceBasisSpec` at dimensionless box coordinates."""
    pts = np.column_stack(
        _unpack_coords(basis.dim, x, y, z, label="eval_recurrence_basis")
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
    p, d = basis.order, basis.dim

    def _volume_gl_pinv() -> tuple[np.ndarray, np.ndarray]:
        u_1d = 0.5 * leggauss(max(p + 2, 4))[0]
        grids = np.meshgrid(*([u_1d] * d), indexing="ij")
        pts_v = np.ascontiguousarray(
            np.column_stack([g.ravel() for g in grids]), dtype=np.float64
        )
        vp = np.ascontiguousarray(
            np.linalg.pinv(eval_recurrence_basis(basis, pts_v)), dtype=np.float64
        )
        pts_v.setflags(write=False)
        vp.setflags(write=False)
        return pts_v, vp

    if basis.pde_order not in (2, 4):
        return _volume_gl_pinv()
    m_out = max(p + 3, 6) if d == 2 else max((2 * p) // 3 + 3, 6)
    m_in = (
        max(p // 2 + 3, 5)
        if (d == 2 or basis.pde_order == 4)
        else max(p // 3 + 3, 4)
    )
    pts = _two_shell_face_nodes(d, m_out, m_in)
    if pts.shape[0] < basis.n_modes:
        return _volume_gl_pinv()
    u_svd, s_svd, vh_svd = np.linalg.svd(
        eval_recurrence_basis(basis, pts), full_matrices=False
    )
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
    basis_parent: RecurrenceBasisSpec, basis_child: RecurrenceBasisSpec
) -> np.ndarray:
    """Build exact canonical ``(+,...,+)`` orthant M2M matrix ``(n_par, n_ch)``."""
    pts_c, v_pinv_c = _collocation_for_recurrence(basis_child)
    v_par = eval_recurrence_basis(basis_parent, 0.5 * pts_c + 0.25)
    return np.ascontiguousarray((v_pinv_c @ v_par).T, dtype=np.float64)


def build_recurrence_all_orthant_m2m(
    basis_parent: RecurrenceBasisSpec, basis_child: RecurrenceBasisSpec
) -> np.ndarray:
    """Build explicit per-orthant M2M matrices ``(2^d, n_par, n_ch)``."""
    d, n_orth = basis_child.dim, 1 << basis_child.dim
    pts_c, v_pinv_c = _collocation_for_recurrence(basis_child)
    out = np.empty((n_orth, basis_parent.n_modes, basis_child.n_modes), np.float64)
    for oct_id in range(n_orth):
        shift = np.array(
            [-0.25 if ((oct_id >> ax) & 1) else 0.25 for ax in range(d)], np.float64
        )
        v_par = eval_recurrence_basis(basis_parent, 0.5 * pts_c + shift[None, :])
        out[oct_id] = (v_pinv_c @ v_par).T
    return np.ascontiguousarray(out, dtype=np.float64)


def build_recurrence_axis_swaps(
    basis: RecurrenceBasisSpec,
) -> tuple[np.ndarray, ...]:
    """Build exact cyclic axis-swap matrices for *basis*."""
    d = basis.dim
    pts, v_pinv = _collocation_for_recurrence(basis)

    def _rot(ax: int) -> RecurrenceBasisSpec:
        if basis.pde_terms is None:
            return basis
        return _build_recurrence_basis_cached(
            basis.order,
            d,
            None,
            0.0,
            _rotate_pde_terms(basis.pde_terms, ax, d),
            _quantize_float(basis.box_extent),
        )

    if d == 2:
        w = np.ascontiguousarray(
            (v_pinv @ eval_recurrence_basis(_rot(1), pts[:, [1, 0]])).T, np.float64
        )
        return (w, np.ascontiguousarray(w.T, dtype=np.float64))
    w_z2y = np.ascontiguousarray(
        (v_pinv @ eval_recurrence_basis(_rot(1), pts[:, [2, 0, 1]])).T, np.float64
    )
    w_z2x = np.ascontiguousarray(
        (v_pinv @ eval_recurrence_basis(_rot(2), pts[:, [1, 2, 0]])).T, np.float64
    )
    return (
        w_z2y,
        w_z2x,
        np.ascontiguousarray(w_z2y.T, dtype=np.float64),
        np.ascontiguousarray(w_z2x.T, dtype=np.float64),
    )


def _resolve_recurrence_source_basis(
    basis: RecurrenceBasisSpec,
) -> RecurrenceBasisSpec:
    """Return formal-adjoint source basis matching target *basis*."""
    if basis.pde_terms is not None:
        terms_d = dict(basis.pde_terms)
        if not is_self_adjoint_pde(terms_d):
            return _build_recurrence_basis_cached(
                basis.order,
                basis.dim,
                None,
                0.0,
                _quantize_pde_terms(adjoint_pde_terms(terms_d), basis.dim),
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
    """Build exact M2L matrices ``(M, n_tgt, n_src)`` via 2-shell collocation."""
    src = (
        _resolve_recurrence_source_basis(basis)
        if source_basis is None
        else source_basis
    )
    pts_t, vp_t = _collocation_for_recurrence(basis)
    pts_s, vp_s = (pts_t, vp_t) if src is basis else _collocation_for_recurrence(src)
    return _collocation_m2l_matrices(
        parsed,
        pts_t,
        vp_t,
        pts_s,
        vp_s,
        d_arr,
        box_extent,
        is_complex=parsed.is_complex,
    )


def eval_recurrence_m2p_kernel_mat(
    parsed: ParsedTaylorKernel,
    basis: RecurrenceBasisSpec,
    w_pts: np.ndarray,
    box_extent: float,
) -> np.ndarray:
    """Build M2P matrix ``(N_pts, n_modes)`` in :class:`RecurrenceBasisSpec`."""
    pts, v_pinv = _collocation_for_recurrence(basis)
    return _collocation_m2p_mat(
        parsed, pts, v_pinv, w_pts, box_extent, is_complex=parsed.is_complex
    )


def eval_recurrence_p2l_kernel_mat(
    parsed: ParsedTaylorKernel,
    basis: RecurrenceBasisSpec,
    w_pts: np.ndarray,
    box_extent: float,
) -> np.ndarray:
    """Build P2L matrix ``(n_modes, N_pts)`` in :class:`RecurrenceBasisSpec`."""
    pts, v_pinv = _collocation_for_recurrence(basis)
    return _collocation_p2l_mat(
        parsed, pts, v_pinv, w_pts, box_extent, is_complex=parsed.is_complex
    )


@lru_cache(maxsize=64)
def _build_recurrence_bessel_exp_ops_cached(
    order: int,
    kind: str,
    tol_key: float,
    box_extent_key: float,
    param_key: float,
    dim: int = 2,
) -> LegendreBesselExpOperators:
    """Build 2D Bessel exponential M2L operators in :class:`RecurrenceBasisSpec`."""
    if dim != 2:
        raise ValueError(
            f"Recurrence Bessel exponential M2L is for dim=2; got {dim}"
        )
    p, pde_ord = int(order), (4 if kind == "biharmonic" else 2)
    kb = param_key * box_extent_key if kind == "yukawa" else 0.0
    bas_rec = build_recurrence_basis(
        p, pde_kind=kind, param_b=kb, box_extent=box_extent_key, dim=2
    )
    bas_leg = build_legendre_basis(
        p, pde_order=pde_ord, sigma_b=(kb * kb if kind == "yukawa" else 0.0), dim=2
    )
    rule = build_taylor_quadrature(tol_key, kind=kind, kappa_b=kb, dim=2)
    pts_r, v_pinv_r = _collocation_for_recurrence(bas_rec)
    t_leg_to_rec = np.ascontiguousarray(
        v_pinv_r @ eval_legendre_basis(bas_leg, pts_r), dtype=np.float64
    )

    n_lam, n_modes, n_m = rule.n_lam, bas_rec.n_modes, 3
    ids_arr = np.asarray(bas_leg.full_ids, dtype=np.int32)
    n_vec = np.arange(p + 1, dtype=np.int32)
    s2 = np.sqrt(2.0 * n_vec.astype(np.float64) + 1.0)
    a_sign = np.where(
        (n_vec & 1) == 0,
        np.where(((n_vec >> 1) & 1) == 0, 1.0, -1.0),
        np.where((((n_vec - 1) >> 1) & 1) == 0, -1.0, 1.0),
    )
    r0_rec = np.zeros((n_lam, 2 * n_m, n_modes), dtype=np.float64)
    even_x = (bas_rec.parities & 1) == 0
    for j in range(n_lam):
        ja = (
            s2
            * np.asarray(spherical_jn(n_vec, 0.5 * float(rule.lam[j])), np.float64)
            * a_sign
        )
        ig, _ = legendre_exp_moments_1d(p, float(rule.s_decay[j]))
        proj_rec = t_leg_to_rec @ (
            (ja[ids_arr[:, 0]] * ig[ids_arr[:, 1]]) @ bas_leg.q_mat
        )
        r0_rec[j, 0, even_x] = proj_rec[even_x]
        r0_rec[j, 1, ~even_x] = proj_rec[~even_x]

    mode_pz = ((bas_rec.parities >> 1) & 1).astype(np.int32)
    mode_ch = [[int((int(bas_rec.parities[mu]) & 1) != 0)] for mu in range(n_modes)]
    packed = _pack_bessel_t2e_e2t_tables(
        r0_rec, None, mode_pz, mode_ch, 2 * n_m, n_modes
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
    for arr in (*packed, s_y2x_v, s_y2x_c, s_x2y_v, s_x2y_c):
        if arr is not None:
            arr.setflags(write=False)

    val0 = float(eval_recurrence_basis(bas_rec, np.zeros((1, 2)))[0, 0])
    mono_c = (
        rule.bih_const_c - math.log(float(box_extent_key))
        if kind == "laplace"
        else 0.0
    )
    return LegendreBesselExpOperators(
        basis=bas_rec,  # type: ignore[arg-type]
        rule=rule,
        n_gamma=pde_ord,
        n_m=n_m,
        use_lz_decoupling=False,
        w_ev0=packed[0],
        w_od0=packed[1],
        w_ev1=packed[2],
        w_od1=packed[3],
        idx_ev=packed[4],
        idx_od=packed[5],
        e2t_w0=packed[6],
        e2t_w1=packed[7],
        e2t_ch=packed[8],
        e2t_pz_sgn=packed[9],
        pre_val_by_axis=(None, s_y2x_v),
        pre_col_by_axis=(None, s_y2x_c),
        post_val_by_axis=(None, s_x2y_v),
        post_col_by_axis=(None, s_x2y_c),
        global_scale=1.0 / (2.0 * math.pi),
        monopole_b_norm=1.0 / max(abs(val0), 1e-300),
        monopole_const=float(mono_c),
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
    """Return cached 2D Bessel exponential M2L operators in recurrence basis."""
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
    """Build and cache ``SVDOperators`` in :class:`RecurrenceBasisSpec`."""
    d, p, bx_q = parsed.dim, int(order), _quantize_float(box_extent_key)
    if pde_terms_phys_key is not None:
        scaled_0 = normalize_pde_terms(
            dict(pde_terms_phys_key), dim=d, box_extent=box_extent_key
        )
        scaled_k0: tuple[tuple[tuple[int, ...], complex], ...] | None = (
            _quantize_pde_terms(scaled_0, d)
        )
        basis = _build_recurrence_basis_cached(p, d, None, 0.0, scaled_k0, bx_q)
        adj_k0 = (
            scaled_k0
            if is_self_adjoint_pde(scaled_0)
            else _quantize_pde_terms(adjoint_pde_terms(scaled_0), d)
        )
    else:
        scaled_k0 = adj_k0 = None
        basis = build_recurrence_basis(
            p,
            pde_kind=parsed.kind,
            param_b=parsed.param_at_extent(box_extent_key),
            box_extent=box_extent_key,
            dim=d,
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

    def _axis_bases(ax: int) -> tuple[RecurrenceBasisSpec, RecurrenceBasisSpec]:
        if scaled_k0 is None:
            return basis, basis
        bt = _build_recurrence_basis_cached(
            p, d, None, 0.0, _rotate_pde_terms(scaled_k0, ax, d), bx_q
        )
        assert adj_k0 is not None
        bs = (
            bt
            if adj_k0 == scaled_k0
            else _build_recurrence_basis_cached(
                p, d, None, 0.0, _rotate_pde_terms(adj_k0, ax, d), bx_q
            )
        )
        return bt, bs

    src_basis = _resolve_recurrence_source_basis(basis)
    wt = build_recurrence_axis_swaps(basis)
    ws = wt if src_basis is basis else build_recurrence_axis_swaps(src_basis)
    swaps = (
        _pack_svd_axis_swaps(3, ws[0], ws[1], wt[2], wt[3], prefix="rec_svd")
        if d == 3
        else _pack_svd_axis_swaps(2, ws[0], None, wt[1], None, prefix="rec_svd")
    )
    return _assemble_svd_operators(
        basis=basis,
        parsed=parsed,
        tol_key=tol_key,
        box_extent_key=box_extent_key,
        m2l_builder=build_recurrence_m2l_matrices,
        swaps_packed=swaps,
        use_full_signed=use_full,
        axis_bases_fn=_axis_bases,
        has_custom_pde=(scaled_k0 is not None),
    )


def build_recurrence_svd_operators(
    order: int,
    parsed: ParsedTaylorKernel,
    *,
    tol: float = 1e-9,
    box_extent: float = 1.0,
    pde_terms_phys: Mapping[tuple[int, ...], float | complex] | None = None,
) -> SVDOperators:
    """Return cached ``SVDOperators`` in :class:`RecurrenceBasisSpec`."""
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
