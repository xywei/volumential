# SPDX-License-Identifier: MIT
"""Two-shell collocation M2L/M2P/P2L, Legendre SVD ops, and basis policy."""

from __future__ import annotations

import math
from collections.abc import Callable, Mapping
from functools import lru_cache
from typing import Any

import numpy as np

from volumential.fmm.taylor_m2l import basis as _tb, operators as _op
from volumential.fmm.taylor_m2l.legendre_basis import (
    _ops_1d as _o1,
    _pde_basis as _pb,
    _transforms as _tr,
)
from volumential.fmm.taylor_m2l.operators import _svd as _sv


AUTO_LEGENDRE_ORDER_THRESHOLD: int = 18
AUTO_LEGENDRE_KB_THRESHOLD: float = 3.0
_LEG_SVD_CACHE: dict[tuple[Any, ...], Any] = {}

def _volume_gl_pinv_legendre(
    basis: _o1.LegendreBasisSpec, q: int
) -> tuple[np.ndarray, np.ndarray]:
    dt = np.complex128 if basis.is_complex else float
    pts, wall = _sv._gl_volume_grid(basis.dim, q)
    vp = np.ascontiguousarray(
        _pb.eval_legendre_basis(basis, pts).conj().T * wall[None], dt
    )
    _tb._freeze(pts, vp)
    return pts, vp

@lru_cache(maxsize=128)
def _collocation_nodes_and_pinv(
    order: int, pde_order: int, sigma_key: float,
    shift_key: tuple[complex, ...] | None,
    pde_terms_key: tuple[tuple[tuple[int, ...], complex], ...] | None, dim: int,
) -> tuple[np.ndarray, np.ndarray]:
    p, d = int(order), int(dim)
    bas = _pb._build_legendre_basis_key(
        p, d, pde_order, sigma_key, shift_key, pde_terms_key
    )
    if pde_terms_key is None and shift_key is None:
        if d == 1 or pde_order == 0:
            return _volume_gl_pinv_legendre(bas, max(p + 2, 4) if d == 1 else p + 1)
        mo = max(p + 2, 6) if d == 2 else max((2 * p) // 3 + 3, 6)
        mi = (
            max(p // 2 + 3, 5)
            if (pde_order == 4 or (d == 2 and sigma_key != 0.0))
            else (max(p // 3 + 3, 4) if (d == 3 and sigma_key != 0.0) else 0)
        )
        pts = _sv._two_shell_face_nodes(d, mo, mi)
        vp = np.ascontiguousarray(np.linalg.pinv(_pb.eval_legendre_basis(bas, pts)))
        _tb._freeze(pts, vp)
        return pts, vp
    return _sv._two_shell_collocation_pinv(
        d, p, bas.pde_order, bas.n_modes,
        lambda pts: _pb.eval_legendre_basis(bas, pts),
        lambda: _volume_gl_pinv_legendre(bas, max(p + 1, 2)),
        m_out_2d=max(p + 2, 6), svd_tol=1e-6, is_complex=bas.is_complex,
    )

def _collocation_for_basis(
    bas: _o1.LegendreBasisSpec,
) -> tuple[np.ndarray, np.ndarray]:
    return _collocation_nodes_and_pinv(
        bas.order, bas.pde_order, _tb._quantize_sigma(bas.sigma_b),
        bas.shift_vec, bas.pde_terms, bas.dim,
    )

def _resolve_source_basis(bas: _o1.LegendreBasisSpec) -> _o1.LegendreBasisSpec:
    if bas.pde_terms is not None and not _o1.is_self_adjoint_pde(
        td := dict(bas.pde_terms)
    ):
        adj = _o1._quantize_pde_terms(_o1.adjoint_pde_terms(td), bas.dim)
        return _pb._build_legendre_basis_key(bas.order, bas.dim, 0, 0.0, None, adj)
    if bas.shift_vec is not None:
        return _pb._build_legendre_basis_key(
            bas.order, bas.dim, bas.pde_order, _tb._quantize_sigma(bas.sigma_b),
            tuple(-c for c in bas.shift_vec), None,
        )
    return bas

def build_legendre_m2l_matrices(
    parsed: Any, basis: _o1.LegendreBasisSpec, d_arr: np.ndarray, *,
    source_basis: _o1.LegendreBasisSpec | None = None, box_extent: float = 1.0,
) -> np.ndarray:
    """Build exact M2L matrices ``T_all (M, n_tgt, n_src)`` in Legendre basis."""
    src = _resolve_source_basis(basis) if source_basis is None else source_basis
    if parsed.dim != basis.dim or src.dim != basis.dim:
        raise ValueError(f"dim mismatch: {parsed.dim}, {basis.dim}, {src.dim}")
    pt, vpt = _collocation_for_basis(basis)
    ps, vps = (pt, vpt) if src is basis else _collocation_for_basis(src)
    return _sv._collocation_m2l_matrices(
        parsed, pt, vpt, ps, vps, d_arr, box_extent,
        is_complex=(parsed.is_complex or basis.is_complex or src.is_complex),
    )

def eval_legendre_m2p_kernel_mat(
    parsed: Any, basis: _o1.LegendreBasisSpec, w_pts: np.ndarray, box_extent: float,
) -> np.ndarray:
    """Build derivative-free M2P matrix ``(N_pts, n_modes)`` in Legendre basis."""
    return _sv._collocation_pt_mat(
        parsed, *_collocation_for_basis(basis), w_pts, box_extent,
        is_complex=(parsed.is_complex or basis.is_complex), is_m2p=True,
    )

def eval_legendre_p2l_kernel_mat(
    parsed: Any, basis: _o1.LegendreBasisSpec, w_pts: np.ndarray, box_extent: float,
) -> np.ndarray:
    """Build derivative-free P2L matrix ``(n_modes, N_pts)`` in Legendre basis."""
    return _sv._collocation_pt_mat(
        parsed, *_collocation_for_basis(basis), w_pts, box_extent,
        is_complex=(parsed.is_complex or basis.is_complex), is_m2p=False,
    )

def _kernel_has_axis_refl_symmetry(parsed: Any) -> bool:
    if parsed.is_isotropic or parsed.kind in ("stokeslet", "elasticity"):
        return True
    if parsed.dim == 1:
        return parsed.is_isotropic
    try:
        _op.symbolic_kernel_axis_refl_signs(parsed)
    except ValueError:
        return False
    return True

def _build_pde_svd_ops_shared(
    cache: dict[tuple[Any, ...], Any], tag: str, order: int, parsed: Any,
    tol: float, box_extent: float,
    pde_terms_phys: Mapping[tuple[int, ...], float | complex] | None, *,
    build_general: Callable[[Any, float], Any],
    build_default: Callable[[float], Any],
    pack_swaps: Callable[[Any, Any, Any, float], tuple[np.ndarray, ...]],
    m2l_builder: Callable[..., np.ndarray],
) -> _op.SVDOperators:
    d, p, tk = parsed.dim, int(order), float(f"{float(tol):.6g}")
    pk = None if pde_terms_phys is None else _o1._quantize_pde_terms(
        pde_terms_phys, d
    )
    eff = 1.0 if (parsed.is_homogeneous and pk is None) else float(
        f"{float(box_extent):.12g}"
    )
    if (hit := cache.get(key := (tag, p, parsed, tk, eff, pk))) is not None:
        return hit
    if pk is not None:
        s0 = _o1.normalize_pde_terms(dict(pk), dim=d, box_extent=eff)
        sk0: Any = _o1._quantize_pde_terms(s0, d)
        bas = build_general(sk0, eff)
        ak0: Any = (
            sk0 if _o1.is_self_adjoint_pde(s0)
            else _o1._quantize_pde_terms(_o1.adjoint_pde_terms(s0), d)
        )
        use_f = (
            (not bas.has_full_orthant_parity) or (ak0 != sk0)
            or (not _kernel_has_axis_refl_symmetry(parsed))
        )
    else:
        sk0 = ak0 = None
        bas = build_default(eff)
        use_f = (
            d in (2, 3) and not parsed.is_isotropic and parsed.kind == "symbolic"
            and not _kernel_has_axis_refl_symmetry(parsed)
        )

    def _ab(ax: int) -> tuple[Any, Any]:
        if sk0 is None:
            return bas, bas
        bt = build_general(_o1._rotate_pde_terms(sk0, ax, d), eff)
        bs = bt if ak0 == sk0 else build_general(
            _o1._rotate_pde_terms(ak0, ax, d), eff
        )
        return bt, bs

    res = _sv._assemble_svd_operators(
        basis=bas, parsed=parsed, tol_key=tk, box_extent_key=eff,
        m2l_builder=m2l_builder, swaps_packed=pack_swaps(bas, sk0, ak0, eff),
        use_full_signed=use_f, axis_bases_fn=_ab, has_custom_pde=(sk0 is not None),
    )
    return _tb._cache_put(cache, key, res, maxsize=64)

def build_legendre_svd_operators(
    order: int, parsed: Any, *, tol: float = 1e-9, box_extent: float = 1.0,
    pde_terms_phys: Mapping[tuple[int, ...], float | complex] | None = None,
) -> _op.SVDOperators:
    """Return cached ``SVDOperators`` in :class:`LegendreBasisSpec`."""
    d, p = parsed.dim, int(order)

    def _sw(_b: Any, sk0: Any, ak0: Any, eff: float) -> tuple[np.ndarray, ...]:
        if sk0 is not None:
            wt = _tr._axis_swaps_for_key(p, d, 0, 0.0, sk0)
            ws = wt if ak0 == sk0 else _tr._axis_swaps_for_key(p, d, 0, 0.0, ak0)
        else:
            sig = _tb._quantize_sigma(parsed.sigma_at_extent(eff))
            wt = ws = _tr._axis_swaps_for_key(p, d, parsed.pde_order, sig, None)
        return _sv._pack_axis_swaps_for_dim(
            d, ws, wt, prefix="leg_svd", transpose_tgt=True
        )

    return _build_pde_svd_ops_shared(
        _LEG_SVD_CACHE, "leg", p, parsed, tol, box_extent, pde_terms_phys,
        build_general=lambda k, _: _pb._build_legendre_basis_key(
            p, d, 0, 0.0, None, k
        ),
        build_default=lambda eff: _pb.build_legendre_basis(
            p, pde_order=parsed.pde_order,
            sigma_b=parsed.sigma_at_extent(eff), dim=d,
        ),
        pack_swaps=_sw, m2l_builder=build_legendre_m2l_matrices,
    )

def select_adaptive_orders_by_level(
    nlevels: int, root_extent: float, *, tol: float, kind: str = "laplace",
    param: float = 0.0, dim: int = 3, min_order: int = 4, max_order: int = 48,
) -> tuple[int, ...]:
    """Select per-level expansion orders :math:`p(L)` for ``L = 0..nlevels-1``."""
    if (nl := int(nlevels)) < 1:
        raise ValueError(f"nlevels must be >= 1, got {nlevels!r}")
    d, tf = _tb._check_taylor_dim(dim), max(float(tol), 1e-13)
    le = max(2.0, -math.log10(tf))
    p0 = _op.select_taylor_m2l_order(tf, kind="laplace", param_b=0.0, dim=d)
    ap = abs(float(param)) * float(root_extent)
    out = []
    for lev in range(nl):
        kb = ap * (0.5 ** max(lev, min(2, nl - 1)))
        if kind == "helmholtz" and kb > 0.0:
            kr = 0.5 * math.sqrt(float(d)) * kb
            pl = p0 + math.ceil(1.15 * kr + 0.35 * (kr ** (1.0 / 3.0)) * le)
        elif kind == "yukawa" and kb > 0.5:
            pl = p0 + min(8, math.ceil(0.35 * kb))
        else:
            pl = p0
        out.append(max(int(min_order), min(int(max_order), int(pl))))
    return tuple(out)

def resolve_basis_kind(
    basis: str, *, max_order: int, max_param_b: float = 0.0, tol: float = 1e-9,
    has_adaptive_orders: bool = False, has_custom_pde: bool = False,
    pde: Any = None, dim: int = 3, pde_kwargs: dict[str, Any] | None = None,
) -> str:
    """Resolve ``basis in ('monomial', 'legendre', 'recurrence', 'auto')``."""
    if (b := str(basis).strip().lower()) in ("monomial", "legendre", "recurrence"):
        return b
    if b != "auto":
        raise ValueError(
            f"unknown basis={basis!r}; expected monomial/legendre/recurrence/auto"
        )
    if pde is not None and int(dim) in (2, 3):
        from volumential.fmm.pde_recurrence.symmetry import select_pde_basis

        return select_pde_basis(
            pde, order=int(max_order), dim=int(dim), domain="cube",
            **(pde_kwargs or {}),
        )
    return "legendre" if (
        has_custom_pde or has_adaptive_orders
        or int(max_order) >= AUTO_LEGENDRE_ORDER_THRESHOLD
        or float(max_param_b) >= AUTO_LEGENDRE_KB_THRESHOLD or float(tol) < 1e-10
    ) else "monomial"
