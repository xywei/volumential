# SPDX-License-Identifier: MIT
"""Wave-14d :math:`L^2(B^d)` PDE-Recurrence Basis & Operators."""

from __future__ import annotations

import math
from collections.abc import Mapping
from dataclasses import make_dataclass
from typing import Any

import numpy as np

from volumential.fmm import pde_recurrence as _pr
from volumential.fmm.taylor_m2l import (
    basis as _tb,
    legendre_basis as _lb,
    operators as _op,
)
from volumential.fmm.taylor_m2l.basis._polynomial import _unpack_coords
from volumential.fmm.taylor_m2l.operators import _svd as _sv


_REC_CACHE: dict[tuple[Any, ...], Any] = {}
_REC_SPEC: dict[str, tuple[str, str, str | None, int]] = {
    "laplace": ("laplace", "laplace", None, 2),
    "yukawa": ("yukawa", "laplace", "kappa", 2),
    "helmholtz": ("helmholtz", "laplace", "k", 2),
    "biharmonic": ("biharmonic", "biharmonic", None, 4),
    "modified_biharmonic": ("screened_biharmonic", "biharmonic", "kappa", 4),
    "screened_biharmonic": ("screened_biharmonic", "biharmonic", "kappa", 4),
}

class RecurrenceBasisSpec(make_dataclass("_RecBase", [
    ("order", int), ("dim", int), ("pde_order", int), ("box_extent", float),
    ("radius", float), ("symmetry", _pr.PDESymmetryResult),
    ("parities", np.ndarray), ("has_full_orthant_parity", bool),
    ("degrees", np.ndarray), ("b_norms", np.ndarray),
    ("pde_terms", Any, None), ("pde_kind", Any, None), ("param_b", float, 0.0),
    ("basis_kind", str, "recurrence"), ("is_so3", bool, False),
    ("is_complex", bool, False),
], frozen=True)):
    """Closed-form :math:`L^2(\\hat{B}^d)` PDE-recurrence basis specification."""

    @property
    def n_modes(self) -> int:
        """Total number of PDE-conforming recurrence basis modes."""
        return int(self.parities.size)

def _qf(val: float) -> float:
    return _tb._quantize(val, eps=1e-14, sig=12)

def _detect_recurrence_parities(
    order: int, dim: int, sym: _pr.PDESymmetryResult, radius: float
) -> tuple[np.ndarray, bool]:
    prb = np.random.default_rng(20261225).uniform(0.11, 0.37, size=(12, dim))
    v0 = _pr.eval_pde_recurrence_basis(prb, order, sym, radius=radius)
    assert isinstance(v0, np.ndarray)
    safe = np.maximum(np.linalg.norm(v0, axis=0), 1e-300)
    pars, fp = np.zeros(int(v0.shape[1]), np.int32), True
    for ax in range(dim):
        pr = prb.copy()
        pr[:, ax] *= -1.0
        vr = _pr.eval_pde_recurrence_basis(pr, order, sym, radius=radius)
        assert isinstance(vr, np.ndarray)
        ev = (np.linalg.norm(vr - v0, axis=0) / safe) <= 1e-9
        od = (np.linalg.norm(vr + v0, axis=0) / safe) <= 1e-9
        fp = fp and bool(np.all(ev | od))
        pars |= np.where(od, 1 << ax, 0).astype(np.int32)
    return np.ascontiguousarray(pars, np.int32), fp

def _build_rec_key(
    p: int, d: int, pk: str | None, pbk: float, pts: Any, bek: float
) -> RecurrenceBasisSpec:
    if (hit := _REC_CACHE.get(key := ("b", p, d, pk, pbk, pts, bek))) is not None:
        return hit
    if d not in (2, 3) or p < 1:
        raise ValueError(f"RecurrenceBasisSpec needs dim in (2,3), p>=1; {d},{p}")
    if pts is not None:
        td = dict(pts)
        sym, po = _pr.detect_pde_symmetry(td, dim=d), _lb.pde_order_from_terms(td)
    else:
        kn = str(pk or "laplace").strip().lower()
        if (sp_ := _REC_SPEC.get(kn)) is None:
            raise ValueError(f"Unsupported recurrence pde_kind={pk!r}")
        sn, zn, pa, po = sp_
        sym = (
            _pr.detect_pde_symmetry(zn, dim=d) if (pa is None or abs(pbk) <= 1e-14)
            else _pr.detect_pde_symmetry(sn, dim=d, **{pa: abs(pbk)})
        )
    if not sym.has_recurrence:
        raise ValueError(f"PDE has no L2(B^d) recurrence basis: {sym.reason}")
    rad = 0.5 * math.sqrt(float(d))
    pars, fp = _detect_recurrence_parities(p, d, sym, rad)
    degs, bn = np.full(pars.size, p, np.int32), np.ones(pars.size)
    _tb._freeze(pars, degs, bn)
    res = RecurrenceBasisSpec(
        p, d, po, bek, rad, sym, pars, fp, degs, bn,
        pde_terms=pts, pde_kind=pk, param_b=pbk,
    )
    return _tb._cache_put(_REC_CACHE, key, res)

def build_recurrence_basis(
    order: int, *, pde_kind: str | None = None, param_b: float = 0.0,
    pde_terms: Mapping[tuple[int, ...], float | complex] | None = None,
    box_extent: float = 1.0, dim: int = 3,
) -> RecurrenceBasisSpec:
    """Build a cached :class:`RecurrenceBasisSpec` on :math:`[-1/2, 1/2]^d`."""
    d, be = _tb._check_taylor_dim(dim), float(box_extent)
    if pde_terms is not None:
        sc = _lb.normalize_pde_terms(pde_terms, dim=d, box_extent=be)
        pk_q = _lb._quantize_pde_terms(sc, d)
        return _build_rec_key(int(order), d, None, 0.0, pk_q, _qf(be))
    kn = str(pde_kind or "laplace").strip().lower()
    return _build_rec_key(int(order), d, kn, _qf(param_b), None, _qf(be))

def eval_recurrence_basis(
    basis: RecurrenceBasisSpec, x: np.ndarray, y: np.ndarray | None = None,
    z: np.ndarray | None = None,
) -> np.ndarray:
    """Evaluate :class:`RecurrenceBasisSpec` at dimensionless box coordinates."""
    cs = _unpack_coords(basis.dim, x, y, z, label="eval_recurrence_basis")
    vals = _pr.eval_pde_recurrence_basis(
        np.column_stack(cs), basis.order, basis.symmetry, radius=basis.radius
    )
    assert isinstance(vals, np.ndarray)
    return np.ascontiguousarray(vals, float)

def _coll(bas: RecurrenceBasisSpec) -> tuple[np.ndarray, np.ndarray]:
    key = (
        "c", bas.order, bas.dim, bas.pde_kind, _qf(bas.param_b),
        bas.pde_terms, _qf(bas.box_extent),
    )
    if (hit := _REC_CACHE.get(key)) is not None:
        return hit
    p, d = bas.order, bas.dim

    def _vol() -> tuple[np.ndarray, np.ndarray]:
        pv, _ = _sv._gl_volume_grid(d, max(p + 2, 4))
        vp = np.ascontiguousarray(np.linalg.pinv(eval_recurrence_basis(bas, pv)))
        _tb._freeze(pv, vp)
        return pv, vp

    res = _sv._two_shell_collocation_pinv(
        d, p, bas.pde_order, bas.n_modes,
        lambda pts: eval_recurrence_basis(bas, pts), _vol,
        m_out_2d=max(p + 3, 6), svd_tol=1e-10,
    )
    return _tb._cache_put(_REC_CACHE, key, res)

def build_recurrence_octant_m2m(
    basis_parent: RecurrenceBasisSpec, basis_child: RecurrenceBasisSpec
) -> np.ndarray:
    """Build exact canonical ``(+,...,+)`` orthant M2M matrix ``(n_par, n_ch)``."""
    pc, vpc = _coll(basis_child)
    return np.ascontiguousarray(
        (vpc @ eval_recurrence_basis(basis_parent, 0.5 * pc + 0.25)).T, float
    )

def build_recurrence_all_orthant_m2m(
    basis_parent: RecurrenceBasisSpec, basis_child: RecurrenceBasisSpec
) -> np.ndarray:
    """Build explicit per-orthant M2M matrices ``(2^d, n_par, n_ch)``."""
    d, (pc, vpc) = basis_child.dim, _coll(basis_child)
    return np.ascontiguousarray([
        (vpc @ eval_recurrence_basis(
            basis_parent, 0.5 * pc
            + np.array([-0.25 if ((o >> a) & 1) else 0.25 for a in range(d)]),
        )).T for o in range(1 << d)
    ], float)

def build_recurrence_axis_swaps(
    basis: RecurrenceBasisSpec,
) -> tuple[np.ndarray, ...]:
    """Build exact cyclic axis-swap matrices for *basis*."""
    d, (pts, vp) = basis.dim, _coll(basis)

    def _rot(ax: int, perm: list[int]) -> np.ndarray:
        b = basis if basis.pde_terms is None else _build_rec_key(
            basis.order, d, None, 0.0,
            _lb._rotate_pde_terms(basis.pde_terms, ax, d), _qf(basis.box_extent),
        )
        return np.ascontiguousarray((vp @ eval_recurrence_basis(b, pts[:, perm])).T)

    if d == 2:
        w = _rot(1, [1, 0])
        return (w, np.ascontiguousarray(w.T))
    w0, w1 = _rot(1, [2, 0, 1]), _rot(2, [1, 2, 0])
    return (w0, w1, np.ascontiguousarray(w0.T), np.ascontiguousarray(w1.T))

def _resolve_rec_src(bas: RecurrenceBasisSpec) -> RecurrenceBasisSpec:
    if bas.pde_terms is not None and not _lb.is_self_adjoint_pde(
        td := dict(bas.pde_terms)
    ):
        adj = _lb._quantize_pde_terms(_lb.adjoint_pde_terms(td), bas.dim)
        return _build_rec_key(bas.order, bas.dim, None, 0, adj, _qf(bas.box_extent))
    return bas

def build_recurrence_m2l_matrices(
    parsed: Any, basis: RecurrenceBasisSpec, d_arr: np.ndarray, *,
    source_basis: RecurrenceBasisSpec | None = None, box_extent: float = 1.0,
) -> np.ndarray:
    """Build exact M2L matrices ``(M, n_tgt, n_src)`` via 2-shell collocation."""
    src = _resolve_rec_src(basis) if source_basis is None else source_basis
    pt, vpt = _coll(basis)
    ps, vps = (pt, vpt) if src is basis else _coll(src)
    return _sv._collocation_m2l_matrices(
        parsed, pt, vpt, ps, vps, d_arr, box_extent, is_complex=parsed.is_complex
    )

def eval_recurrence_m2p_kernel_mat(
    parsed: Any, basis: RecurrenceBasisSpec, w_pts: np.ndarray, box_extent: float,
) -> np.ndarray:
    """Build M2P matrix ``(N_pts, n_modes)`` in :class:`RecurrenceBasisSpec`."""
    return _sv._collocation_pt_mat(
        parsed, *_coll(basis), w_pts, box_extent,
        is_complex=parsed.is_complex, is_m2p=True,
    )

def eval_recurrence_p2l_kernel_mat(
    parsed: Any, basis: RecurrenceBasisSpec, w_pts: np.ndarray, box_extent: float,
) -> np.ndarray:
    """Build P2L matrix ``(n_modes, N_pts)`` in :class:`RecurrenceBasisSpec`."""
    return _sv._collocation_pt_mat(
        parsed, *_coll(basis), w_pts, box_extent,
        is_complex=parsed.is_complex, is_m2p=False,
    )

def build_recurrence_bessel_exp_operators(
    order: int, *, kind: str = "laplace", tol: float = 1e-9,
    box_extent: float = 1.0, param: float = 0.0, dim: int = 2,
) -> _lb.LegendreBesselExpOperators:
    """Return cached 2D Bessel exponential M2L ops in recurrence basis."""
    p, d, kn = int(order), int(dim), str(kind).strip().lower()
    tk, bek, pk = (
        float(f"{float(tol):.6g}"), float(f"{float(box_extent):.12g}"),
        float(f"{float(param):.12g}"),
    )
    if (hit := _REC_CACHE.get(key := ("bes", p, kn, tk, bek, pk, d))) is not None:
        return hit
    if d != 2:
        raise ValueError(f"Recurrence Bessel exp M2L is for dim=2; got {dim}")
    po, kb = (4 if kn == "biharmonic" else 2), (pk * bek if kn == "yukawa" else 0.0)
    br = build_recurrence_basis(p, pde_kind=kn, param_b=kb, box_extent=bek, dim=2)
    bl = _lb.build_legendre_basis(
        p, pde_order=po, sigma_b=(kb * kb if kn == "yukawa" else 0.0), dim=2
    )
    rule = _op.build_taylor_quadrature(tk, kind=kn, kappa_b=kb, dim=2)
    pr, vpr = _coll(br)
    t_l2r = np.ascontiguousarray(vpr @ _lb.eval_legendre_basis(bl, pr), float)
    r0, mpz, mch = _lb._bessel_2d_r0(p, bl, rule, br.parities, t_l2r)
    w0, w1 = build_recurrence_axis_swaps(br)
    v0 = float(eval_recurrence_basis(br, np.zeros((1, 2)))[0, 0])
    res = _lb._finalize_bessel_exp_ops(
        br, rule, po, 3, False, r0, None, mpz, mch, [None, w0], [None, w1],
        kind=kn, box_extent=bek, param=pk, dim=2, prefix="rec",
        monopole_b_norm=1.0 / max(abs(v0), 1e-300),
    )
    return _tb._cache_put(_REC_CACHE, key, res)

def build_recurrence_svd_operators(
    order: int, parsed: Any, *, tol: float = 1e-9, box_extent: float = 1.0,
    pde_terms_phys: Mapping[tuple[int, ...], float | complex] | None = None,
) -> _op.SVDOperators:
    """Return cached ``SVDOperators`` in :class:`RecurrenceBasisSpec`."""
    d, p = parsed.dim, int(order)

    def _sw(bas: Any, _s: Any, _a: Any, _e: float) -> tuple[np.ndarray, ...]:
        src = _resolve_rec_src(bas)
        wt = build_recurrence_axis_swaps(bas)
        ws = wt if src is bas else build_recurrence_axis_swaps(src)
        return _sv._pack_axis_swaps_for_dim(d, ws, wt, prefix="rec_svd")

    return _lb._build_pde_svd_ops_shared(
        _REC_CACHE, "svd", p, parsed, tol, box_extent, pde_terms_phys,
        build_general=lambda k, eff: _build_rec_key(p, d, None, 0.0, k, _qf(eff)),
        build_default=lambda eff: build_recurrence_basis(
            p, pde_kind=parsed.kind, param_b=parsed.param_at_extent(eff),
            box_extent=eff, dim=d,
        ),
        pack_swaps=_sw, m2l_builder=build_recurrence_m2l_matrices,
    )

__all__ = [
    "RecurrenceBasisSpec", "build_recurrence_all_orthant_m2m",
    "build_recurrence_axis_swaps", "build_recurrence_basis",
    "build_recurrence_bessel_exp_operators", "build_recurrence_m2l_matrices",
    "build_recurrence_octant_m2m", "build_recurrence_svd_operators",
    "eval_recurrence_basis", "eval_recurrence_m2p_kernel_mat",
    "eval_recurrence_p2l_kernel_mat",
]
