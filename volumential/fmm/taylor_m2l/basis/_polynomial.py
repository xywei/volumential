# SPDX-License-Identifier: MIT
"""Equilibrated PDE-compressed Cartesian Taylor basis, M2M shifts, and swaps."""

from __future__ import annotations

import importlib
import math
from dataclasses import make_dataclass
from functools import lru_cache
from typing import Any

import numpy as np
from numpy.polynomial.legendre import leggauss

from volumential.fmm.taylor_m2l.basis._kernel_parser import (
    DEFAULT_RHO,
    _check_taylor_dim,
)


_POLY_CACHE: dict[tuple[Any, ...], Any] = {}
_EVAL_DISPATCH = {
    "so3": ("rsr_m2m", "eval_so3_basis"),
    "recurrence": ("recurrence_basis", "eval_recurrence_basis"),
    "legendre": ("legendre_basis", "eval_legendre_basis"),
}

def _cache_put(cache: dict[Any, Any], key: Any, val: Any, maxsize: int = 256) -> Any:
    if len(cache) >= maxsize:
        cache.pop(next(iter(cache)))
    cache[key] = val
    return val

def _freeze(*arrs: np.ndarray | None) -> None:
    for a in arrs:
        if a is not None:
            a.setflags(write=False)

def _quantize(val: float, *, eps: float = 1e-15, sig: int = 12) -> float:
    return 0.0 if abs(v := float(val)) < eps else float(f"{v:.{sig}g}")

_quantize_sigma = _quantize

class TaylorBasisSpec(make_dataclass("_TaylorBasisBase", [
    ("order", int), ("pde_order", int), ("sigma_b", float), ("rho", float),
    ("full_ids", tuple[tuple[int, ...], ...]),
    ("comp_ids", tuple[tuple[int, ...], ...]),
    ("full_idx", dict[tuple[int, ...], int]),
    ("comp_idx", dict[tuple[int, ...], int]),
    ("proj_mat", np.ndarray), ("b_norms", np.ndarray),
    ("parities", np.ndarray), ("degrees", np.ndarray), ("dim", int, 3),
], frozen=True)):
    """Canonical PDE-compressed :math:`d`-D Cartesian Taylor basis spec."""

    @property
    def n_full(self) -> int:
        """Number of uncompressed :math:`d`-D Taylor monomials."""
        return len(self.full_ids)
    @property
    def n_modes(self) -> int:
        """Number of PDE-compressed Taylor basis modes."""
        return len(self.comp_ids)

def _canonical_full_multi_indices(
    order: int, dim: int = 3
) -> tuple[tuple[int, ...], ...]:
    d = _check_taylor_dim(dim)
    if d == 1:
        return tuple((a,) for a in range(order + 1))
    if d == 2:
        return tuple((a, n - a) for n in range(order + 1) for a in range(n + 1))
    return tuple(
        (a, b, n - a - b)
        for n in range(order + 1) for a in range(n + 1) for b in range(n - a + 1)
    )

def _unpack_coords(
    dim: int, x: np.ndarray, y: np.ndarray | None = None,
    z: np.ndarray | None = None, *, label: str = "eval_basis",
) -> list[np.ndarray]:
    if dim == 1:
        return [np.asarray(x, float).ravel()]
    if (dim == 2 and y is None) or (dim == 3 and (y is None or z is None)):
        arr = np.asarray(x, float)
        if arr.ndim != 2 or arr.shape[1] != dim:
            raise ValueError(f"{dim}D {label} needs coords or (N, {dim})")
        return [arr[:, ax] for ax in range(dim)]
    cs = (x, y) if dim == 2 else (x, y, z)
    return [np.asarray(c, float).ravel() for c in cs]

def build_taylor_basis(
    order: int, *, pde_order: int = 2, sigma_b: float = 0.0,
    rho: float = DEFAULT_RHO, dim: int = 3,
) -> TaylorBasisSpec:
    """Return the cached canonical PDE-compressed :class:`TaylorBasisSpec`."""
    d, p, po = _check_taylor_dim(dim), int(order), int(pde_order)
    if p < 1 or po not in (0, 2, 4):
        raise ValueError(f"invalid order={order!r}, pde_order={pde_order!r}")
    sig, rf = _quantize_sigma(sigma_b), float(rho)
    if (hit := _POLY_CACHE.get(key := ("b", p, po, sig, rf, d))) is not None:
        return hit
    fids = _canonical_full_multi_indices(p, dim=d)
    cids = tuple(m for m in fids if m[d - 1] < po) if po in (2, 4) else fids
    fidx = {m: i for i, m in enumerate(fids)}
    cidx = {m: i for i, m in enumerate(cids)}
    nf, nc = len(fids), len(cids)
    proj = np.zeros((nf, nc))

    def _sh(mi: tuple[int, ...], ax: int, step: int) -> np.ndarray:
        nbr = list(mi)
        if ax >= 0:
            nbr[ax] += step
        nbr[d - 1] -= step
        return proj[fidx[tuple(nbr)]]

    if po == 0:
        np.fill_diagonal(proj, 1.0)
    else:
        sr2 = sig * rf * rf
        for mi in sorted(fids, key=lambda t: t[d - 1]):
            r = fidx[mi]
            if mi[d - 1] < po:
                proj[r, cidx[mi]] = 1.0
            elif po == 2:
                acc = -sum((_sh(mi, ax, 2) for ax in range(d - 1)), np.zeros(nc))
                proj[r] = acc + sr2 * _sh(mi, -1, 2) if sr2 != 0.0 else acc
            elif d >= 2:
                acc = -sum(
                    (2.0 * _sh(mi, ax, 2) + _sh(mi, ax, 4) for ax in range(d - 1)),
                    np.zeros(nc),
                )
                if d == 3:
                    acc -= 2.0 * proj[fidx[(mi[0] + 2, mi[1] + 2, mi[2] - 4)]]
                proj[r] = acc
    xi, wi = leggauss(max(p + 1, 4))
    u = (0.5 * xi) / rf
    phi = np.vstack([(u**k) / math.factorial(k) for k in range(p + 1)])
    g1d = (phi * (0.5 * wi)[None]) @ phi.T
    fi, bn = np.asarray(fids, np.int32), np.empty(nc)
    for mu in range(nc):
        nz = np.flatnonzero(proj[:, mu])
        cnz, gram = proj[nz, mu], g1d[np.ix_(fi[nz, 0], fi[nz, 0])]
        for ax in range(1, d):
            gram = gram * g1d[np.ix_(fi[nz, ax], fi[nz, ax])]
        bn[mu] = math.sqrt(max(float(cnz @ gram @ cnz), 1e-300))
    ci, pars = np.asarray(cids, np.int32), np.zeros(nc, np.int32)
    for ax in range(d):
        pars |= (ci[:, ax] & 1) << ax
    degs = np.sum(ci, axis=1).astype(np.int32)
    _freeze(proj, bn, pars, degs)
    res = TaylorBasisSpec(
        p, po, sig, rf, fids, cids, fidx, cidx, proj, bn, pars, degs, dim=d
    )
    return _cache_put(_POLY_CACHE, key, res)

def eval_taylor_basis(
    basis: Any, x: np.ndarray, y: np.ndarray | None = None,
    z: np.ndarray | None = None,
) -> np.ndarray:
    """Evaluate equilibrated PDE-compressed Taylor or Legendre basis."""
    tag = "so3" if getattr(basis, "is_so3", False) else getattr(
        basis, "basis_kind", "monomial"
    )
    if (tgt := _EVAL_DISPATCH.get(tag)) is not None:
        mod = importlib.import_module(f"volumential.fmm.taylor_m2l.{tgt[0]}")
        return getattr(mod, tgt[1])(basis, x, y, z)
    d, p = basis.dim, basis.order
    pows = [
        np.vstack([((c / basis.rho) ** k) / math.factorial(k) for k in range(p + 1)])
        for c in _unpack_coords(d, x, y, z, label="eval_taylor_basis")
    ]
    fi = np.asarray(basis.full_ids, np.int32)
    psi = pows[0][fi[:, 0]]
    for ax in range(1, d):
        psi = psi * pows[ax][fi[:, ax]]
    return np.ascontiguousarray((basis.proj_mat.T @ psi).T / basis.b_norms[None])

def walsh_hadamard(dim: int) -> np.ndarray:
    """Return the symmetric :math:`2^d \\times 2^d` :math:`B_d` Walsh--Hadamard."""
    d = _check_taylor_dim(dim)
    idx = np.arange(1 << d, dtype=np.int32)
    bits = idx[:, None] & idx[None]
    pop = sum(((bits >> ax) & 1 for ax in range(d)), np.zeros_like(bits))
    return np.where((pop & 1) == 0, 1.0, -1.0)

def walsh_hadamard_8() -> np.ndarray:
    """Return the symmetric 8x8 3D Walsh--Hadamard octant sign matrix."""
    return walsh_hadamard(3)

@lru_cache(maxsize=256)
def _build_full_binomial_shift_cached(
    order: int, rho: float, dim: int = 3
) -> np.ndarray:
    d, p, sc = _check_taylor_dim(dim), int(order), 0.25 / float(rho)
    s1 = np.zeros((p + 1, p + 1))
    for a in range(p + 1):
        for k in range(a + 1):
            s1[a, k] = (0.5**k) * (sc ** (a - k)) / math.factorial(a - k)
    fi = np.asarray(_canonical_full_multi_indices(p, dim=d), np.int32)
    sf = s1[fi[:, 0][:, None], fi[:, 0][None]]
    for ax in range(1, d):
        sf = sf * s1[fi[:, ax][:, None], fi[:, ax][None]]
    sf = np.ascontiguousarray(sf)
    _freeze(sf)
    return sf

def build_taylor_octant_m2m(
    order: int, *, pde_order: int = 2, sigma_child: float = 0.0,
    rho: float = DEFAULT_RHO, dim: int = 3,
) -> np.ndarray:
    """Return canonical ``(+,...,+)`` orthant M2M matrix :math:`T_{\\text{M2M}}`."""
    d, p, po = _check_taylor_dim(dim), int(order), int(pde_order)
    sc, rf = _quantize_sigma(sigma_child), float(rho)
    if (hit := _POLY_CACHE.get(key := ("m2m", p, po, sc, rf, d))) is not None:
        return hit.copy()
    bc = build_taylor_basis(p, pde_order=po, sigma_b=sc, rho=rf, dim=d)
    bp = build_taylor_basis(p, pde_order=po, sigma_b=4.0 * sc, rho=rf, dim=d)
    sf = _build_full_binomial_shift_cached(p, rf, d)
    cr = np.asarray([bc.full_idx[mi] for mi in bc.comp_ids], np.int32)
    t = np.ascontiguousarray(
        ((bp.proj_mat.T @ sf[:, cr]) / bp.b_norms[:, None]) * bc.b_norms[None]
    )
    _freeze(t)
    return _cache_put(_POLY_CACHE, key, t).copy()
def build_taylor_axis_swaps(
    order: int, *, pde_order: int = 2, sigma_b: float = 0.0,
    rho: float = DEFAULT_RHO, dim: int = 3,
) -> tuple[np.ndarray, ...]:
    """Return exact Cartesian axis-swap matrices for ``dim in (1, 2, 3)``."""
    d, p, po = _check_taylor_dim(dim), int(order), int(pde_order)
    if d == 1:
        return ()
    sig, rf = _quantize_sigma(sigma_b), float(rho)
    if (hit := _POLY_CACHE.get(key := ("sw", p, po, sig, rf, d))) is not None:
        return tuple(a.copy() for a in hit)
    bas = build_taylor_basis(p, pde_order=po, sigma_b=sig, rho=rf, dim=d)
    fidx, cids, inv_b = bas.full_idx, bas.comp_ids, 1.0 / bas.b_norms

    def _perm(pi: tuple[int, ...]) -> np.ndarray:
        rows = np.asarray([fidx[tuple(mi[i] for i in pi)] for mi in cids], np.int32)
        w = np.ascontiguousarray(
            (bas.proj_mat[rows].T * inv_b[:, None]) * bas.b_norms[None]
        )
        _freeze(w)
        return w

    sw = (w := _perm((1, 0)), w) if d == 2 else (
        w0 := _perm((2, 0, 1)), w1 := _perm((1, 2, 0)), w1, w0
    )
    return tuple(a.copy() for a in _cache_put(_POLY_CACHE, key, sw))
