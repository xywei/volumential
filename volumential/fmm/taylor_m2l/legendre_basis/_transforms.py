# SPDX-License-Identifier: MIT
"""Orthogonal axis swaps, rectangular orthant M2M/L2L, and L_z decoupling."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from functools import lru_cache
from typing import Any

import numpy as np

from volumential.fmm.taylor_m2l import basis as _tb
from volumential.fmm.taylor_m2l.legendre_basis import (
    _ops_1d as _o1,
    _pde_basis as _pb,
)


_TR_CACHE: dict[tuple[Any, ...], Any] = {}

def _axis_swaps_for_key(
    p: int, d: int, po: int, sig: float, pde_key: Any
) -> tuple[np.ndarray, ...]:
    if d == 1:
        return ()
    ck = ("sw", p, d, po, sig, pde_key)
    if (hit := _TR_CACHE.get(ck)) is not None:
        return hit
    iso = pde_key is None
    b0 = _pb._build_legendre_basis_key(p, d, po, sig, None, pde_key)
    b1 = b0 if iso else _pb._build_legendre_basis_key(
        p, d, 0, 0.0, None, _o1._rotate_pde_terms(pde_key, 1, d)
    )
    q0, fi, fids = b0.q_mat, b0.full_idx, b0.full_ids
    if d == 2:
        w = np.ascontiguousarray(
            b1.q_mat.conj().T @ q0[[fi[(ay, ax)] for ax, ay in fids]]
        )
        wi = w if iso else np.ascontiguousarray(w.conj().T)
        res: tuple[np.ndarray, ...] = (w, wi)
    else:
        b2 = b0 if iso else _pb._build_legendre_basis_key(
            p, 3, 0, 0.0, None, _o1._rotate_pde_terms(pde_key, 2, 3)
        )
        w0 = np.ascontiguousarray(
            b1.q_mat.conj().T @ q0[[fi[(ay, az, ax)] for ax, ay, az in fids]]
        )
        w1 = np.ascontiguousarray(
            b2.q_mat.conj().T @ q0[[fi[(az, ax, ay)] for ax, ay, az in fids]]
        )
        res = (
            w0, w1, w1 if iso else np.ascontiguousarray(w0.conj().T),
            w0 if iso else np.ascontiguousarray(w1.conj().T),
        )
    _tb._freeze(*res)
    return _tb._cache_put(_TR_CACHE, ck, res)

def build_legendre_axis_swaps(
    order: int, *, pde_order: int = 2, sigma_b: float = 0.0,
    pde_terms: Mapping[tuple[int, ...], float | complex] | None = None,
    box_extent: float = 1.0, dim: int = 3,
) -> tuple[np.ndarray, ...]:
    """Return strictly unitary Legendre axis-swap matrices."""
    d, p = _tb._check_taylor_dim(dim), int(order)
    if pde_terms is not None:
        sc = _o1.normalize_pde_terms(pde_terms, dim=d, box_extent=box_extent)
        sw = _axis_swaps_for_key(p, d, 0, 0.0, _o1._quantize_pde_terms(sc, d))
    else:
        sw = _axis_swaps_for_key(
            p, d, int(pde_order), _tb._quantize_sigma(sigma_b), None
        )
    return tuple(a.copy() for a in sw)

def _compute_legendre_m2m_for_signs(
    bp: _o1.LegendreBasisSpec, bc: _o1.LegendreBasisSpec,
    half_signs: tuple[float, ...],
) -> np.ndarray:
    d = bp.dim
    if bc.dim != d or len(half_signs) != d:
        raise ValueError(f"dim mismatch: p={d}, c={bc.dim}, s={len(half_signs)}")
    pp, pc = bp.order, bc.order
    dt = np.complex128 if (bp.is_complex or bc.is_complex) else np.float64
    sa = [_o1.legendre_shift_matrix_1d(pc, pp, half_sign=s) for s in half_signs]
    fic, fip = np.asarray(bc.full_ids, np.int32), np.asarray(bp.full_ids, np.int32)
    t = np.zeros(((pc + 1,) * d) + (bc.n_modes,), dtype=dt)
    t[tuple(fic[:, ax] for ax in range(d))] = np.asarray(bc.q_mat.conj(), dtype=dt)
    for ax in range(d):
        t = np.moveaxis(np.tensordot(sa[ax], t, axes=([0], [ax])), 0, ax)
    return np.ascontiguousarray(
        np.asarray(bp.q_mat, dt).T @ t[tuple(fip[:, ax] for ax in range(d))], dt
    )

def build_legendre_all_orthant_m2m(
    basis_parent: _o1.LegendreBasisSpec, basis_child: _o1.LegendreBasisSpec,
) -> np.ndarray:
    """Return exact Legendre M2M matrices across all ``2**dim`` child orthants."""
    d = basis_parent.dim
    dt = np.complex128 if (
        basis_parent.is_complex or basis_child.is_complex
    ) else np.float64
    return np.ascontiguousarray([
        _compute_legendre_m2m_for_signs(
            basis_parent, basis_child,
            tuple(-1.0 if ((oid >> ax) & 1) else 1.0 for ax in range(d)),
        ) for oid in range(1 << d)
    ], dtype=dt)

def build_legendre_octant_m2m(
    order: int, *, order_child: int | None = None, pde_order: int = 2,
    sigma_child: float = 0.0,
    pde_terms_phys: Mapping[tuple[int, ...], float | complex] | None = None,
    box_extent_child: float = 1.0, dim: int = 3,
) -> np.ndarray:
    """Return canonical ``(+, ..., +)`` orthant Legendre M2M matrix."""
    d, pp = _tb._check_taylor_dim(dim), int(order)
    pc = pp if order_child is None else int(order_child)
    if pde_terms_phys is not None:
        be = float(box_extent_child)
        bc = _pb.build_legendre_basis(
            pc, pde_terms=pde_terms_phys, box_extent=be, dim=d
        )
        bp = _pb.build_legendre_basis(
            pp, pde_terms=pde_terms_phys, box_extent=2.0 * be, dim=d
        )
        return _compute_legendre_m2m_for_signs(bp, bc, (1.0,) * d)
    po, sc = int(pde_order), _tb._quantize_sigma(sigma_child)
    key = ("m2m", pp, pc, po, sc, d)
    if (hit := _TR_CACHE.get(key)) is not None:
        return hit.copy()
    bc = _pb._build_legendre_basis_key(pc, d, po, sc, None, None)
    bp = _pb._build_legendre_basis_key(
        pp, d, po, _tb._quantize_sigma(4.0 * sc), None, None
    )
    t = _compute_legendre_m2m_for_signs(bp, bc, (1.0,) * d)
    _tb._freeze(t)
    return _tb._cache_put(_TR_CACHE, key, t).copy()

@dataclass(frozen=True)
class LegendreLzDecoupling:
    """Exact :math:`L_z = x\\partial_y - y\\partial_x` azimuthal decoupling."""

    psi_mat: np.ndarray
    a_mat: np.ndarray
    mode_m: np.ndarray
    mode_cs: np.ndarray
    mode_pz: np.ndarray

@lru_cache(maxsize=64)
def build_legendre_lz_decoupling(
    order: int, *, pde_order: int = 2
) -> LegendreLzDecoupling:
    """Compute exact :math:`L_z` azimuthal eigenspace decoupling for 3D PDEs."""
    if pde_order not in (2, 4):
        raise ValueError(f"L_z decoupling needs pde_order in (2,4), got {pde_order}")
    p = int(order)
    bas = _pb.build_legendre_basis(p, pde_order=pde_order, sigma_b=0.0, dim=3)
    qm, qp, fids, fi = bas.q_mat, bas.parities, bas.full_ids, bas.full_idx
    d1, x1 = _o1.legendre_diff_matrix_1d(p), _o1.legendre_coord_matrix_1d(p)
    lzf = np.zeros_like(qm)
    for ri, (a, b, g) in enumerate(fids):
        for a2 in (a - 1, a + 1):
            if 0 <= a2 <= p and x1[a, a2] != 0.0:
                for b2 in range(b + 1, p - a2 - g + 1, 2):
                    lzf[ri] += x1[a, a2] * d1[b, b2] * qm[fi[(a2, b2, g)]]
        for b2 in (b - 1, b + 1):
            if 0 <= b2 <= p and x1[b, b2] != 0.0:
                for a2 in range(a + 1, p - b2 - g + 1, 2):
                    lzf[ri] -= x1[b, b2] * d1[a, a2] * qm[fi[(a2, b2, g)]]
    lz2 = (lzq := qm.T @ lzf) @ lzq
    pcols, pm, pcs, ppz = [], [], [], []
    for code in range(8):
        if (sec := np.flatnonzero(qp == code)).size == 0:
            continue
        px, py, pz = code & 1, (code >> 1) & 1, (code >> 2) & 1
        ms = lz2[np.ix_(sec, sec)]
        m0 = 0 if (px == 0 and py == 0) else (2 if px == py else 1)
        for m in range(m0, p + 1, 2):
            c2 = ((p - m - pz) // 2 + 1) if (p - m >= pz) else 0
            c4 = ((p - 2 - m - pz) // 2 + 1) if (
                pde_order == 4 and p - 2 - m >= pz
            ) else 0
            if (cnt := c2 + c4) > 0:
                _, _, vt = np.linalg.svd(ms + float(m * m) * np.eye(sec.size))
                pcols.append(qm[:, sec] @ vt[-cnt:].T)
                for dst, val in ((pm, m), (pcs, py), (ppz, pz)):
                    dst.extend([val] * cnt)
    psi = np.ascontiguousarray(np.hstack(pcols), float)
    am = np.ascontiguousarray(qm.T @ psi, float)
    arrs = tuple(np.ascontiguousarray(v, np.int32) for v in (pm, pcs, ppz))
    _tb._freeze(psi, am, *arrs)
    return LegendreLzDecoupling(psi, am, *arrs)
