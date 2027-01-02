# SPDX-License-Identifier: MIT
"""Orthonormal PDE-conforming Legendre basis construction and evaluation."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np
from numpy.polynomial.legendre import legvander
from scipy.linalg import lapack as scipy_lapack, qr as scipy_qr

from volumential.fmm.taylor_m2l import basis as _tb
from volumential.fmm.taylor_m2l.basis._polynomial import _unpack_coords
from volumential.fmm.taylor_m2l.legendre_basis import _ops_1d as _o1


_LEG_BASIS_CACHE: dict[tuple[Any, ...], _o1.LegendreBasisSpec] = {}

def _qr_nullspace_trailing(l_blk: np.ndarray, nf: int) -> np.ndarray:
    mr, nb, isc = int(l_blk.shape[0]), int(l_blk.shape[1]), np.iscomplexobj(l_blk)
    dt = np.complex128 if isc else float
    if mr == 0:
        return np.eye(nb, dtype=dt)
    rn = np.maximum(np.linalg.norm(l_blk, axis=1, keepdims=True), 1e-300)
    a_t = np.asfortranarray((l_blk / rn).conj().T, dtype=dt)
    hm, tau = scipy_qr(a_t, mode="raw", check_finite=False)[0]
    cr = np.zeros((nb, nf), dtype=dt, order="F")
    cr[mr:, :] = np.eye(nf, dtype=dt)
    fn: Any = scipy_lapack.get_lapack_funcs(
        "unmqr" if isc else "ormqr", (hm, tau, cr)
    )
    _, wr, _ = fn("L", "N", hm, tau, cr, lwork=-1)
    qn, _, info = fn("L", "N", hm, tau, cr, lwork=max(int(np.real(wr[0])), 1))
    if info != 0:
        return np.ascontiguousarray(
            np.linalg.qr(a_t, mode="complete")[0][:, mr:], dt
        )
    return np.ascontiguousarray(qn, dtype=dt)

def _align_constant_mode_first(q_blk: np.ndarray) -> np.ndarray:
    if not q_blk.shape[1]:
        return q_blk
    u = q_blk[0].conj().copy()
    if abs((nrm := float(np.linalg.norm(u))) - 1.0) > 1e-10:
        return q_blk
    ph = 1.0 if abs(u[0]) < 1e-30 else (u[0] / abs(u[0]))
    v = u.copy()
    v[0] = v[0] + ph * nrm
    if (vn2 := float(np.real(np.vdot(v, v)))) < 1e-30:
        out = q_blk.copy()
        out[:, 0] *= ph.conjugate()
        return out
    qr = q_blk - (2.0 / vn2) * np.outer(q_blk @ v, v.conj())
    if abs(qr[0, 0]) > 1e-30:
        qr[:, 0] *= np.conj(qr[0, 0]) / abs(qr[0, 0])
    qr[0, 0], qr[1:, 0], qr[0, 1:] = 1.0, 0.0, 0.0
    return qr

def _builtin_pde_terms(
    d: int, pde_order: int, sigma_b: float, shift_vec: tuple[complex, ...] | None,
) -> tuple[tuple[tuple[int, ...], complex], ...]:
    if pde_order == 2:
        t = [((0,) * d, complex(-sigma_b))] if sigma_b != 0.0 else []
        for ax in range(d):
            t.append((tuple(2 if i == ax else 0 for i in range(d)), 1.0 + 0.0j))
            if shift_vec is not None and shift_vec[ax] != 0.0:
                t.append((tuple(1 if i == ax else 0 for i in range(d)),
                          2.0 * complex(shift_vec[ax])))
        return tuple(t)
    return (
        *((tuple(4 if i == ax else 0 for i in range(d)), 1.0 + 0.0j)
          for ax in range(d)),
        *((tuple(2 if i in (a1, a2) else 0 for i in range(d)), 2.0 + 0.0j)
          for a1 in range(d) for a2 in range(a1 + 1, d)),
    )

def _assemble_general_pde_block_rows(
    ids_arr: np.ndarray, row_mask: np.ndarray, col_mask: np.ndarray,
    p: int, d: int, pde_terms_key: tuple[tuple[tuple[int, ...], complex], ...],
    is_complex: bool, *, normalize: bool = True,
) -> np.ndarray:
    dt = np.complex128 if is_complex else float
    mr, nb = int(row_mask.size), int(col_mask.size)
    lb = np.zeros((mr, nb), dtype=dt)
    if mr == 0 or nb == 0 or not pde_terms_key:
        return lb
    ri, ci = ids_arr[row_mask], ids_arr[col_mask]
    mmax = max(*(abs(c) for _, c in pde_terms_key), 1e-300)
    inv_s = (1.0 / mmax) if normalize else 1.0
    dp = {
        int(b): _o1.legendre_diff_power_1d(p, int(b))
        for beta, _ in pde_terms_key for b in beta if b > 0
    }
    nt = [(b, (c * inv_s) if is_complex else float(c.real * inv_s))
          for b, c in pde_terms_key]
    ch = max(1, 2_000_000 // max(nb, 1))
    for r0 in range(0, mr, ch):
        rs = ri[r0 : (r1 := min(mr, r0 + ch))]
        for beta, coeff in nt:
            term: Any = None
            for ax, ba in enumerate(beta):
                fac = (
                    (rs[:, ax : ax + 1] == ci[None, :, ax]).astype(float)
                    if ba == 0 else dp[ba][np.ix_(rs[:, ax], ci[:, ax])]
                )
                term = fac if term is None else (term * fac)
            lb[r0:r1] += coeff * term
    return lb

def _build_legendre_basis_key(
    p: int, d: int, pde_order: int, sigma_key: float,
    shift_key: tuple[complex, ...] | None,
    pde_terms_key: tuple[tuple[tuple[int, ...], complex], ...] | None,
) -> _o1.LegendreBasisSpec:
    key = (p, d, pde_order, sigma_key, shift_key, pde_terms_key)
    if (hit := _LEG_BASIS_CACHE.get(key)) is not None:
        return hit
    if pde_terms_key is not None:
        td = dict(pde_terms_key)
        po = _o1.pde_order_from_terms(td)
        sa, fm = _o1.detect_pde_parity_axes(td, d)
        tk, norm_r = pde_terms_key, True
        isc = any(abs(c.imag) > 0 for _, c in pde_terms_key)
        align_c = fm == 0 and abs(td.get((0,) * d, 0.0j)) == 0.0
    else:
        po, fm, norm_r = pde_order, 0, False
        isc = shift_key is not None and any(abs(c.imag) > 0 for c in shift_key)
        if po == 0 or p < po:
            sa, tk = tuple(range(d)), ()
        else:
            sa = tuple(a for a in range(d) if shift_key is None or shift_key[a] == 0)
            tk = _builtin_pde_terms(d, po, sigma_key, shift_key)
        align_c = sigma_key == 0.0 and shift_key is None
    fids = _tb._canonical_full_multi_indices(p, dim=d)
    fidx, ia = {m: i for i, m in enumerate(fids)}, np.asarray(fids, np.int32)
    df, nf_all = np.sum(ia, axis=1).astype(np.int32), len(fids)
    dt = np.complex128 if isc else float
    if po == 0 or p < po:
        qm, qd, nm = np.eye(nf_all, dtype=dt), df, nf_all
        qp = np.zeros(nf_all, np.int32)
        for ax in sa:
            qp |= (ia[:, ax] & 1) << ax
    else:
        blk = np.zeros(nf_all, np.int32)
        for bi, ax in enumerate(sa):
            blk |= (ia[:, ax] & 1) << bi
        nm = int(np.sum(df > p - po))
        qm = np.zeros((nf_all, nm), dt)
        qp, qd, co = np.zeros(nm, np.int32), np.zeros(nm, np.int32), 0
        for code in range(1 << len(sa)):
            cm = np.flatnonzero(blk == code)
            rp = np.flatnonzero(blk == (code ^ fm))
            rm = rp[df[rp] <= p - po]
            if (nf := int(cm.size) - int(rm.size)) <= 0:
                continue
            if rm.size == 0:
                qb = np.eye(int(cm.size), dtype=dt)
            else:
                lb = _assemble_general_pde_block_rows(
                    ia, rm, cm, p, d, tk, isc, normalize=norm_r
                )
                qb = _qr_nullspace_trailing(lb, nf)
                if align_c and code == 0 and int(cm[0]) == 0:
                    qb = _align_constant_mode_first(qb)
            qm[cm, co : co + nf] = qb
            qp[co : co + nf] = sum(
                (1 << ax) for bi, ax in enumerate(sa) if (code >> bi) & 1
            )
            cd = df[cm]
            for j in range(nf):
                nz = np.abs(qb[:, j]) > 1e-12
                qd[co + j] = int(np.max(cd[nz])) if np.any(nz) else 0
            co += nf
    bn = np.ones(nm)
    _tb._freeze(qm, qp, qd, bn)
    res = _o1.LegendreBasisSpec(
        p, int(po), sigma_key, shift_key, fids, fidx, qm, qp, qd, bn,
        is_complex=isc, dim=d, pde_terms=pde_terms_key, parity_axes=sa,
    )
    return _tb._cache_put(_LEG_BASIS_CACHE, key, res)

def build_legendre_basis(
    order: int, *, pde_order: int = 2, sigma_b: float = 0.0,
    shift_vec: Sequence[float | complex] | None = None,
    pde_terms: Mapping[tuple[int, ...], float | complex] | None = None,
    box_extent: float = 1.0, dim: int = 3,
) -> _o1.LegendreBasisSpec:
    """Return the cached orthonormal PDE-conforming :class:`LegendreBasisSpec`."""
    d, p = _tb._check_taylor_dim(dim), int(order)
    if p < 1:
        raise ValueError(f"order must be >= 1, got {order!r}")
    if pde_terms is not None:
        sc = _o1.normalize_pde_terms(pde_terms, dim=d, box_extent=box_extent)
        return _build_legendre_basis_key(
            p, d, 0, 0.0, None, _o1._quantize_pde_terms(sc, d)
        )
    if int(pde_order) not in (0, 2, 4):
        raise ValueError(f"pde_order must be 0, 2, or 4, got {pde_order!r}")
    if (sk := _o1._quantize_shift_vec(shift_vec, d)) is not None and pde_order != 2:
        raise ValueError("shift_vec is only supported for pde_order=2")
    return _build_legendre_basis_key(
        p, d, int(pde_order), _tb._quantize_sigma(sigma_b), sk, None
    )

def build_legendre_pde_basis(
    order: int, *,
    pde_terms: Mapping[tuple[int, ...], float | complex] | None = None,
    pde_expr: Any = None, diff_vars: Sequence[Any] | None = None,
    params: Mapping[Any, float | complex] | None = None, box_extent: float = 1.0,
    pde_order: int = 2, sigma_b: float = 0.0,
    shift_vec: Sequence[float | complex] | None = None, dim: int | None = None,
) -> _o1.LegendreBasisSpec:
    """Build an orthonormal PDE-conforming :class:`LegendreBasisSpec`."""
    if pde_terms is not None and pde_expr is not None:
        raise ValueError("Specify at most one of pde_terms or pde_expr")
    res, di = None, dim
    if pde_expr is not None:
        res = _o1.parse_symbolic_pde(
            pde_expr, diff_vars, box_extent=box_extent, params=params
        )
        di = di or (len(next(iter(res))) if res else (
            len(diff_vars) if diff_vars is not None
            else int(getattr(pde_expr, "dim", 3))
        ))
    elif pde_terms is not None:
        res = _o1.normalize_pde_terms(pde_terms, dim=di, box_extent=box_extent)
        di = di or (len(next(iter(src))) if (src := res or pde_terms) else 3)
    elif di is None:
        di = 3 if shift_vec is None else len(shift_vec)
    d = _tb._check_taylor_dim(di)
    return (
        build_legendre_basis(order, pde_terms=res, box_extent=1.0, dim=d)
        if res is not None else build_legendre_basis(
            order, pde_order=pde_order, sigma_b=sigma_b, shift_vec=shift_vec, dim=d
        )
    )

def eval_legendre_basis(
    basis: _o1.LegendreBasisSpec, x: np.ndarray, y: np.ndarray | None = None,
    z: np.ndarray | None = None,
) -> np.ndarray:
    """Evaluate orthonormal PDE-conforming Legendre basis :math:`B(\\mathbf{u})`."""
    d, p = basis.dim, basis.order
    s2 = np.sqrt(2.0 * np.arange(p + 1, dtype=float) + 1.0)
    va = [
        legvander(2.0 * c, p) * s2[None]
        for c in _unpack_coords(d, x, y, z, label="eval_legendre_basis")
    ]
    fi = np.asarray(basis.full_ids, np.int32)
    phi = va[0][:, fi[:, 0]]
    for ax in range(1, d):
        phi = phi * va[ax][:, fi[:, ax]]
    return np.ascontiguousarray(phi @ basis.q_mat)
