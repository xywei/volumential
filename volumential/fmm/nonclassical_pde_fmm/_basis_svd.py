# SPDX-License-Identifier: MIT
"""Orthonormal PDE polynomial bases, face collocation, and B3 cone-SVD M2L."""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass
from functools import lru_cache
from typing import TYPE_CHECKING

import numpy as np
from numpy.polynomial.legendre import leggauss, legvander
from scipy.linalg import solve_triangular

from volumential.fmm.nonclassical_pde_fmm import _specs as _sp
from volumential.fmm.nonclassical_pde_fmm._specs import (
    DEFAULT_NAVIER_MU,
    DEFAULT_NAVIER_NU,
    NonClassicalPDESpec,
)


if TYPE_CHECKING:
    from volumential.fmm.taylor_m2l.legendre_basis import LegendreBasisSpec


_Off = tuple[int, int, int]
_S3_NONID: tuple[_Off, ...] = (
    (1, 0, 2), (0, 2, 1), (2, 1, 0), (1, 2, 0), (2, 0, 1),
)
_CONE_B3_MAPS: tuple[tuple[_Off, _Off], ...] = (
    ((0, 1, 2), (1, 1, 1)), ((0, 1, 2), (1, 1, -1)),
    ((0, 2, 1), (1, 1, 1)), ((0, 2, 1), (1, -1, 1)),
    ((2, 1, 0), (1, 1, 1)), ((2, 1, 0), (-1, 1, 1)),
)
_ORTHO_ORDERS: dict[str, _Off] = {
    "anisotropic_diffusion_3d": (7, 11, 16),
    "advection_diffusion_3d": (9, 14, 21),
}


def _parity_bits(ids: np.ndarray) -> np.ndarray:
    """Return 3-bit axis-parity codes for multi-index array ``(N, 3)``."""
    return (ids[:, 0] & 1) | ((ids[:, 1] & 1) << 1) | ((ids[:, 2] & 1) << 2)


def _parity_sign_vec(parities: np.ndarray, mask: int) -> np.ndarray:
    """Return ``+1/-1`` vector flipping modes whose parity intersects *mask*."""
    p = parities & mask
    return np.where(((p & 1) ^ ((p >> 1) & 1) ^ ((p >> 2) & 1)) != 0, -1.0, 1.0)


def _eval_basis_obj(
    basis_obj: LegendreBasisSpec | VectorLegendrePDEBasis, pts: np.ndarray
) -> np.ndarray:
    """Evaluate either a scalar or vector orthonormal PDE basis at *pts*."""
    if isinstance(basis_obj, VectorLegendrePDEBasis):
        return eval_navier_orthonormal_basis(basis_obj, pts)
    from volumential.fmm.taylor_m2l.legendre_basis import eval_legendre_basis

    return eval_legendre_basis(basis_obj, pts)


@dataclass(frozen=True)
class VectorLegendrePDEBasis:
    """Orthonormal 3D vector PDE-conforming Legendre basis on ``[-1/2, 1/2]^3``."""

    order: int
    n_components: int
    full_ids: tuple[_Off, ...]
    q_mat: np.ndarray
    mu: float
    nu: float

    @property
    def n_full_scalar(self) -> int:
        """Number of scalar degree-``p`` tensor Legendre modes."""
        return len(self.full_ids)

    @property
    def n_modes(self) -> int:
        """Number of orthonormal vector PDE-conforming basis modes."""
        return int(self.q_mat.shape[1])


@lru_cache(maxsize=32)
def build_navier_orthonormal_basis(
    order: int, *, mu: float = DEFAULT_NAVIER_MU, nu: float = DEFAULT_NAVIER_NU
) -> VectorLegendrePDEBasis:
    """Build and cache the strictly orthonormal 3D Navier Legendre basis."""
    p = int(order)
    if p < 1:
        raise ValueError(f"order must be >= 1, got {order!r}")
    mu_f, nu_f = float(mu), float(nu)
    lam_f = 2.0 * mu_f * nu_f / (1.0 - 2.0 * nu_f)
    from volumential.fmm.taylor_m2l.basis import _canonical_full_multi_indices
    from volumential.fmm.taylor_m2l.legendre_basis import (
        _qr_nullspace_trailing,
        legendre_diff_matrix_1d,
        legendre_diff_power_1d,
    )

    raw_ids = _canonical_full_multi_indices(p, dim=3)
    full_ids = tuple((int(a), int(b), int(g)) for a, b, g in raw_ids)
    ids, nf = np.asarray(full_ids, dtype=np.int32), len(full_ids)
    degs, pars = np.sum(ids, axis=1), _parity_bits(ids)
    d1, d2 = legendre_diff_matrix_1d(p), legendre_diff_power_1d(p, 2)
    eye = np.eye(p + 1, dtype=np.float64)

    def _blk(ci: int, cj: int, rix: np.ndarray, cix: np.ndarray) -> np.ndarray:
        """Assemble one ``(ci, cj)`` Navier differential operator sub-block."""
        acc = np.zeros((int(rix.size), int(cix.size)), dtype=np.float64)
        if acc.size:
            ri, ca = ids[rix], ids[cix]
            terms = (
                [(lam_f + mu_f, [d1 if a in (ci, cj) else eye for a in range(3)])]
                if ci != cj else [
                    ((2.0 * mu_f + lam_f) if ax == cj else mu_f,
                     [d2 if a == ax else eye for a in range(3)])
                    for ax in range(3)
                ]
            )
            for w, (m0, m1, m2) in terms:
                acc += w * (
                    m0[ri[:, 0, None], ca[None, :, 0]]
                    * m1[ri[:, 1, None], ca[None, :, 1]]
                    * m2[ri[:, 2, None], ca[None, :, 2]]
                )
        return acc

    q_mat, col_o = np.zeros((3 * nf, 3 * (p + 1) ** 2), dtype=np.float64), 0
    for code in range(8):
        c_ix = [np.flatnonzero(pars == (code ^ (1 << c))) for c in range(3)]
        r_ix = [np.flatnonzero((degs <= p - 2) & (pars == (code ^ (1 << c))))
                for c in range(3)]
        nb, mr = sum(x.size for x in c_ix), sum(x.size for x in r_ix)
        if nb <= mr:
            continue
        q_sec = np.eye(nb) if mr == 0 else _qr_nullspace_trailing(
            np.block([[_blk(i, j, r_ix[i], c_ix[j]) for j in range(3)]
                      for i in range(3)]), nb - mr,
        )
        q_mat[np.concatenate([c * nf + c_ix[c] for c in range(3)]),
              col_o : col_o + q_sec.shape[1]] = q_sec
        col_o += q_sec.shape[1]

    q_mat = np.ascontiguousarray(q_mat[:, :col_o], dtype=np.float64)
    q_mat.setflags(write=False)
    return VectorLegendrePDEBasis(p, 3, full_ids, q_mat, mu_f, nu_f)


def eval_navier_orthonormal_basis(
    basis: VectorLegendrePDEBasis, pts: np.ndarray
) -> np.ndarray:
    """Evaluate the orthonormal 3D Navier basis at dimensionless points."""
    u = np.asarray(pts, dtype=np.float64)
    if u.ndim != 2 or u.shape[1] != 3:
        raise ValueError(f"pts must have shape (N, 3), got {u.shape}")
    p, nf = basis.order, basis.n_full_scalar
    s2 = np.sqrt(2.0 * np.arange(p + 1, dtype=np.float64) + 1.0)
    vs = [legvander(2.0 * u[:, ax], p) * s2[None, :] for ax in range(3)]
    fi = np.asarray(basis.full_ids, dtype=np.int32)
    phi = vs[0][:, fi[:, 0]] * vs[1][:, fi[:, 1]] * vs[2][:, fi[:, 2]]
    out = np.stack(
        [phi @ basis.q_mat[c * nf : (c + 1) * nf, :] for c in range(3)], axis=1
    )
    return np.ascontiguousarray(out, dtype=np.float64)


def build_navier_all_orthant_m2m(basis: VectorLegendrePDEBasis) -> np.ndarray:
    """Return exact 8-orthant M2M matrices ``(8, n_modes, n_modes)``."""
    from volumential.fmm.taylor_m2l.legendre_basis import legendre_shift_matrix_1d

    p, nf, nm = basis.order, basis.n_full_scalar, basis.n_modes
    fi = np.asarray(basis.full_ids, dtype=np.int32)
    s, t0 = legendre_shift_matrix_1d(p, p, half_sign=1.0), np.zeros((nm, nm))
    for c in range(3):
        qc = basis.q_mat[c * nf : (c + 1) * nf, :]
        tc = np.zeros((p + 1, p + 1, p + 1, nm), dtype=np.float64)
        tc[fi[:, 0], fi[:, 1], fi[:, 2], :] = qc
        t = np.einsum("ai,bj,gk,abgm->ijkm", s, s, s, tc, optimize=True)
        t0 += qc.T @ t[fi[:, 0], fi[:, 1], fi[:, 2], :]
    pars = _extract_mode_parities(basis)
    assert pars is not None
    ds = [_parity_sign_vec(pars, o) for o in range(8)]
    return np.ascontiguousarray(
        np.stack([(t0 * d[:, None]) * d[None, :] for d in ds]), dtype=np.float64
    )


@dataclass(frozen=True)
class OrthonormalPDEBasis:
    """Unified wrapper over scalar and vector orthonormal PDE bases."""

    pde: NonClassicalPDESpec
    order: int
    box_extent: float
    target_basis: LegendreBasisSpec | VectorLegendrePDEBasis
    source_basis: LegendreBasisSpec | VectorLegendrePDEBasis

    @property
    def n_modes(self) -> int:
        """Number of target-side orthonormal PDE modes per box."""
        return int(self.target_basis.n_modes)

    @property
    def n_source_modes(self) -> int:
        """Number of source-side orthonormal PDE modes per box."""
        return int(self.source_basis.n_modes)

    @property
    def q_mat_target(self) -> np.ndarray:
        """Return orthonormal coefficient matrix ``Q`` of the target basis."""
        return self.target_basis.q_mat

    @property
    def q_mat_source(self) -> np.ndarray:
        """Return orthonormal coefficient matrix ``Q`` of the source basis."""
        return self.source_basis.q_mat

    def eval_target(self, pts: np.ndarray) -> np.ndarray:
        """Evaluate target basis at dimensionless coordinates ``(N, 3)``."""
        return _eval_basis_obj(self.target_basis, pts)

    def eval_source(self, pts: np.ndarray) -> np.ndarray:
        """Evaluate source basis at dimensionless coordinates ``(N, 3)``."""
        return _eval_basis_obj(self.source_basis, pts)


def build_orthonormal_pde_basis(
    pde: NonClassicalPDESpec, order: int, *, box_extent: float = 1.0
) -> OrthonormalPDEBasis:
    """Build the unified orthonormal PDE-conforming basis for *pde*."""
    p, be = int(order), float(box_extent)
    if pde.n_components == 3:
        vec = build_navier_orthonormal_basis(p, mu=pde.mu, nu=pde.nu)
        return OrthonormalPDEBasis(pde, p, be, vec, vec)
    assert pde.pde_terms_phys is not None
    from volumential.fmm.taylor_m2l.legendre_basis import (
        adjoint_pde_terms,
        build_legendre_pde_basis,
    )

    eff = 1.0 if pde.is_homogeneous else be
    tgt = build_legendre_pde_basis(
        p, pde_terms=pde.pde_terms_phys, box_extent=eff, dim=3
    )
    src = tgt if pde.is_self_adjoint else build_legendre_pde_basis(
        p, pde_terms=adjoint_pde_terms(pde.pde_terms_phys), box_extent=eff, dim=3
    )
    return OrthonormalPDEBasis(pde, p, be, tgt, src)


def _extract_mode_parities(
    basis_obj: LegendreBasisSpec | VectorLegendrePDEBasis,
) -> np.ndarray | None:
    """Return ``(n_modes,)`` 3-bit parity codes if *basis_obj* is full-parity."""
    if not isinstance(basis_obj, VectorLegendrePDEBasis):
        return (
            np.asarray(basis_obj.parities, dtype=np.int32)
            if basis_obj.has_full_orthant_parity else None
        )
    pars_s = _parity_bits(np.asarray(basis_obj.full_ids, dtype=np.int32))
    best, nf = np.argmax(np.abs(basis_obj.q_mat), axis=0), basis_obj.n_full_scalar
    return np.asarray(pars_s[best % nf] ^ (1 << (best // nf)), dtype=np.int32)


def _build_pde_collocation(
    basis_obj: LegendreBasisSpec | VectorLegendrePDEBasis, pde_order: int
) -> tuple[np.ndarray, np.ndarray]:
    """Return minimal well-conditioned face collocation ``(pts, V_pinv)``."""
    p, nm = int(basis_obj.order), basis_obj.n_modes
    mo = max(math.ceil(math.sqrt(((p + 1) ** 2) / 6.0)) + 1, 4)
    mi = max(math.ceil(math.sqrt(max((p - 1) ** 2, 1) / 6.0)) + 1, 3)
    cands = (
        [(mo + b, 0) for b in range(5)]
        + [(mo + 2, max(mo - 2, 3)), (mo + 3, max(mo - 1, 4))]
        if pde_order == 2 else [(mo + b, mi + b) for b in range(5)]
    )
    for m_out, m_in in cands:
        chunks = [
            np.roll(np.column_stack([np.full(ms * ms, sgn), g1, g2]), ax, axis=1)
            for ms, rad in ((m_out, 0.5), (m_in, 0.31)) if ms > 0
            for u in (rad * leggauss(ms)[0],)
            for g1, g2 in ((np.repeat(u, ms), np.tile(u, ms)),)
            for ax in range(3) for sgn in (-rad, rad)
        ]
        pts = np.ascontiguousarray(np.vstack(chunks), dtype=np.float64)
        vm = _eval_basis_obj(basis_obj, pts).reshape(-1, nm)
        if vm.shape[0] < nm:
            continue
        qm, rm = np.linalg.qr(vm, mode="reduced")
        sr = np.linalg.svd(rm, compute_uv=False)
        if sr.size == nm and float(sr[-1]) >= 1e-3 * max(float(sr[0]), 1e-300):
            return pts, np.ascontiguousarray(solve_triangular(rm, qm.T, lower=False))
    tg, wg = leggauss(p + 1)
    pts = np.ascontiguousarray(
        np.stack(np.meshgrid(0.5 * tg, 0.5 * tg, 0.5 * tg, indexing="ij"), -1)
        .reshape(-1, 3)
    )
    w3 = np.prod(np.meshgrid(0.5 * wg, 0.5 * wg, 0.5 * wg, indexing="ij"), 0).ravel()
    w_eff = np.repeat(w3, 3) if isinstance(basis_obj, VectorLegendrePDEBasis) else w3
    vm = _eval_basis_obj(basis_obj, pts).reshape(-1, nm)
    return pts, np.ascontiguousarray(vm.T * w_eff[None, :], dtype=np.float64)


def b3_canonical_orbit(offset: _Off) -> tuple[_Off, _Off, _Off]:
    """Map integer 3D offset to its canonical ``B3`` octahedral orbit."""
    dx, dy, dz = int(offset[0]), int(offset[1]), int(offset[2])
    av = (abs(dx), abs(dy), abs(dz))
    order = sorted((0, 1, 2), key=lambda i: (av[i], i))
    canon = (av[order[0]], av[order[1]], av[order[2]])
    perm = (order.index(0), order.index(1), order.index(2))
    sgns = (1 if dx >= 0 else -1, 1 if dy >= 0 else -1, 1 if dz >= 0 else -1)
    return canon, perm, sgns


def _classify_cone_3d(off: _Off) -> int:
    """Classify a 3D List-2 integer offset into one of 6 half-space cones."""
    dx, dy, dz = off
    adx, ady, adz = abs(dx), abs(dy), abs(dz)
    if adz >= ady and adz >= adx:
        return 0 if dz > 0 else 1
    return (2 if dy > 0 else 3) if ady >= adx else (4 if dx > 0 else 5)


def _cone_pullback_to_plus_z(off: _Off, cid: int) -> _Off:
    """Pull an offset in cone *cid* back into the closed ``+z`` cone."""
    p, s = _CONE_B3_MAPS[cid]
    return (s[p[0]] * off[p[0]], s[p[1]] * off[p[1]], s[p[2]] * off[p[2]])


def _svd_truncate_left(
    mat: np.ndarray, rel_tol: float, *, qr_compress: bool = False
) -> np.ndarray:
    """Return truncated left singular basis ``U[:, :r]`` for *mat*."""
    tgt = np.asarray(np.linalg.qr(mat.T, mode="r")).T if qr_compress else mat
    u_raw, sv, _ = np.linalg.svd(tgt, full_matrices=False)
    thr = rel_tol * max(float(sv[0]) if sv.size else 0.0, 1e-300)
    return np.ascontiguousarray(u_raw[:, : max(1, int(np.sum(sv > thr)))])


class _B3BasisRep:
    """Exact orthogonal ``B3`` representation on a parity-blocked basis."""

    def __init__(
        self, basis_obj: LegendreBasisSpec | VectorLegendrePDEBasis
    ) -> None:
        """Build orthogonal ``B3`` permutation/reflection operators."""
        parities = _extract_mode_parities(basis_obj)
        if parities is None:
            raise ValueError("B3 basis rep requires full 3-axis reflection parity")
        self.mode_parities = parities
        is_vec = isinstance(basis_obj, VectorLegendrePDEBasis)
        fids = tuple((int(a), int(b), int(g)) for a, b, g in basis_obj.full_ids)
        fidx, nf = {t: i for i, t in enumerate(fids)}, len(fids)
        q = np.asarray(basis_obj.q_mat, dtype=np.float64)
        self._u_perm: dict[_Off, np.ndarray] = {}
        for perm in _S3_NONID:
            ip = (perm.index(0), perm.index(1), perm.index(2))
            rm = np.array([fidx[(t[ip[0]], t[ip[1]], t[ip[2]])] for t in fids])
            if is_vec:
                rm = np.concatenate([perm[c] * nf + rm for c in range(3)])
            self._u_perm[perm] = np.ascontiguousarray(q.T @ q[rm, :])

    def _sdiag(self, signs: _Off) -> np.ndarray:
        """Return ``+1/-1`` diagonal vector for reflection *signs*."""
        m = (signs[0] < 0) | ((signs[1] < 0) << 1) | ((signs[2] < 0) << 2)
        return _parity_sign_vec(self.mode_parities, m)

    def apply_left(self, mat: np.ndarray, perm: _Off, signs: _Off) -> np.ndarray:
        """Compute ``U_g @ mat = D_signs @ U_perm @ mat``."""
        res = mat if perm == (0, 1, 2) else (self._u_perm[perm] @ mat)
        if signs != (1, 1, 1):
            res = res * self._sdiag(signs)[:, None]
        return np.ascontiguousarray(res)

    def apply_m2l(self, t_c: np.ndarray, perm: _Off, signs: _Off) -> np.ndarray:
        """Transform canonical M2L ``T(d0)`` to ``U_g T(d0) U_g^T``."""
        u = None if perm == (0, 1, 2) else self._u_perm[perm]
        out = t_c if u is None else (u @ t_c) @ u.T
        if signs != (1, 1, 1):
            d = self._sdiag(signs)
            out = (out * d[:, None]) * d[None, :]
        return np.ascontiguousarray(out, dtype=np.float64)


@dataclass(frozen=True)
class _ConeSVDM2L:
    """Compressed 6-cone SVD M2L operator for one half-space cone."""

    u_mat: np.ndarray
    v_mat: np.ndarray
    core_by_offset: dict[_Off, np.ndarray]
    rank_left: int
    rank_right: int


def _compress_cone_m2l_svd(
    t_dict: dict[_Off, np.ndarray], tol: float
) -> _ConeSVDM2L:
    """Compress all M2L matrices in one half-space cone via thin SVD."""
    keys = sorted(t_dict)
    ts = np.stack([t_dict[k] for k in keys], axis=0)
    _, nt, ns = ts.shape
    cut = 0.05 * float(tol)
    um = _svd_truncate_left(
        ts.transpose(1, 0, 2).reshape(nt, -1), cut, qr_compress=True
    )
    vm = _svd_truncate_left(
        ts.transpose(2, 0, 1).reshape(ns, -1), cut, qr_compress=True
    )
    cores = {k: np.ascontiguousarray((um.T @ t_dict[k]) @ vm) for k in keys}
    return _ConeSVDM2L(um, vm, cores, um.shape[1], vm.shape[1])


def select_orthonormal_order(pde: NonClassicalPDESpec, tol: float) -> int:
    """Return calibrated PDE-conforming orthonormal order *p* for *tol*."""
    return _sp._select_order(
        pde, tol, _ORTHO_ORDERS, (6, 10, 16), (9, 14, 19), (7, 10, 15)
    )


def _eval_collocation_m2l(
    pde: _sp.NonClassicalPDESpec, offsets: Sequence[_Off], pts_t: np.ndarray,
    pts_s: np.ndarray, w_t: np.ndarray, w_s_t: np.ndarray, box_extent: float,
) -> dict[_Off, np.ndarray]:
    """Build scalar (batched BLAS) or vector M2L matrices ``w_t G w_s_t``."""
    out: dict[_Off, np.ndarray] = {}
    if not offsets:
        return out
    be = float(box_extent)
    if pde.n_components > 1:
        ek = _sp._eval_kernel_block_matrix
        return {
            off: np.ascontiguousarray(
                (w_t @ ek(pde, be * (np.asarray(off, float)[None] + pts_t),
                          be * pts_s)) @ w_s_t
            )
            for off in offsets
        }
    rl, kt, ks, rr = w_t.shape[0], w_t.shape[1], w_s_t.shape[0], w_s_t.shape[1]
    csz = max(1, min(32, int(2_000_000 // max(kt * ks, 1))))
    oa, bd = np.asarray(offsets, dtype=np.float64), pts_t[:, None, :] - pts_s[None]
    for i0 in range(0, len(offsets), csz):
        i1 = min(len(offsets), i0 + csz)
        nb = i1 - i0
        gb = np.asarray(
            pde.kernel_eval(be * (oa[i0:i1, None, None, :] + bd[None])), float
        )
        tmp = (w_t @ gb.transpose(1, 0, 2).reshape(kt, nb * ks)).reshape(rl, nb, ks)
        cr3 = (tmp.transpose(1, 0, 2).reshape(nb * rl, ks) @ w_s_t).reshape(
            nb, rl, rr
        )
        for j in range(nb):
            out[offsets[i0 + j]] = np.ascontiguousarray(cr3[j])
    return out


def _collocation_pair(
    pde: _sp.NonClassicalPDESpec, basis: OrthonormalPDEBasis
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, bool]:
    """Return ``(pts_t, v_pinv_t, pts_s, v_pinv_s, same_basis)``."""
    pt, vt = _build_pde_collocation(basis.target_basis, pde.pde_order)
    if basis.source_basis is basis.target_basis:
        return pt, vt, pt, vt, True
    ps, vs = _build_pde_collocation(basis.source_basis, pde.pde_order)
    return pt, vt, ps, vs, False


def _build_m2l_dict_for_basis(
    pde: _sp.NonClassicalPDESpec, basis: OrthonormalPDEBasis,
    offsets: Sequence[_Off], box_extent: float, *,
    use_b3_orbits: bool = True, b3_rep: _B3BasisRep | None = None,
) -> tuple[dict[_Off, np.ndarray], int]:
    """Build exact M2L matrices in the orthonormal PDE basis."""
    pt, vt, ps, vs, same = _collocation_pair(pde, basis)
    vst, be = np.ascontiguousarray(vs.T), float(box_extent)
    if (
        use_b3_orbits and pde.is_isotropic and pde.is_self_adjoint and same
        and (_extract_mode_parities(basis.target_basis) is not None)
    ):
        b3 = _B3BasisRep(basis.target_basis) if b3_rep is None else b3_rep
        cmap = {o: b3_canonical_orbit(o) for o in offsets}
        cs = sorted({v[0] for v in cmap.values()})
        tc = _eval_collocation_m2l(pde, cs, pt, ps, vt, vst, be)
        out = {o: b3.apply_m2l(tc[c], p, s) for o, (c, p, s) in cmap.items()}
        return out, len(cs)
    use_sym, uniq, seen = pde.is_self_adjoint and same, [], set()
    for o in offsets:
        if not (use_sym and (-o[0], -o[1], -o[2]) in seen):
            seen.add(o)
            uniq.append(o)
    td = _eval_collocation_m2l(pde, uniq, pt, ps, vt, vst, be)
    if use_sym:
        for o in offsets:
            if o not in td:
                td[o] = np.ascontiguousarray(td[(-o[0], -o[1], -o[2])].T)
    return td, len(uniq)


def _build_cone_svd_b3_orbits(
    pde: _sp.NonClassicalPDESpec, basis: OrthonormalPDEBasis,
    offsets: Sequence[_Off], box_extent: float, tol: float,
) -> tuple[dict[int, _ConeSVDM2L], int]:
    """Build 6-cone SVD M2L operators for an isotropic PDE via 16 B3 orbits."""
    b3 = _B3BasisRep(basis.target_basis)
    coffs: dict[int, list[_Off]] = {}
    z_set: set[_Off] = set()
    for off in offsets:
        cid = _classify_cone_3d(off)
        coffs.setdefault(cid, []).append(off)
        z_set.add(_cone_pullback_to_plus_z(off, cid))
    tz, n_canon = _build_m2l_dict_for_basis(
        pde, basis, sorted(z_set), box_extent, use_b3_orbits=True, b3_rep=b3
    )
    cp0 = _compress_cone_m2l_svd(tz, tol)
    out: dict[int, _ConeSVDM2L] = {}
    for cid, olist in coffs.items():
        pc, sc = _CONE_B3_MAPS[cid]
        uc = cp0.u_mat if cid == 0 else b3.apply_left(cp0.u_mat, pc, sc)
        vc = cp0.v_mat if cid == 0 else b3.apply_left(cp0.v_mat, pc, sc)
        cm = {o: cp0.core_by_offset[_cone_pullback_to_plus_z(o, cid)] for o in olist}
        out[cid] = _ConeSVDM2L(uc, vc, cm, cp0.rank_left, cp0.rank_right)
    return out, n_canon


def _sample_cone_proxy_points(
    cone_offs: Sequence[_Off], n_modes: int, metric_inv: np.ndarray | None
) -> np.ndarray:
    """Generate Chebyshev-clustered proxy points spanning *cone_offs*."""
    oa = np.asarray(cone_offs, dtype=np.float64)
    dists = (
        np.linalg.norm(oa, axis=1) if metric_inv is None
        else np.sqrt(np.sum((oa @ metric_inv) * oa, axis=1))
    )
    order, no = np.argsort(dists, kind="stable"), len(cone_offs)
    nt = max(int(2.2 * n_modes) + 64, min(no * 2, 3 * n_modes + 128))
    nn, cnt = min(no, 36), np.full(no, max(1, nt // no), dtype=np.int64)
    cnt[:nn] += max(0, (nt - int(np.sum(cnt))) // max(nn, 1))
    chunks, seq = [], 1
    for ri in range(no):
        k, off = int(cnt[ri]), oa[int(order[ri])]
        dom = int(np.argmax(np.abs(off)))
        oth = [a for a in range(3) if a != dom]
        idx = np.arange(seq, seq + k, dtype=np.float64)
        seq += k
        t1 = -0.5 * np.cos(math.pi * np.mod(idx * 0.7548776662466927, 1.0))
        t2 = -0.5 * np.cos(math.pi * np.mod(idx * 0.5698402909980532, 1.0))
        loc, m6 = np.empty((k, 3)), np.arange(k) % 6
        for mask, ax, a1, a2 in (
            (m6 < 4, dom, oth[0], oth[1]), (m6 == 4, oth[0], dom, oth[1]),
            (m6 == 5, oth[1], dom, oth[0]),
        ):
            loc[mask, ax] = -0.5 if off[ax] >= 0.0 else 0.5
            loc[mask, a1], loc[mask, a2] = t1[mask], t2[mask]
        chunks.append(off[None] + loc)
    return np.ascontiguousarray(np.vstack(chunks), dtype=np.float64)


def _build_cone_svd_proxy_shell(
    pde: _sp.NonClassicalPDESpec, basis: OrthonormalPDEBasis,
    offsets: Sequence[_Off], box_extent: float, tol: float,
) -> tuple[dict[int, _ConeSVDM2L], int]:
    """Build 6-cone SVD M2L operators via proxy-shell range finder + BLAS."""
    be, ek = float(box_extent), _sp._eval_kernel_block_matrix
    pt, vt, ps, vs, same = _collocation_pair(pde, basis)
    coffs: dict[int, list[_Off]] = {}
    for off in offsets:
        coffs.setdefault(_classify_cone_3d(off), []).append(off)
    use_inv, u_inv = pde.is_inversion_symmetric() and same, None
    if use_inv:
        sgns = np.where(
            (np.sum(np.asarray(basis.target_basis.full_ids), 1) & 1) == 0, 1.0, -1.0
        )
        q = np.asarray(basis.target_basis.q_mat, dtype=np.float64)
        u_inv = np.ascontiguousarray(q.T @ (q * sgns[:, None]))
    out: dict[int, _ConeSVDM2L] = {}
    n_builds, cut = 0, 0.02 * float(tol)
    for cid, olist in sorted(coffs.items()):
        if use_inv and (cid & 1) and (cid - 1) in out:
            assert u_inv is not None
            pos = out[cid - 1]
            if all((-o[0], -o[1], -o[2]) in pos.core_by_offset for o in olist):
                out[cid] = _ConeSVDM2L(
                    np.ascontiguousarray(u_inv @ pos.u_mat),
                    np.ascontiguousarray(u_inv @ pos.v_mat),
                    {o: pos.core_by_offset[(-o[0], -o[1], -o[2])] for o in olist},
                    pos.rank_left, pos.rank_right,
                )
                continue
        y_s = _sample_cone_proxy_points(
            [(-o[0], -o[1], -o[2]) for o in olist], basis.n_modes, pde.metric_inv
        )
        um = _svd_truncate_left(vt @ ek(pde, be * pt, be * y_s), cut)
        if use_inv:
            assert u_inv is not None
            vm = np.ascontiguousarray(u_inv @ um)
        else:
            x_t = _sample_cone_proxy_points(
                olist, basis.n_source_modes, pde.metric_inv
            )
            vm = _svd_truncate_left(vs @ ek(pde, be * x_t, be * ps).T, cut)
        cm = _eval_collocation_m2l(
            pde, olist, pt, ps, np.ascontiguousarray(um.T @ vt),
            np.ascontiguousarray((vm.T @ vs).T), be,
        )
        n_builds += len(olist)
        out[cid] = _ConeSVDM2L(um, vm, cm, um.shape[1], vm.shape[1])
    return out, n_builds
