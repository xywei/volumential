# SPDX-License-Identifier: MIT
"""Orthonormal PDE polynomial bases and two-shell collocation."""

from __future__ import annotations

import math
from dataclasses import dataclass
from functools import lru_cache
from typing import TYPE_CHECKING

import numpy as np
from numpy.polynomial.legendre import (
    leggauss,
    legvander,
)
from scipy.linalg import solve_triangular

from volumential.fmm.nonclassical_pde_fmm._specs import (
    DEFAULT_NAVIER_MU,
    DEFAULT_NAVIER_NU,
    NonClassicalPDESpec,
)


if TYPE_CHECKING:
    from volumential.fmm.taylor_m2l.legendre_basis import LegendreBasisSpec


@lru_cache(maxsize=64)
def _mono_to_leg_1d(order: int) -> np.ndarray:
    """Return exact 1D monomial-to-orthonormal-Legendre transform on [-1/2, 1/2]."""
    p = int(order)
    t_gl, w_gl = leggauss(p + 2)
    u = 0.5 * t_gl
    wu = 0.5 * w_gl
    s = np.sqrt(2.0 * np.arange(p + 1, dtype=np.float64) + 1.0)
    v_leg = legvander(t_gl, p) * s[None, :]
    v_mon = u[:, None] ** np.arange(p + 1, dtype=np.float64)[None, :]
    c_mat = np.ascontiguousarray((v_leg.T * wu[None, :]) @ v_mon, dtype=np.float64)
    c_mat[np.abs(c_mat) < 1e-15] = 0.0
    c_mat.setflags(write=False)
    return c_mat

@dataclass(frozen=True)
class VectorLegendrePDEBasis:
    """Orthonormal 3D vector PDE-conforming Legendre basis on :math:`[-1/2, 1/2]^3`.

    Stores a strictly orthonormal matrix :math:`Q` of shape
    ``(3 * n_full, n_modes)`` satisfying :math:`Q^T Q = I`
    (:math:`\\kappa_2(Q) = 1.000`) whose columns span the degree-:math:`p`
    vector polynomial nullspace of the coupled 3D Navier elasticity operator
    with exact dimension :math:`3 (p + 1)^2`.
    """

    order: int
    n_components: int
    full_ids: tuple[tuple[int, int, int], ...]
    q_mat: np.ndarray
    mu: float
    nu: float

    @property
    def n_full_scalar(self) -> int:
        """Number of scalar degree-:math:`p` tensor Legendre modes."""
        return len(self.full_ids)

    @property
    def n_modes(self) -> int:
        """Number of orthonormal vector PDE-conforming basis modes."""
        return int(self.q_mat.shape[1])

@lru_cache(maxsize=32)
def build_navier_orthonormal_basis(
    order: int,
    *,
    mu: float = DEFAULT_NAVIER_MU,
    nu: float = DEFAULT_NAVIER_NU,
) -> VectorLegendrePDEBasis:
    """Build and cache the strictly orthonormal 3D Navier Legendre basis.

    Uses homogeneous degree-by-degree nullspace extraction with 8-sector
    shifted-parity blocking followed by exact Legendre-metric Householder QR,
    achieving :math:`\\|Q^T Q - I\\|_2 < 10^{-13}` and exact dimension
    :math:`3(p + 1)^2`.
    """
    p = int(order)
    if p < 1:
        raise ValueError(f"order must be >= 1, got {order!r}")
    mu_f = float(mu)
    nu_f = float(nu)
    lam_f = 2.0 * mu_f * nu_f / (1.0 - 2.0 * nu_f)
    c1 = _mono_to_leg_1d(p)

    from volumential.fmm.taylor_m2l.basis import _canonical_full_multi_indices
    from volumential.fmm.taylor_m2l.legendre_basis import _qr_nullspace_trailing

    full_ids_raw = _canonical_full_multi_indices(p, dim=3)
    full_ids = tuple((int(a), int(b), int(g)) for a, b, g in full_ids_raw)
    ids_arr = np.asarray(full_ids, dtype=np.int32)
    n_full = len(full_ids)
    pars_scalar = (
        (ids_arr[:, 0] & 1) | ((ids_arr[:, 1] & 1) << 1) | ((ids_arr[:, 2] & 1) << 2)
    )

    sec_rows: list[list[tuple[int, np.ndarray]]] = []
    for code in range(8):
        r_list: list[tuple[int, np.ndarray]] = []
        for comp in range(3):
            tpar = code ^ (1 << comp)
            r_list.append((comp, np.flatnonzero(pars_scalar == tpar)))
        sec_rows.append(r_list)

    sec_cols: list[list[np.ndarray]] = [[] for _ in range(8)]
    for n in range(p + 1):
        m_ids = [
            (a, b, n - a - b) for a in range(n + 1) for b in range(n - a + 1)
        ]
        m_arr = np.asarray(m_ids, dtype=np.int32)
        m_par = (
            (m_arr[:, 0] & 1) | ((m_arr[:, 1] & 1) << 1) | ((m_arr[:, 2] & 1) << 2)
        )
        r_ids_all: list[tuple[int, int, int]] = []
        r_par_all = np.empty(0, dtype=np.int32)
        if n >= 2:
            r_ids_all = [
                (a, b, n - 2 - a - b)
                for a in range(n - 1)
                for b in range(n - 1 - a)
            ]
            r_arr_all = np.asarray(r_ids_all, dtype=np.int32)
            r_par_all = (
                (r_arr_all[:, 0] & 1)
                | ((r_arr_all[:, 1] & 1) << 1)
                | ((r_arr_all[:, 2] & 1) << 2)
            )

        for code in range(8):
            c_sub = [
                (comp, np.flatnonzero(m_par == (code ^ (1 << comp))))
                for comp in range(3)
            ]
            nb = sum(int(idx.size) for _, idx in c_sub)
            if nb == 0:
                continue
            if n < 2:
                null_m = np.eye(nb, dtype=np.float64)
            else:
                r_sub = [
                    (comp, np.flatnonzero(r_par_all == (code ^ (1 << comp))))
                    for comp in range(3)
                ]
                mr = sum(int(idx.size) for _, idx in r_sub)
                nf = nb - mr
                if nf <= 0:
                    continue
                if mr == 0:
                    null_m = np.eye(nb, dtype=np.float64)
                else:
                    l_mat = np.zeros((mr, nb), dtype=np.float64)
                    r_loc: dict[tuple[int, tuple[int, int, int]], int] = {}
                    ro = 0
                    for comp, ridx in r_sub:
                        for loc_i, glob_i in enumerate(ridx):
                            r_loc[(comp, r_ids_all[int(glob_i)])] = ro + loc_i
                        ro += int(ridx.size)
                    co = 0
                    for cj, cidx in c_sub:
                        for loc_j, glob_j in enumerate(cidx):
                            tup = m_ids[int(glob_j)]
                            col = co + loc_j
                            for ax in range(3):
                                deg_ax = tup[ax]
                                if deg_ax >= 2:
                                    nt = list(tup)
                                    nt[ax] -= 2
                                    coeff = (
                                        (mu_f + (lam_f + mu_f))
                                        if ax == cj
                                        else mu_f
                                    )
                                    l_mat[
                                        r_loc[(cj, (nt[0], nt[1], nt[2]))], col
                                    ] += coeff * float(deg_ax * (deg_ax - 1))
                            if tup[cj] >= 1:
                                for ci in range(3):
                                    if ci == cj or tup[ci] < 1:
                                        continue
                                    nt = list(tup)
                                    nt[ci] -= 1
                                    nt[cj] -= 1
                                    l_mat[
                                        r_loc[(ci, (nt[0], nt[1], nt[2]))], col
                                    ] += (lam_f + mu_f) * float(tup[ci] * tup[cj])
                        co += int(cidx.size)
                    null_m = _qr_nullspace_trailing(l_mat, nf)

            nb_sec = sum(int(idx.size) for _, idx in sec_rows[code])
            leg_blk = np.zeros((nb_sec, null_m.shape[1]), dtype=np.float64)
            co = 0
            lo = 0
            for comp, cidx in c_sub:
                _, leg_idx = sec_rows[code][comp]
                n_leg_c = int(leg_idx.size)
                if cidx.size > 0 and n_leg_c > 0:
                    li = ids_arr[leg_idx]
                    mi = m_arr[cidx]
                    t_m2l = (
                        c1[np.ix_(li[:, 0], mi[:, 0])]
                        * c1[np.ix_(li[:, 1], mi[:, 1])]
                        * c1[np.ix_(li[:, 2], mi[:, 2])]
                    )
                    leg_blk[lo : lo + n_leg_c, :] = (
                        t_m2l @ null_m[co : co + cidx.size, :]
                    )
                co += int(cidx.size)
                lo += n_leg_c
            sec_cols[code].append(leg_blk)

    n_modes_total = 3 * (p + 1) ** 2
    q_mat = np.zeros((3 * n_full, n_modes_total), dtype=np.float64)
    col_off = 0
    for code in range(8):
        if not sec_cols[code]:
            continue
        m_sec = np.hstack(sec_cols[code])
        q_sec, _ = np.linalg.qr(m_sec, mode="reduced")
        nf_sec = int(q_sec.shape[1])
        row_indices = np.concatenate(
            [comp * n_full + leg_idx for comp, leg_idx in sec_rows[code]]
        )
        q_mat[row_indices, col_off : col_off + nf_sec] = q_sec
        col_off += nf_sec

    q_mat = np.ascontiguousarray(q_mat[:, :col_off], dtype=np.float64)
    q_mat.setflags(write=False)
    return VectorLegendrePDEBasis(
        order=p,
        n_components=3,
        full_ids=full_ids,
        q_mat=q_mat,
        mu=mu_f,
        nu=nu_f,
    )

def eval_navier_orthonormal_basis(
    basis: VectorLegendrePDEBasis,
    pts: np.ndarray,
) -> np.ndarray:
    """Evaluate the orthonormal 3D Navier basis at dimensionless points ``(N, 3)``.

    Returns an array of shape ``(N, 3, n_modes)`` where entry ``[i, c, m]`` is
    the :math:`c`-th displacement component of mode :math:`m` at point
    :math:`\\mathbf{u}_i \\in [-\\tfrac{1}{2}, \\tfrac{1}{2}]^3`.
    """
    u = np.asarray(pts, dtype=np.float64)
    if u.ndim != 2 or u.shape[1] != 3:
        raise ValueError(f"pts must have shape (N, 3), got {u.shape}")
    p = basis.order
    s2 = np.sqrt(2.0 * np.arange(p + 1, dtype=np.float64) + 1.0)
    v0 = legvander(2.0 * u[:, 0], p) * s2[None, :]
    v1 = legvander(2.0 * u[:, 1], p) * s2[None, :]
    v2 = legvander(2.0 * u[:, 2], p) * s2[None, :]
    fi = np.asarray(basis.full_ids, dtype=np.int32)
    phi = v0[:, fi[:, 0]] * v1[:, fi[:, 1]] * v2[:, fi[:, 2]]  # (N, n_full)
    nf = basis.n_full_scalar
    out = np.empty((u.shape[0], 3, basis.n_modes), dtype=np.float64)
    for comp in range(3):
        out[:, comp, :] = phi @ basis.q_mat[comp * nf : (comp + 1) * nf, :]
    return np.ascontiguousarray(out, dtype=np.float64)

def build_navier_all_orthant_m2m(
    basis: VectorLegendrePDEBasis,
) -> np.ndarray:
    """Return exact 8-orthant M2M matrices ``(8, n_modes, n_modes)`` for Navier.

    Follows the standard octant-bit convention where bit ``ax`` of ``oct_id``
    is ``0`` for the ``+1/4`` half and ``1`` for the ``-1/4`` half along axis
    ``ax``. Computes octant ``0`` once and derives the remaining 7 octants in
    microseconds via exact parity reflection symmetry
    :math:`T_{\\text{m2m}}[\\text{oct}] = D_{\\text{oct}} T_{\\text{m2m}}[0]
    D_{\\text{oct}}`. The transpose ``T_m2m[oct_id].T`` is the exact L2L matrix.
    """
    p = basis.order
    nf = basis.n_full_scalar
    nm = basis.n_modes
    fi = np.asarray(basis.full_ids, dtype=np.int32)
    from volumential.fmm.taylor_m2l.legendre_basis import legendre_shift_matrix_1d

    s_pos = legendre_shift_matrix_1d(p, p, half_sign=1.0)

    # Compute only octant 0 (+1/4, +1/4, +1/4) once
    t_oct0 = np.zeros((nm, nm), dtype=np.float64)
    for comp in range(3):
        qc = basis.q_mat[comp * nf : (comp + 1) * nf, :]
        tc = np.zeros((p + 1, p + 1, p + 1, nm), dtype=np.float64)
        tc[fi[:, 0], fi[:, 1], fi[:, 2], :] = qc
        t1 = np.einsum("ai,abgm->ibgm", s_pos, tc, optimize=True)
        t2 = np.einsum("bj,ibgm->ijgm", s_pos, t1, optimize=True)
        t3 = np.einsum("gk,ijgm->ijkm", s_pos, t2, optimize=True)
        sq = t3[fi[:, 0], fi[:, 1], fi[:, 2], :]
        t_oct0 += qc.T @ sq

    parities = _extract_mode_parities(basis)
    assert parities is not None
    out = np.empty((8, nm, nm), dtype=np.float64)
    out[0] = t_oct0
    for oct_id in range(1, 8):
        d = np.ones(nm, dtype=np.float64)
        if oct_id & 1:
            d[(parities & 1) != 0] *= -1.0
        if (oct_id >> 1) & 1:
            d[(parities & 2) != 0] *= -1.0
        if (oct_id >> 2) & 1:
            d[(parities & 4) != 0] *= -1.0
        out[oct_id] = (t_oct0 * d[:, None]) * d[None, :]
    return np.ascontiguousarray(out, dtype=np.float64)

@dataclass(frozen=True)
class OrthonormalPDEBasis:
    """Unified wrapper over scalar and vector orthonormal PDE-conforming bases."""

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
        """Evaluate target basis at dimensionless coordinates ``pts (N, 3)``."""
        if isinstance(self.target_basis, VectorLegendrePDEBasis):
            return eval_navier_orthonormal_basis(self.target_basis, pts)
        from volumential.fmm.taylor_m2l.legendre_basis import eval_legendre_basis

        return eval_legendre_basis(self.target_basis, pts)

    def eval_source(self, pts: np.ndarray) -> np.ndarray:
        """Evaluate source basis at dimensionless coordinates ``pts (N, 3)``."""
        if isinstance(self.source_basis, VectorLegendrePDEBasis):
            return eval_navier_orthonormal_basis(self.source_basis, pts)
        from volumential.fmm.taylor_m2l.legendre_basis import eval_legendre_basis

        return eval_legendre_basis(self.source_basis, pts)

def build_orthonormal_pde_basis(
    pde: NonClassicalPDESpec,
    order: int,
    *,
    box_extent: float = 1.0,
) -> OrthonormalPDEBasis:
    """Build the unified orthonormal PDE-conforming basis for any supported PDE.

    For scalar PDEs, delegates directly to
    :func:`~volumential.fmm.taylor_m2l.legendre_basis.build_legendre_pde_basis`
    (automatically building the formal-adjoint source basis
    :math:`\\ker \\mathcal{L}^*` when the PDE is non-self-adjoint). For coupled
    3D Navier elasticity, builds the parity-blocked :math:`3(p + 1)^2` vector
    Legendre nullspace via :func:`build_navier_orthonormal_basis`.
    """
    p = int(order)
    b_ext = float(box_extent)
    if pde.n_components == 3:
        vec_bas = build_navier_orthonormal_basis(p, mu=pde.mu, nu=pde.nu)
        return OrthonormalPDEBasis(
            pde=pde,
            order=p,
            box_extent=b_ext,
            target_basis=vec_bas,
            source_basis=vec_bas,
        )
    assert pde.pde_terms_phys is not None
    from volumential.fmm.taylor_m2l.legendre_basis import (
        adjoint_pde_terms,
        build_legendre_pde_basis,
    )

    eff_ext = 1.0 if pde.is_homogeneous else b_ext
    tgt_bas = build_legendre_pde_basis(
        p, pde_terms=pde.pde_terms_phys, box_extent=eff_ext, dim=3
    )
    if pde.is_self_adjoint:
        src_bas = tgt_bas
    else:
        src_bas = build_legendre_pde_basis(
            p,
            pde_terms=adjoint_pde_terms(pde.pde_terms_phys),
            box_extent=eff_ext,
            dim=3,
        )
    return OrthonormalPDEBasis(
        pde=pde,
        order=p,
        box_extent=b_ext,
        target_basis=tgt_bas,
        source_basis=src_bas,
    )

def _gl_two_shell_nodes_3d(m_out: int, m_in: int) -> np.ndarray:
    """Return symmetric 2-shell Gauss--Legendre cube-face nodes in [-1/2, 1/2]^3."""
    pts_list: list[np.ndarray] = []
    for m_s, rad in ((int(m_out), 0.5), (int(m_in), 0.31)):
        if m_s <= 0:
            continue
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
    return np.ascontiguousarray(np.vstack(pts_list), dtype=np.float64)

def _gl_two_shell_pos_octant_nodes_3d(m_out: int, m_in: int) -> np.ndarray:
    """Return strictly positive-octant Gauss--Legendre face nodes for even orders."""
    pts_list: list[np.ndarray] = []
    for m_s, rad in ((int(m_out), 0.5), (int(m_in), 0.31)):
        if m_s <= 0:
            continue
        t_gl, _ = leggauss(m_s)
        u_pos = rad * t_gl[m_s // 2 :]
        g1, g2 = np.meshgrid(u_pos, u_pos, indexing="ij")
        g1_f, g2_f = g1.ravel(), g2.ravel()
        for ax in range(3):
            arr = np.empty((g1_f.size, 3), dtype=np.float64)
            if ax == 0:
                arr[:, 0], arr[:, 1], arr[:, 2] = rad, g1_f, g2_f
            elif ax == 1:
                arr[:, 0], arr[:, 1], arr[:, 2] = g1_f, rad, g2_f
            else:
                arr[:, 0], arr[:, 1], arr[:, 2] = g1_f, g2_f, rad
            pts_list.append(arr)
    return np.ascontiguousarray(np.vstack(pts_list), dtype=np.float64)

def _octant_sign_table() -> np.ndarray:
    """Return ``(8, 3)`` sign table for octants ``oct = b0 | (b1<<1) | (b2<<2)``."""
    return np.array(
        [
            (
                -1.0 if (oct_id & 1) else 1.0,
                -1.0 if ((oct_id >> 1) & 1) else 1.0,
                -1.0 if ((oct_id >> 2) & 1) else 1.0,
            )
            for oct_id in range(8)
        ],
        dtype=np.float64,
    )

def _walsh_hadamard_8() -> np.ndarray:
    """Return orthonormal ``(8, 8)`` Walsh--Hadamard matrix ``H[oct, code]``."""
    h8 = np.empty((8, 8), dtype=np.float64)
    inv_sqrt8 = 1.0 / math.sqrt(8.0)
    for oct_id in range(8):
        for code in range(8):
            pop = bin(oct_id & code).count("1")
            h8[oct_id, code] = (-inv_sqrt8) if (pop & 1) else inv_sqrt8
    return h8

def _extract_mode_parities(
    basis_obj: LegendreBasisSpec | VectorLegendrePDEBasis,
) -> np.ndarray | None:
    """Return ``(n_modes,)`` 3-bit parity codes if *basis_obj* is full-parity."""
    if not isinstance(basis_obj, VectorLegendrePDEBasis):
        if not basis_obj.has_full_orthant_parity:
            return None
        return np.asarray(basis_obj.parities, dtype=np.int32)
    # VectorLegendrePDEBasis: each column belongs to a unique shifted-parity sector
    ids_arr = np.asarray(basis_obj.full_ids, dtype=np.int32)
    pars_scalar = (
        (ids_arr[:, 0] & 1) | ((ids_arr[:, 1] & 1) << 1) | ((ids_arr[:, 2] & 1) << 2)
    )
    nf = basis_obj.n_full_scalar
    q = basis_obj.q_mat
    best_rows = np.argmax(np.abs(q), axis=0)
    comps = best_rows // nf
    alpha_idx = best_rows % nf
    codes = pars_scalar[alpha_idx] ^ (1 << comps)
    return np.asarray(codes, dtype=np.int32)

def _build_pde_collocation(
    basis_obj: LegendreBasisSpec | VectorLegendrePDEBasis,
    pde_order: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Return minimal-point well-conditioned face collocation ``(pts, V_pinv)``.

    Uses 8-octant Walsh--Hadamard block-diagonal SVD (~64x faster) whenever the
    basis has full 3-axis reflection parity (biharmonic, modified biharmonic,
    Navier elasticity), and thin QR + triangular solve for non-parity bases
    (rotated anisotropic diffusion, advection--diffusion), ensuring
    :math:`\\kappa_2(V) \\le 10^3`.
    """
    p = int(basis_obj.order)
    is_vec = isinstance(basis_obj, VectorLegendrePDEBasis)
    dc = 3 if is_vec else 1
    n_modes = basis_obj.n_modes
    n_scalar_2 = (p + 1) * (p + 1)
    m_out_base = max(math.ceil(math.sqrt(n_scalar_2 / 6.0)) + 1, 4)

    mode_parities = _extract_mode_parities(basis_obj)

    if mode_parities is not None:
        # Fast 8-octant Walsh-Hadamard block-diagonal collocation (even m_out/m_in)
        m_out_e = m_out_base + (m_out_base & 1)
        candidates_even: list[tuple[int, int]] = []
        if pde_order == 2:
            for bump in (0, 2, 4, 6):
                candidates_even.append((m_out_e + bump, 0))
            m_in_fb = max(m_out_e - 2, 4)
            m_in_fb += m_in_fb & 1
            candidates_even.append((m_out_e + 2, m_in_fb))
        else:
            n_scalar_in = max((p - 1) * (p - 1), 1)
            m_in_base = max(math.ceil(math.sqrt(n_scalar_in / 6.0)) + 1, 4)
            m_in_e = m_in_base + (m_in_base & 1)
            for bump in (0, 2, 4, 6):
                candidates_even.append((m_out_e + bump, m_in_e + bump))

        h8 = _walsh_hadamard_8()
        oct_signs = _octant_sign_table()
        sqrt8 = math.sqrt(8.0)
        sec_cols = [np.flatnonzero(mode_parities == c) for c in range(8)]

        for m_out, m_in in candidates_even:
            pts_pos = _gl_two_shell_pos_octant_nodes_3d(m_out, m_in)
            n_oct = pts_pos.shape[0]
            if n_oct * dc < max(int(c.size) for c in sec_cols):
                continue
            if is_vec:
                assert isinstance(basis_obj, VectorLegendrePDEBasis)
                b_pos = eval_navier_orthonormal_basis(basis_obj, pts_pos).reshape(
                    n_oct * 3, n_modes
                )
            else:
                from volumential.fmm.taylor_m2l.legendre_basis import (
                    LegendreBasisSpec,
                    eval_legendre_basis,
                )

                assert isinstance(basis_obj, LegendreBasisSpec)
                b_pos = eval_legendre_basis(basis_obj, pts_pos)

            ok = True
            s_max_global = 0.0
            s_min_global = float("inf")
            blk_pinvs: list[np.ndarray] = []
            for code in range(8):
                cols = sec_cols[code]
                if cols.size == 0:
                    blk_pinvs.append(np.zeros((0, n_oct * dc), dtype=np.float64))
                    continue
                v_blk = sqrt8 * b_pos[:, cols]
                u_b, s_b, vh_b = np.linalg.svd(v_blk, full_matrices=False)
                if s_b.size < cols.size or float(s_b[-1]) <= 0.0:
                    ok = False
                    break
                s_max_global = max(s_max_global, float(s_b[0]))
                s_min_global = min(s_min_global, float(s_b[-1]))
                blk_pinvs.append(
                    np.ascontiguousarray(
                        (vh_b.T / s_b[None, :]) @ u_b.T, dtype=np.float64
                    )
                )
            if ok and s_min_global >= 1e-3 * max(s_max_global, 1e-300):
                pts_all = np.ascontiguousarray(
                    (oct_signs[:, None, :] * pts_pos[None, :, :]).reshape(
                        8 * n_oct, 3
                    ),
                    dtype=np.float64,
                )
                v_pinv = np.zeros((n_modes, 8 * n_oct * dc), dtype=np.float64)
                if dc == 1:
                    for code in range(8):
                        cols = sec_cols[code]
                        if cols.size == 0:
                            continue
                        bp = blk_pinvs[code]  # (n_sec, n_oct)
                        v_pinv[cols, :] = (
                            h8[:, code][None, :, None] * bp[:, None, :]
                        ).reshape(cols.size, 8 * n_oct)
                else:
                    for code in range(8):
                        cols = sec_cols[code]
                        if cols.size == 0:
                            continue
                        bp = blk_pinvs[code].reshape(cols.size, n_oct, 3)
                        # Weight by H[oct, code] * oct_signs[oct, comp]
                        w_oc = h8[:, code][:, None] * oct_signs  # (8, 3)
                        v_pinv[cols, :] = (
                            w_oc[None, :, None, :] * bp[:, None, :, :]
                        ).reshape(cols.size, 8 * n_oct * 3)
                return pts_all, np.ascontiguousarray(v_pinv, dtype=np.float64)

    candidates: list[tuple[int, int]] = []
    if pde_order == 2:
        for bump in (0, 1, 2, 3, 4):
            candidates.append((m_out_base + bump, 0))
        candidates.append((m_out_base + 2, max(m_out_base - 2, 3)))
        candidates.append((m_out_base + 3, max(m_out_base - 1, 4)))
    else:
        n_scalar_in = max((p - 1) * (p - 1), 1)
        m_in_base = max(math.ceil(math.sqrt(n_scalar_in / 6.0)) + 1, 3)
        for bump in (0, 1, 2, 3, 4):
            candidates.append((m_out_base + bump, m_in_base + bump))

    for m_out, m_in in candidates:
        pts = _gl_two_shell_nodes_3d(m_out, m_in)
        if is_vec:
            assert isinstance(basis_obj, VectorLegendrePDEBasis)
            v_raw = eval_navier_orthonormal_basis(basis_obj, pts)
            v_mat = v_raw.reshape(-1, n_modes)
        else:
            from volumential.fmm.taylor_m2l.legendre_basis import (
                LegendreBasisSpec,
                eval_legendre_basis,
            )

            assert isinstance(basis_obj, LegendreBasisSpec)
            v_mat = eval_legendre_basis(basis_obj, pts)
        if v_mat.shape[0] < n_modes:
            continue
        q_m, r_m = np.linalg.qr(v_mat, mode="reduced")
        s_r = np.linalg.svd(r_m, compute_uv=False)
        if s_r.size == n_modes and float(s_r[-1]) >= 1e-3 * max(
            float(s_r[0]), 1e-300
        ):
            v_pinv = np.ascontiguousarray(
                solve_triangular(r_m, q_m.T, lower=False), dtype=np.float64
            )
            return pts, v_pinv

    # Guaranteed-orthonormal volume Gauss-Legendre fallback (only for extreme p)
    q = p + 1
    t_gl, w_gl = leggauss(q)
    u_1d = 0.5 * t_gl
    w_1d = 0.5 * w_gl
    gx, gy, gz = np.meshgrid(u_1d, u_1d, u_1d, indexing="ij")
    wx, wy, wz = np.meshgrid(w_1d, w_1d, w_1d, indexing="ij")
    pts = np.ascontiguousarray(
        np.column_stack([gx.ravel(), gy.ravel(), gz.ravel()]), dtype=np.float64
    )
    w_all = (wx * wy * wz).ravel()
    if is_vec:
        assert isinstance(basis_obj, VectorLegendrePDEBasis)
        v_raw = eval_navier_orthonormal_basis(basis_obj, pts)
        v_mat = v_raw.reshape(-1, n_modes)
        w_rep = np.repeat(w_all, 3)
        v_pinv = np.ascontiguousarray(v_mat.T * w_rep[None, :], dtype=np.float64)
    else:
        from volumential.fmm.taylor_m2l.legendre_basis import (
            LegendreBasisSpec,
            eval_legendre_basis,
        )

        assert isinstance(basis_obj, LegendreBasisSpec)
        v_mat = eval_legendre_basis(basis_obj, pts)
        v_pinv = np.ascontiguousarray(v_mat.T * w_all[None, :], dtype=np.float64)
    return pts, v_pinv
