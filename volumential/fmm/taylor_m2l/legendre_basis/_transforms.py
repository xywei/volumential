# SPDX-License-Identifier: MIT
"""Orthogonal axis swaps, rectangular orthant M2M/L2L, and L_z decoupling."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from functools import lru_cache

import numpy as np

from volumential.fmm.taylor_m2l.basis import _check_taylor_dim, _quantize_sigma
from volumential.fmm.taylor_m2l.legendre_basis._ops_1d import (
    LegendreBasisSpec,
    _quantize_pde_terms,
    _rotate_pde_terms,
    legendre_coord_matrix_1d,
    legendre_diff_matrix_1d,
    legendre_shift_matrix_1d,
    normalize_pde_terms,
)
from volumential.fmm.taylor_m2l.legendre_basis._pde_basis import (
    _build_legendre_basis_cached,
    _build_legendre_basis_general_cached,
    build_legendre_basis,
)


# ---------------------------------------------------------------------------
# 3. Strictly Orthogonal Axis Swaps & Rectangular Orthant M2M / L2L
# ---------------------------------------------------------------------------


@lru_cache(maxsize=256)
def _build_legendre_axis_swaps_cached(
    order: int, pde_order: int, sigma_key: float, dim: int = 3
) -> tuple[np.ndarray, ...]:
    """Build and cache strictly orthogonal Legendre axis-swap matrices."""
    d = _check_taylor_dim(dim)
    if d == 1:
        return ()
    basis = _build_legendre_basis_cached(order, pde_order, sigma_key, None, d)
    q_mat = basis.q_mat
    full_idx = basis.full_idx
    full_ids = basis.full_ids

    if d == 2:
        perm_y2x = np.asarray(
            [full_idx[(ay, ax)] for (ax, ay) in full_ids], dtype=np.int32
        )
        w_y2x = np.ascontiguousarray(q_mat.conj().T @ q_mat[perm_y2x, :])
        w_y2x.setflags(write=False)
        return (w_y2x, w_y2x)

    # 3D cyclic permutations:
    #   z2y: (x', y', z') = (z, x, y) => Phi(z, x, y)[a,b,g] = Phi(x, y, z)[b,g,a]
    #   z2x: (x', y', z') = (y, z, x) => Phi(y, z, x)[a,b,g] = Phi(x, y, z)[g,a,b]
    perm_z2y = np.asarray(
        [full_idx[(ay, az, ax)] for (ax, ay, az) in full_ids], dtype=np.int32
    )
    perm_z2x = np.asarray(
        [full_idx[(az, ax, ay)] for (ax, ay, az) in full_ids], dtype=np.int32
    )
    w_z2y = np.ascontiguousarray(q_mat.conj().T @ q_mat[perm_z2y, :])
    w_z2x = np.ascontiguousarray(q_mat.conj().T @ q_mat[perm_z2x, :])
    for arr in (w_z2y, w_z2x):
        arr.setflags(write=False)
    return (w_z2y, w_z2x, w_z2x, w_z2y)


@lru_cache(maxsize=256)
def _build_legendre_axis_swaps_general_cached(
    order: int,
    pde_terms_key: tuple[tuple[tuple[int, ...], complex], ...],
    dim: int = 3,
) -> tuple[np.ndarray, ...]:
    """Build strictly unitary Legendre axis-swap matrices mapping a general
    (possibly anisotropic) PDE basis to its rotated per-axis cone bases.
    """
    d = _check_taylor_dim(dim)
    if d == 1:
        return ()
    bas0 = _build_legendre_basis_general_cached(order, pde_terms_key, d)
    q0 = bas0.q_mat
    full_idx = bas0.full_idx
    full_ids = bas0.full_ids

    if d == 2:
        terms_1 = _rotate_pde_terms(pde_terms_key, 1, 2)
        bas1 = _build_legendre_basis_general_cached(order, terms_1, 2)
        perm_y2x = np.asarray(
            [full_idx[(ay, ax)] for (ax, ay) in full_ids], dtype=np.int32
        )
        w_y2x = np.ascontiguousarray(bas1.q_mat.conj().T @ q0[perm_y2x, :])
        w_x2y = np.ascontiguousarray(w_y2x.conj().T)
        w_y2x.setflags(write=False)
        w_x2y.setflags(write=False)
        return (w_y2x, w_x2y)

    terms_1 = _rotate_pde_terms(pde_terms_key, 1, 3)
    terms_2 = _rotate_pde_terms(pde_terms_key, 2, 3)
    bas1 = _build_legendre_basis_general_cached(order, terms_1, 3)
    bas2 = _build_legendre_basis_general_cached(order, terms_2, 3)
    perm_z2y = np.asarray(
        [full_idx[(ay, az, ax)] for (ax, ay, az) in full_ids], dtype=np.int32
    )
    perm_z2x = np.asarray(
        [full_idx[(az, ax, ay)] for (ax, ay, az) in full_ids], dtype=np.int32
    )
    w_z2y = np.ascontiguousarray(bas1.q_mat.conj().T @ q0[perm_z2y, :])
    w_z2x = np.ascontiguousarray(bas2.q_mat.conj().T @ q0[perm_z2x, :])
    w_y2z = np.ascontiguousarray(w_z2y.conj().T)
    w_x2z = np.ascontiguousarray(w_z2x.conj().T)
    for arr in (w_z2y, w_z2x, w_y2z, w_x2z):
        arr.setflags(write=False)
    return (w_z2y, w_z2x, w_y2z, w_x2z)


def build_legendre_axis_swaps(
    order: int,
    *,
    pde_order: int = 2,
    sigma_b: float = 0.0,
    pde_terms: Mapping[tuple[int, ...], float | complex] | None = None,
    box_extent: float = 1.0,
    dim: int = 3,
) -> tuple[np.ndarray, ...]:
    """Return strictly unitary Legendre axis-swap matrices satisfying
    :math:`W^H W = I` to machine precision even at :math:`p = 48` and for
    anisotropic constant-coefficient PDEs.
    """
    d = _check_taylor_dim(dim)
    if pde_terms is not None:
        scaled = normalize_pde_terms(pde_terms, dim=d, box_extent=box_extent)
        terms_key = _quantize_pde_terms(scaled, d)
        swaps = _build_legendre_axis_swaps_general_cached(int(order), terms_key, d)
        return tuple(arr.copy() for arr in swaps)
    swaps = _build_legendre_axis_swaps_cached(
        int(order), int(pde_order), _quantize_sigma(sigma_b), d
    )
    return tuple(arr.copy() for arr in swaps)


def _compute_legendre_m2m_for_signs(
    basis_parent: LegendreBasisSpec,
    basis_child: LegendreBasisSpec,
    half_signs: tuple[float, ...],
) -> np.ndarray:
    """Compute exact Legendre M2M matrix ``(n_modes_parent, n_modes_child)``
    for one child orthant specified by *half_signs* in ``{-1.0, +1.0}^d``.

    Satisfies ``T_l2l = T_m2m.T`` (exact for both real and complex bases via
    ``T_m2m = Q_parent.T @ S_full.T @ Q_child.conj()``).
    """
    d = basis_parent.dim
    if basis_child.dim != d or len(half_signs) != d:
        raise ValueError(
            f"dimension mismatch: parent={d}, child={basis_child.dim}, "
            f"half_signs={len(half_signs)}"
        )
    pp = basis_parent.order
    pc = basis_child.order
    is_cplx = basis_parent.is_complex or basis_child.is_complex
    dt = np.complex128 if is_cplx else np.float64
    s_axes = [legendre_shift_matrix_1d(pc, pp, half_sign=s) for s in half_signs]

    qc_conj = np.asarray(basis_child.q_mat.conj(), dtype=dt)
    qp = np.asarray(basis_parent.q_mat, dtype=dt)
    n_mc = basis_child.n_modes
    fi_c = np.asarray(basis_child.full_ids, dtype=np.int32)
    fi_p = np.asarray(basis_parent.full_ids, dtype=np.int32)

    if d == 1:
        sq = s_axes[0].T @ qc_conj
        t_m2m = qp.T @ sq
    elif d == 2:
        tc = np.zeros((pc + 1, pc + 1, n_mc), dtype=dt)
        tc[fi_c[:, 0], fi_c[:, 1], :] = qc_conj
        t1 = np.einsum("ai,abm->ibm", s_axes[0], tc, optimize=True)
        t2 = np.einsum("bj,ibm->ijm", s_axes[1], t1, optimize=True)
        sq = t2[fi_p[:, 0], fi_p[:, 1], :]
        t_m2m = qp.T @ sq
    else:
        tc = np.zeros((pc + 1, pc + 1, pc + 1, n_mc), dtype=dt)
        tc[fi_c[:, 0], fi_c[:, 1], fi_c[:, 2], :] = qc_conj
        t1 = np.einsum("ai,abgm->ibgm", s_axes[0], tc, optimize=True)
        t2 = np.einsum("bj,ibgm->ijgm", s_axes[1], t1, optimize=True)
        t3 = np.einsum("gk,ijgm->ijkm", s_axes[2], t2, optimize=True)
        sq = t3[fi_p[:, 0], fi_p[:, 1], fi_p[:, 2], :]
        t_m2m = qp.T @ sq
    return np.ascontiguousarray(t_m2m, dtype=dt)


def build_legendre_all_orthant_m2m(
    basis_parent: LegendreBasisSpec,
    basis_child: LegendreBasisSpec,
) -> np.ndarray:
    """Return exact Legendre M2M matrices of shape
    ``(2**dim, n_modes_parent, n_modes_child)`` across all child orthants.

    Follows the FMM octant-bit convention where bit ``ax`` of ``oct_id`` is
    ``0`` for the ``+1/4`` half and ``1`` for the ``-1/4`` half along axis
    ``ax``. Used as the general M2M/L2L fallback whenever mixed derivatives
    or convection break full :math:`B_d` orthant reflection parity.
    """
    d = basis_parent.dim
    n_orth = 1 << d
    is_cplx = basis_parent.is_complex or basis_child.is_complex
    dt = np.complex128 if is_cplx else np.float64
    out = np.empty((n_orth, basis_parent.n_modes, basis_child.n_modes), dtype=dt)
    for oct_id in range(n_orth):
        signs = tuple(-1.0 if ((oct_id >> ax) & 1) else 1.0 for ax in range(d))
        out[oct_id] = _compute_legendre_m2m_for_signs(
            basis_parent, basis_child, signs
        )
    return np.ascontiguousarray(out, dtype=dt)


@lru_cache(maxsize=256)
def _build_legendre_octant_m2m_cached(
    order_parent: int,
    order_child: int,
    pde_order: int,
    sigma_child_key: float,
    dim: int = 3,
) -> np.ndarray:
    """Build and cache canonical ``(+, ..., +)`` orthant Legendre M2M matrix
    ``T_m2m`` of shape ``(n_modes_parent, n_modes_child)`` (``L2L = T_m2m.T``).

    Supports both uniform orders (``order_parent == order_child``) and
    rectangular per-level adaptive orders (``order_parent != order_child``)
    via fast separable 1D tensor contractions.
    """
    d = _check_taylor_dim(dim)
    pp = int(order_parent)
    pc = int(order_child)
    basis_c = _build_legendre_basis_cached(pc, pde_order, sigma_child_key, None, d)
    basis_p = _build_legendre_basis_cached(
        pp, pde_order, _quantize_sigma(4.0 * sigma_child_key), None, d
    )
    s1 = legendre_shift_matrix_1d(pc, pp, half_sign=1.0)  # (pc+1, pp+1)

    # Apply S_full^T to Q_child via fast separable 1D contractions:
    # We want T_m2m = Q_parent^T @ (S_full^T @ Q_child), where
    # (S_full^T @ v)[a_p, ...] = sum_{a_c} S1[a_c, a_p] * ... * v[a_c, ...].
    qc = basis_c.q_mat
    qp = basis_p.q_mat
    n_mc = basis_c.n_modes

    fi_c = np.asarray(basis_c.full_ids, dtype=np.int32)
    fi_p = np.asarray(basis_p.full_ids, dtype=np.int32)

    if d == 1:
        sq = s1.T @ qc  # (pp+1, n_mc)
        t_m2m = qp.T @ sq
    elif d == 2:
        # Embed Q_child into (pc+1, pc+1, n_mc)
        tc = np.zeros((pc + 1, pc + 1, n_mc), dtype=np.float64)
        tc[fi_c[:, 0], fi_c[:, 1], :] = qc
        t1 = np.einsum("ai,abm->ibm", s1, tc, optimize=True)
        t2 = np.einsum("bj,ibm->ijm", s1, t1, optimize=True)
        sq = t2[fi_p[:, 0], fi_p[:, 1], :]
        t_m2m = qp.T @ sq
    else:
        tc = np.zeros((pc + 1, pc + 1, pc + 1, n_mc), dtype=np.float64)
        tc[fi_c[:, 0], fi_c[:, 1], fi_c[:, 2], :] = qc
        t1 = np.einsum("ai,abgm->ibgm", s1, tc, optimize=True)
        t2 = np.einsum("bj,ibgm->ijgm", s1, t1, optimize=True)
        t3 = np.einsum("gk,ijgm->ijkm", s1, t2, optimize=True)
        sq = t3[fi_p[:, 0], fi_p[:, 1], fi_p[:, 2], :]
        t_m2m = qp.T @ sq

    t_m2m = np.ascontiguousarray(t_m2m, dtype=np.float64)
    t_m2m.setflags(write=False)
    return t_m2m


def build_legendre_octant_m2m(
    order: int,
    *,
    order_child: int | None = None,
    pde_order: int = 2,
    sigma_child: float = 0.0,
    pde_terms_phys: Mapping[tuple[int, ...], float | complex] | None = None,
    box_extent_child: float = 1.0,
    dim: int = 3,
) -> np.ndarray:
    """Return canonical ``(+, ..., +)`` orthant Legendre M2M matrix
    :math:`T_{\\text{M2M}}` of shape ``(n_modes_parent, n_modes_child)``.

    When *order_child* is ``None``, defaults to *order* (square M2M). When
    *pde_terms_phys* is provided, builds the child basis at *box_extent_child*
    and parent basis at ``2 * box_extent_child``. The transpose ``T_m2m.T`` is
    the exact canonical orthant L2L matrix.
    """
    d = _check_taylor_dim(dim)
    pp = int(order)
    pc = pp if order_child is None else int(order_child)
    if pde_terms_phys is not None:
        b_c = float(box_extent_child)
        bas_c = build_legendre_basis(
            pc, pde_terms=pde_terms_phys, box_extent=b_c, dim=d
        )
        bas_p = build_legendre_basis(
            pp, pde_terms=pde_terms_phys, box_extent=2.0 * b_c, dim=d
        )
        return _compute_legendre_m2m_for_signs(
            bas_p, bas_c, tuple(1.0 for _ in range(d))
        )
    return _build_legendre_octant_m2m_cached(
        pp, pc, int(pde_order), _quantize_sigma(sigma_child), d
    ).copy()


# ---------------------------------------------------------------------------
# 4. Azimuthal L_z Block-Decoupling (O(n_lam * p^2) Radial T2E/E2T)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class LegendreLzDecoupling:
    """Exact :math:`L_z = x\\partial_y - y\\partial_x` azimuthal block-decoupling
    for 3D axisymmetric homogeneous PDEs (Laplace and Biharmonic).

    Stores per-harmonic cube-orthonormal basis ``psi_mat`` and the 8-block
    parity-diagonal transformation ``a_mat = Q^T @ psi_mat``. Neither T2E
    (``M_lz = A^T @ M_Q``) nor E2T (``L_Q = A @ L_lz``) ever inverts ``a_mat``.
    """

    psi_mat: np.ndarray
    a_mat: np.ndarray
    mode_m: np.ndarray
    mode_cs: np.ndarray
    mode_pz: np.ndarray


@lru_cache(maxsize=64)
def build_legendre_lz_decoupling(
    order: int, *, pde_order: int = 2
) -> LegendreLzDecoupling:
    """Compute exact :math:`L_z` azimuthal eigenspace decoupling for 3D
    Laplace (``pde_order=2``) or Biharmonic (``pde_order=4``).
    """
    if pde_order not in (2, 4):
        raise ValueError(
            f"L_z decoupling requires pde_order in (2, 4), got {pde_order}"
        )
    p = int(order)
    basis = build_legendre_basis(p, pde_order=pde_order, sigma_b=0.0, dim=3)
    q_mat = basis.q_mat
    q_pars = basis.parities
    full_ids = basis.full_ids
    full_idx = basis.full_idx
    d1 = legendre_diff_matrix_1d(p)
    x1 = legendre_coord_matrix_1d(p)

    # Apply sparse L_z = x D_y - y D_x directly to Q
    lz_q_full = np.zeros_like(q_mat)
    for row_i, (a, b, g) in enumerate(full_ids):
        for a2 in (a - 1, a + 1):
            if 0 <= a2 <= p:
                xa = x1[a, a2]
                if xa != 0.0:
                    for b2 in range(b + 1, p - a2 - g + 1, 2):
                        lz_q_full[row_i] += (
                            xa * d1[b, b2] * q_mat[full_idx[(a2, b2, g)]]
                        )
        for b2 in (b - 1, b + 1):
            if 0 <= b2 <= p:
                yb = x1[b, b2]
                if yb != 0.0:
                    for a2 in range(a + 1, p - b2 - g + 1, 2):
                        lz_q_full[row_i] -= (
                            yb * d1[a, a2] * q_mat[full_idx[(a2, b2, g)]]
                        )

    lz_q = q_mat.T @ lz_q_full
    lz2_q = lz_q @ lz_q

    psi_cols: list[np.ndarray] = []
    psi_m: list[int] = []
    psi_cs: list[int] = []
    psi_pz: list[int] = []

    for pz in (0, 1):
        for px in (0, 1):
            for py in (0, 1):
                par = px | (py << 1) | (pz << 2)
                sec_idx = np.flatnonzero(q_pars == par)
                if sec_idx.size == 0:
                    continue
                m_sec = lz2_q[np.ix_(sec_idx, sec_idx)]
                cs = 1 if py == 1 else 0
                if px == 0 and py == 0:
                    m_start = 0
                elif px == 1 and py == 1:
                    m_start = 2
                else:
                    m_start = 1

                # Exact mode count per (m, cs, pz) for pde_order in (2, 4):
                # 2nd-order: deg n = m..p with (n - m) % 2 == pz
                # 4th-order: harmonic(p) + r^2 * harmonic(p - 2)
                for m in range(m_start, p + 1, 2):
                    cnt_2 = ((p - m - pz) // 2 + 1) if (p - m >= pz) else 0
                    cnt_4 = (
                        (((p - 2 - m - pz) // 2 + 1) if (p - 2 - m >= pz) else 0)
                        if pde_order == 4
                        else 0
                    )
                    cnt = cnt_2 + cnt_4
                    if cnt == 0:
                        continue
                    a_m = m_sec + float(m * m) * np.eye(
                        sec_idx.size, dtype=np.float64
                    )
                    _, _, vt_m = np.linalg.svd(a_m)
                    u_m = vt_m[-cnt:, :].T
                    psi_blk = q_mat[:, sec_idx] @ u_m
                    psi_cols.append(psi_blk)
                    psi_m.extend([m] * cnt)
                    psi_cs.extend([cs] * cnt)
                    psi_pz.extend([pz] * cnt)

    psi_mat = np.ascontiguousarray(np.hstack(psi_cols), dtype=np.float64)
    a_mat = np.ascontiguousarray(q_mat.T @ psi_mat, dtype=np.float64)
    mode_m = np.ascontiguousarray(psi_m, dtype=np.int32)
    mode_cs = np.ascontiguousarray(psi_cs, dtype=np.int32)
    mode_pz = np.ascontiguousarray(psi_pz, dtype=np.int32)
    for arr in (psi_mat, a_mat, mode_m, mode_cs, mode_pz):
        arr.setflags(write=False)

    return LegendreLzDecoupling(
        psi_mat=psi_mat,
        a_mat=a_mat,
        mode_m=mode_m,
        mode_cs=mode_cs,
        mode_pz=mode_pz,
    )
