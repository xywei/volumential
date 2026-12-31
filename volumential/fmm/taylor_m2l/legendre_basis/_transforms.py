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


def _axis_swaps_from_bases(
    bas0: LegendreBasisSpec,
    bas1: LegendreBasisSpec,
    bas2: LegendreBasisSpec | None = None,
    *,
    isotropic: bool = False,
) -> tuple[np.ndarray, ...]:
    """Build read-only unitary axis-swap matrices from base and rotated bases."""
    q0, fidx, fids = bas0.q_mat, bas0.full_idx, bas0.full_ids
    if bas0.dim == 2:
        perm = np.asarray([fidx[(ay, ax)] for (ax, ay) in fids], dtype=np.int32)
        w = np.ascontiguousarray(bas1.q_mat.conj().T @ q0[perm, :])
        w_inv = w if isotropic else np.ascontiguousarray(w.conj().T)
        w.setflags(write=False)
        w_inv.setflags(write=False)
        return (w, w_inv)
    assert bas2 is not None
    p_z2y = np.asarray([fidx[(ay, az, ax)] for (ax, ay, az) in fids], np.int32)
    p_z2x = np.asarray([fidx[(az, ax, ay)] for (ax, ay, az) in fids], np.int32)
    w_z2y = np.ascontiguousarray(bas1.q_mat.conj().T @ q0[p_z2y, :])
    w_z2x = np.ascontiguousarray(bas2.q_mat.conj().T @ q0[p_z2x, :])
    w_y2z = w_z2x if isotropic else np.ascontiguousarray(w_z2y.conj().T)
    w_x2z = w_z2y if isotropic else np.ascontiguousarray(w_z2x.conj().T)
    for arr in (w_z2y, w_z2x, w_y2z, w_x2z):
        arr.setflags(write=False)
    return (w_z2y, w_z2x, w_y2z, w_x2z)


@lru_cache(maxsize=256)
def _build_legendre_axis_swaps_cached(
    order: int, pde_order: int, sigma_key: float, dim: int = 3
) -> tuple[np.ndarray, ...]:
    """Build and cache strictly orthogonal Legendre axis-swap matrices."""
    d = _check_taylor_dim(dim)
    if d == 1:
        return ()
    bas = _build_legendre_basis_cached(order, pde_order, sigma_key, None, d)
    return _axis_swaps_from_bases(bas, bas, bas if d == 3 else None, isotropic=True)


@lru_cache(maxsize=256)
def _build_legendre_axis_swaps_general_cached(
    order: int,
    pde_terms_key: tuple[tuple[tuple[int, ...], complex], ...],
    dim: int = 3,
) -> tuple[np.ndarray, ...]:
    """Build unitary Legendre axis-swap matrices for arbitrary PDE terms."""
    d = _check_taylor_dim(dim)
    if d == 1:
        return ()
    bas0 = _build_legendre_basis_general_cached(order, pde_terms_key, d)
    bas1 = _build_legendre_basis_general_cached(
        order, _rotate_pde_terms(pde_terms_key, 1, d), d
    )
    bas2 = (
        _build_legendre_basis_general_cached(
            order, _rotate_pde_terms(pde_terms_key, 2, 3), 3
        )
        if d == 3
        else None
    )
    return _axis_swaps_from_bases(bas0, bas1, bas2, isotropic=False)


def build_legendre_axis_swaps(
    order: int,
    *,
    pde_order: int = 2,
    sigma_b: float = 0.0,
    pde_terms: Mapping[tuple[int, ...], float | complex] | None = None,
    box_extent: float = 1.0,
    dim: int = 3,
) -> tuple[np.ndarray, ...]:
    """Return strictly unitary Legendre axis-swap matrices."""
    d = _check_taylor_dim(dim)
    if pde_terms is not None:
        scaled = normalize_pde_terms(pde_terms, dim=d, box_extent=box_extent)
        swaps = _build_legendre_axis_swaps_general_cached(
            int(order), _quantize_pde_terms(scaled, d), d
        )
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
    """Compute exact Legendre M2M matrix for one child orthant."""
    d = basis_parent.dim
    if basis_child.dim != d or len(half_signs) != d:
        raise ValueError(
            f"dimension mismatch: parent={d}, child={basis_child.dim}, "
            f"half_signs={len(half_signs)}"
        )
    pp, pc = basis_parent.order, basis_child.order
    dt = (
        np.complex128
        if (basis_parent.is_complex or basis_child.is_complex)
        else np.float64
    )
    s_axes = [legendre_shift_matrix_1d(pc, pp, half_sign=s) for s in half_signs]
    qc_conj = np.asarray(basis_child.q_mat.conj(), dtype=dt)
    qp = np.asarray(basis_parent.q_mat, dtype=dt)
    fi_c = np.asarray(basis_child.full_ids, dtype=np.int32)
    fi_p = np.asarray(basis_parent.full_ids, dtype=np.int32)

    if d == 1:
        sq = s_axes[0].T @ qc_conj
    elif d == 2:
        tc = np.zeros((pc + 1, pc + 1, basis_child.n_modes), dtype=dt)
        tc[fi_c[:, 0], fi_c[:, 1], :] = qc_conj
        t1 = np.einsum("ai,abm->ibm", s_axes[0], tc, optimize=True)
        t2 = np.einsum("bj,ibm->ijm", s_axes[1], t1, optimize=True)
        sq = t2[fi_p[:, 0], fi_p[:, 1], :]
    else:
        tc = np.zeros((pc + 1, pc + 1, pc + 1, basis_child.n_modes), dtype=dt)
        tc[fi_c[:, 0], fi_c[:, 1], fi_c[:, 2], :] = qc_conj
        t1 = np.einsum("ai,abgm->ibgm", s_axes[0], tc, optimize=True)
        t2 = np.einsum("bj,ibgm->ijgm", s_axes[1], t1, optimize=True)
        t3 = np.einsum("gk,ijgm->ijkm", s_axes[2], t2, optimize=True)
        sq = t3[fi_p[:, 0], fi_p[:, 1], fi_p[:, 2], :]
    return np.ascontiguousarray(qp.T @ sq, dtype=dt)


def build_legendre_all_orthant_m2m(
    basis_parent: LegendreBasisSpec,
    basis_child: LegendreBasisSpec,
) -> np.ndarray:
    """Return exact Legendre M2M matrices across all ``2**dim`` child orthants."""
    d, n_orth = basis_parent.dim, 1 << basis_parent.dim
    dt = (
        np.complex128
        if (basis_parent.is_complex or basis_child.is_complex)
        else np.float64
    )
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
    """Build and cache canonical ``(+, ..., +)`` orthant Legendre M2M matrix."""
    d = _check_taylor_dim(dim)
    basis_c = _build_legendre_basis_cached(
        int(order_child), pde_order, sigma_child_key, None, d
    )
    basis_p = _build_legendre_basis_cached(
        int(order_parent),
        pde_order,
        _quantize_sigma(4.0 * sigma_child_key),
        None,
        d,
    )
    t_m2m = _compute_legendre_m2m_for_signs(basis_p, basis_c, (1.0,) * d)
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
    """Return canonical ``(+, ..., +)`` orthant Legendre M2M matrix."""
    d, pp = _check_taylor_dim(dim), int(order)
    pc = pp if order_child is None else int(order_child)
    if pde_terms_phys is not None:
        b_c = float(box_extent_child)
        bas_c = build_legendre_basis(
            pc, pde_terms=pde_terms_phys, box_extent=b_c, dim=d
        )
        bas_p = build_legendre_basis(
            pp, pde_terms=pde_terms_phys, box_extent=2.0 * b_c, dim=d
        )
        return _compute_legendre_m2m_for_signs(bas_p, bas_c, (1.0,) * d)
    return _build_legendre_octant_m2m_cached(
        pp, pc, int(pde_order), _quantize_sigma(sigma_child), d
    ).copy()


@dataclass(frozen=True)
class LegendreLzDecoupling:
    """Exact :math:`L_z = x\\partial_y - y\\partial_x` azimuthal block-decoupling."""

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
        raise ValueError(
            f"L_z decoupling requires pde_order in (2, 4), got {pde_order}"
        )
    p = int(order)
    basis = build_legendre_basis(p, pde_order=pde_order, sigma_b=0.0, dim=3)
    q_mat, q_pars = basis.q_mat, basis.parities
    full_ids, full_idx = basis.full_ids, basis.full_idx
    d1, x1 = legendre_diff_matrix_1d(p), legendre_coord_matrix_1d(p)

    lz_q_full = np.zeros_like(q_mat)
    for row_i, (a, b, g) in enumerate(full_ids):
        for a2 in (a - 1, a + 1):
            if 0 <= a2 <= p and x1[a, a2] != 0.0:
                xa = x1[a, a2]
                for b2 in range(b + 1, p - a2 - g + 1, 2):
                    lz_q_full[row_i] += xa * d1[b, b2] * q_mat[full_idx[(a2, b2, g)]]
        for b2 in (b - 1, b + 1):
            if 0 <= b2 <= p and x1[b, b2] != 0.0:
                yb = x1[b, b2]
                for a2 in range(a + 1, p - b2 - g + 1, 2):
                    lz_q_full[row_i] -= yb * d1[a, a2] * q_mat[full_idx[(a2, b2, g)]]

    lz_q = q_mat.T @ lz_q_full
    lz2_q = lz_q @ lz_q
    psi_cols: list[np.ndarray] = []
    psi_m: list[int] = []
    psi_cs: list[int] = []
    psi_pz: list[int] = []

    for pz in (0, 1):
        for px in (0, 1):
            for py in (0, 1):
                sec_idx = np.flatnonzero(q_pars == (px | (py << 1) | (pz << 2)))
                if sec_idx.size == 0:
                    continue
                m_sec = lz2_q[np.ix_(sec_idx, sec_idx)]
                cs = int(py == 1)
                m_start = 0 if (px == 0 and py == 0) else (2 if px == py else 1)
                for m in range(m_start, p + 1, 2):
                    c2 = ((p - m - pz) // 2 + 1) if (p - m >= pz) else 0
                    c4 = (
                        ((p - 2 - m - pz) // 2 + 1)
                        if (pde_order == 4 and p - 2 - m >= pz)
                        else 0
                    )
                    cnt = c2 + c4
                    if cnt == 0:
                        continue
                    _, _, vt_m = np.linalg.svd(
                        m_sec
                        + float(m * m) * np.eye(sec_idx.size, dtype=np.float64)
                    )
                    psi_cols.append(q_mat[:, sec_idx] @ vt_m[-cnt:, :].T)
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
