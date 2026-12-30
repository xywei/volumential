# SPDX-License-Identifier: MIT
"""Positive-octant butterfly folding metadata and CSR parity matrix packing."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import TYPE_CHECKING

import numpy as np

from volumential.fmm.pde_conforming.basis._chebyshev import (
    _octant_host_tables,
)


if TYPE_CHECKING:
    import pyopencl as cl
    import pyopencl.array


@dataclass(frozen=True)
class _OctantButterflyMeta:
    """Lookup tables mapping positive-octant parity values to all ``q^d`` GL
    nodes.
    """

    n_par: int
    n_oct: int
    n_q: int
    oct_flat_idx: np.ndarray
    node_oct_idx_host: np.ndarray
    node_par_signs_host: np.ndarray
    node_oct_idx_dev: pyopencl.array.Array
    node_par_signs_dev: pyopencl.array.Array


def _build_octant_butterfly_meta(
    queue: cl.CommandQueue, dim: int, q: int, dtype: np.dtype
) -> _OctantButterflyMeta:
    """Build exact even/odd octant folding metadata for both even and odd *q*."""
    import pyopencl.array as cla

    oct_flat, node_oct_c, par_signs_f64 = _octant_host_tables(int(dim), int(q))
    n_par = 1 << dim
    n_oct = int(oct_flat.size)
    n_q = int(node_oct_c.size)
    par_signs_dev = cla.to_device(
        queue, np.ascontiguousarray(par_signs_f64, dtype=dtype)
    )
    return _OctantButterflyMeta(
        n_par=n_par,
        n_oct=n_oct,
        n_q=n_q,
        oct_flat_idx=oct_flat.copy(),
        node_oct_idx_host=node_oct_c.copy(),
        node_par_signs_host=par_signs_f64.copy(),
        node_oct_idx_dev=cla.to_device(queue, np.ascontiguousarray(node_oct_c)),
        node_par_signs_dev=par_signs_dev,
    )


def _verify_octant_reconstruction(
    mat_full: np.ndarray,
    m_oct: np.ndarray,
    oct_meta: _OctantButterflyMeta,
    verify_tol: float,
    label: str,
) -> None:
    """Verify exact reconstruction of *mat_full* from its octant parity sectors
    *m_oct*.
    """
    if not mat_full.size:
        return
    node_oct = oct_meta.node_oct_idx_host
    par_signs = oct_meta.node_par_signs_host
    n_oct = oct_meta.n_oct
    recon = sum(
        par_signs[:, p : p + 1] * m_oct[p * n_oct + node_oct, :]
        for p in range(oct_meta.n_par)
    )
    scale = max(float(np.max(np.abs(mat_full))), 1.0)
    err = float(np.max(np.abs(recon - mat_full))) / scale
    if err > verify_tol:
        raise RuntimeError(
            f"{label} (rel err={err:.2e}, tolerance {verify_tol:.2e})"
        )


def _fold_modal_to_octant_matrix(
    mat_full: np.ndarray,
    col_parities: list[int],
    oct_meta: _OctantButterflyMeta,
    *,
    verify_tol: float = 1e-11,
) -> np.ndarray:
    """Pack a modal-to-nodal matrix ``(n_q, n_in)`` into
    ``(n_par * n_oct, n_in)``.
    """
    n_q, n_in = mat_full.shape
    n_par, n_oct = oct_meta.n_par, oct_meta.n_oct
    if n_q != oct_meta.n_q or len(col_parities) != n_in:
        raise ValueError(
            "Matrix shape does not match octant metadata or column parities"
        )
    work_dtype = np.complex128 if np.iscomplexobj(mat_full) else np.float64
    m_oct = np.zeros((n_par * n_oct, n_in), dtype=work_dtype)
    node_oct = oct_meta.node_oct_idx_host
    par_signs = oct_meta.node_par_signs_host
    par_arr = np.asarray(col_parities, dtype=np.int32)
    orbit_nodes_by_oi = [np.flatnonzero(node_oct == oi) for oi in range(n_oct)]
    for p in range(n_par):
        cols_p = np.flatnonzero(par_arr == p)
        if not cols_p.size:
            continue
        p_signs = par_signs[:, p]
        for oi, orbit_nodes in enumerate(orbit_nodes_by_oi):
            if orbit_nodes.size == 0:
                continue
            m_oct[p * n_oct + oi, cols_p] = (
                1.0 / float(orbit_nodes.size)
            ) * (p_signs[orbit_nodes] @ mat_full[orbit_nodes, :][:, cols_p])
    _verify_octant_reconstruction(
        mat_full,
        m_oct,
        oct_meta,
        verify_tol,
        "Modal-to-nodal matrix violated expected 2^d parity symmetry",
    )
    return m_oct


def _residual_fold_tol(
    residual: np.ndarray,
    minuend: np.ndarray,
    a: np.ndarray,
    b: np.ndarray,
    *,
    base_tol: float = 1e-11,
) -> float:
    """Return the parity tolerance of ``residual = minuend - a @ b`` for
    :func:`_fold_modal_to_octant_matrix`, relative to the residual's scale.

    The fold measures asymmetry relative to ``max(max|matrix|, 1)``, and
    *base_tol* is what it allows a matrix that is evaluated directly. A
    residual is far smaller than the matrices it is the difference of, and it
    inherits their asymmetry: *minuend*'s, which *base_tol* bounds relative to
    *minuend*'s own scale, and the rounding of the product. By the standard
    bound each entry of ``fl(a @ b)`` is within ``gamma * (|a| @ |b|)`` of the
    exact one, with ``gamma = m u / (1 - m u)`` for ``m`` the inner dimension
    plus two (complex products) and ``u`` the unit roundoff. The rows that the
    parity symmetry pairs are rounded independently, depending on the BLAS
    kernel the CPU dispatches to, so their difference can reach twice that.
    """
    if not (residual.size and a.size and b.size):
        return base_tol
    m = a.shape[-1] + 2
    u = float(np.finfo(np.result_type(a.dtype, b.dtype)).eps) / 2
    gamma = m * u / (1.0 - m * u)
    allowed = base_tol * max(float(np.max(np.abs(minuend))), 1.0)
    allowed += 2.0 * gamma * float(np.max(np.abs(a) @ np.abs(b)))
    return max(base_tol, allowed / max(float(np.max(np.abs(residual))), 1.0))


def _fold_general_to_octant_matrix(
    mat_full: np.ndarray,
    oct_meta: _OctantButterflyMeta,
    *,
    verify_tol: float = 1e-11,
) -> np.ndarray:
    """Fold an arbitrary ``(n_q, n_in)`` nodal matrix into positive-octant
    parity sectors.
    """
    n_q, n_in = mat_full.shape
    n_par, n_oct = oct_meta.n_par, oct_meta.n_oct
    if n_q != oct_meta.n_q:
        raise ValueError("Matrix row count does not match octant metadata")

    work_dtype = np.complex128 if np.iscomplexobj(mat_full) else np.float64
    m_oct = np.zeros((n_par * n_oct, n_in), dtype=work_dtype)
    node_oct = oct_meta.node_oct_idx_host
    par_signs = oct_meta.node_par_signs_host
    dim = round(math.log2(n_par))

    for oi in range(n_oct):
        orbit_nodes = np.flatnonzero(node_oct == oi)
        if orbit_nodes.size == 0:
            continue
        active_mask = sum(
            (1 << ax)
            for ax in range(dim)
            if np.any(par_signs[orbit_nodes, 1 << ax] < 0)
        )
        inv_size = 1.0 / float(orbit_nodes.size)
        for p in range(n_par):
            if (p & ~active_mask) == 0:
                m_oct[p * n_oct + oi, :] = inv_size * (
                    par_signs[orbit_nodes, p] @ mat_full[orbit_nodes, :]
                )
    _verify_octant_reconstruction(
        mat_full,
        m_oct,
        oct_meta,
        verify_tol,
        "General octant parity decomposition failed verification",
    )
    return m_oct


@dataclass(frozen=True)
class _ParitySparseMatrixDev:
    """Compact CSR representation of a structurally sparse parity-blocked matrix."""

    n_out: int
    n_in: int
    n_nnz: int
    mat_vals_dev: pyopencl.array.Array
    row_starts_dev: pyopencl.array.Array
    col_idx_dev: pyopencl.array.Array
    n_par_blocks: int = 0
    n_block_rows: int = 0
    block_mat_t_dev: pyopencl.array.Array | None = None
    block_col_idx_dev: pyopencl.array.Array | None = None


def _sparsify_projected_matrix(
    d_mat: np.ndarray,
    v_basis: np.ndarray,
    w_quad: np.ndarray,
    *,
    tol: float = 1e-15,
) -> np.ndarray:
    """Zero entries of *d_mat* whose equilibrated nodal contribution is below
    *tol*.
    """
    if d_mat.size == 0 or tol <= 0.0:
        return np.ascontiguousarray(d_mat)
    sw = np.sqrt(w_quad)[:, None]
    row_scales = np.linalg.norm(v_basis * sw, axis=0)
    d_eq = row_scales[:, None] * np.abs(d_mat)
    col_max = np.max(d_eq, axis=0, keepdims=True)
    col_nodal = np.linalg.norm((v_basis @ d_mat) * sw, axis=0, keepdims=True)
    col_thresh = tol * np.minimum(col_max, col_nodal)
    return np.ascontiguousarray(np.where(d_eq > col_thresh, d_mat, 0))


def _pack_parity_matrix(
    queue: cl.CommandQueue,
    mat: np.ndarray,
    *,
    tol: float = 1e-14,
    n_par_blocks: int | None = None,
) -> _ParitySparseMatrixDev:
    """Pack a real or complex parity-blocked matrix into device CSR and
    optional dense blocks.

    When *tol* is positive, entries are kept whenever ``|mat[i, j]| > tol *
    min(max_k |mat[i, k]|, max_r |mat[r, j]|)`` so rows or columns spanning
    many orders of magnitude across expansion degrees (such as high-order P2M
    multipole moments) are never truncated against larger lower-degree entries.
    """
    import pyopencl.array as cla

    n_out, n_in = mat.shape
    if mat.size:
        if tol <= 0.0:
            nz_mask = mat != 0
        else:
            abs_mat = np.abs(mat)
            row_max = np.max(abs_mat, axis=1, keepdims=True)
            col_max = np.max(abs_mat, axis=0, keepdims=True)
            nz_mask = abs_mat > (tol * np.minimum(row_max, col_max))
    else:
        nz_mask = np.zeros((n_out, n_in), dtype=bool)
    nz_r, nz_c = np.nonzero(nz_mask)
    starts = np.empty(n_out + 1, dtype=np.int32)
    starts[0] = 0
    np.cumsum(np.sum(nz_mask, axis=1, dtype=np.int32), out=starts[1:])
    vals_arr = np.ascontiguousarray(mat[nz_r, nz_c], dtype=mat.dtype)
    cols_arr = np.ascontiguousarray(nz_c, dtype=np.int32)

    blk_par, blk_rows = 0, 0
    block_mat_t_dev: pyopencl.array.Array | None = None
    block_col_idx_dev: pyopencl.array.Array | None = None
    if (
        n_par_blocks is not None
        and n_par_blocks > 0
        and n_out > 0
        and n_in > 0
        and n_out % n_par_blocks == 0
    ):
        r_per = n_out // n_par_blocks
        if r_per >= 4:
            sector_cols = [
                np.flatnonzero(
                    np.any(nz_mask[s * r_per : (s + 1) * r_per, :], axis=0)
                ).astype(np.int32)
                for s in range(n_par_blocks)
            ]
            k_max = max((int(c.size) for c in sector_cols), default=0)
            if k_max > 0:
                mat_t = np.zeros((n_par_blocks, k_max, r_per), dtype=mat.dtype)
                cidx = np.zeros((n_par_blocks, k_max), dtype=np.int32)
                for s, cols_s in enumerate(sector_cols):
                    if cols_s.size > 0:
                        cidx[s, : cols_s.size] = cols_s
                        sl = slice(s * r_per, (s + 1) * r_per)
                        mat_t[s, : cols_s.size, :] = np.where(
                            nz_mask[sl, cols_s], mat[sl, cols_s], 0
                        ).T
                blk_par, blk_rows = int(n_par_blocks), int(r_per)
                block_mat_t_dev = cla.to_device(queue, np.ascontiguousarray(mat_t))
                block_col_idx_dev = cla.to_device(queue, np.ascontiguousarray(cidx))

    return _ParitySparseMatrixDev(
        n_out=n_out,
        n_in=n_in,
        n_nnz=int(vals_arr.size),
        mat_vals_dev=cla.to_device(queue, vals_arr),
        row_starts_dev=cla.to_device(queue, starts),
        col_idx_dev=cla.to_device(queue, cols_arr),
        n_par_blocks=blk_par,
        n_block_rows=blk_rows,
        block_mat_t_dev=block_mat_t_dev,
        block_col_idx_dev=block_col_idx_dev,
    )
