# SPDX-License-Identifier: MIT
"""Loopty Native-C backend introspection and CSR packing helpers."""

from __future__ import annotations

from typing import Any, Literal

import numpy as np

from volumential._runtime.native_c_backend import native_c_available
from volumential.fmm._surface_bie_kernels import (
    make_rows as _make_rows,
    native_c_surface_bie_kernel as _surface_bie_kernel,
)
from volumential.fmm.compressed_bbq import (
    CompressedBlock,
    KernelFamily,
)


LowRankFormat = Literal["row_id", "uv"]
NearBackendMode = Literal["hybrid", "dense"]

_KERNEL_LAPLACE = 0
_KERNEL_YUKAWA = 1
_KERNEL_HELMHOLTZ = 2

_FAMILY_TO_CODE: dict[str, int] = {
    "laplace": _KERNEL_LAPLACE,
    "yukawa": _KERNEL_YUKAWA,
    "helmholtz": _KERNEL_HELMHOLTZ,
}

# ---------------------------------------------------------------------------
# 1. Loopty Native-C Backend Introspection & Helpers
# ---------------------------------------------------------------------------


def compiled_backend_available() -> bool:
    """Return ``True`` when the Loopty Native-C backend is ready."""
    return bool(native_c_available())


def compiled_backend_info() -> dict[str, Any]:
    """Return sanitized metadata describing the active Loopty Native-C backend."""
    avail = compiled_backend_available()
    if not avail:
        return {
            "available": False,
            "compiler": None,
            "openmp": False,
            "flags": [],
            "backend": "loopty_native_c",
        }
    try:
        kern = _surface_bie_kernel("dense_csr_apply", "<f8", parallel=True)
        flags = list(kern.compile_flags)
        has_omp = any("openmp" in str(fl) for fl in flags)
        return {
            "available": True,
            "compiler": "loopty_native_c",
            "openmp": has_omp,
            "flags": flags,
            "backend": "loopty_native_c",
        }
    except Exception:
        return {
            "available": False,
            "compiler": None,
            "openmp": False,
            "flags": [],
            "backend": "loopty_native_c",
        }


def _assemble_coarse_far_matrix_loopty(
    n_panels: int,
    n_c: int,
    family: KernelFamily,
    param: float,
    beta: complex,
    gamma: complex,
    far_row_ptr: np.ndarray,
    far_src: np.ndarray,
    c_nodes: np.ndarray,
    c_nrms: np.ndarray,
    c_weights: np.ndarray,
    a_coarse: np.ndarray,
    *,
    n_threads: int = 0,
) -> bool:
    """Fill coarse far-field matrix blocks in-place via Loopty Native-C."""
    if not compiled_backend_available():
        return False
    do_dl = abs(beta) > 0.0
    do_sl = abs(gamma) > 0.0
    if not (do_dl or do_sl):
        return True
    par = int(n_threads) != 1 and n_panels >= 4
    px = np.ascontiguousarray(c_nodes[:, 0].reshape(n_panels, n_c), dtype=np.float64)
    py = np.ascontiguousarray(c_nodes[:, 1].reshape(n_panels, n_c), dtype=np.float64)
    pz = np.ascontiguousarray(c_nodes[:, 2].reshape(n_panels, n_c), dtype=np.float64)
    nx = np.ascontiguousarray(c_nrms[:, 0].reshape(n_panels, n_c), dtype=np.float64)
    ny = np.ascontiguousarray(c_nrms[:, 1].reshape(n_panels, n_c), dtype=np.float64)
    nz = np.ascontiguousarray(c_nrms[:, 2].reshape(n_panels, n_c), dtype=np.float64)
    wts = np.ascontiguousarray(c_weights.reshape(n_panels, n_c), dtype=np.float64)
    far_rows = _make_rows(far_row_ptr, far_src)

    if not np.iscomplexobj(a_coarse):
        kern = _surface_bie_kernel(
            "coarse_far_matrix_real",
            "<f8",
            parallel=par,
            is_yukawa=(family == "yukawa"),
        )
        kern(
            far_src=far_rows,
            px=px,
            py=py,
            pz=pz,
            nx=nx,
            ny=ny,
            nz=nz,
            weights=wts,
            param=float(param),
            beta_dl=float(beta.real),
            gamma_sl=float(gamma.real),
            mat=a_coarse.reshape(n_panels, n_c, n_panels, n_c),
        )
        return True

    if family == "helmholtz":
        mat_re = np.zeros((n_panels, n_c, n_panels, n_c), dtype=np.float64)
        mat_im = np.zeros((n_panels, n_c, n_panels, n_c), dtype=np.float64)
        kern = _surface_bie_kernel(
            "coarse_far_matrix_helmholtz",
            "<f8",
            parallel=par,
        )
        kern(
            far_src=far_rows,
            px=px,
            py=py,
            pz=pz,
            nx=nx,
            ny=ny,
            nz=nz,
            weights=wts,
            param=float(param),
            beta_re=float(beta.real),
            beta_im=float(beta.imag),
            gamma_re=float(gamma.real),
            gamma_im=float(gamma.imag),
            mat_re=mat_re,
            mat_im=mat_im,
        )
        a_coarse[:, :] = (mat_re + 1j * mat_im).reshape(
            n_panels * n_c, n_panels * n_c
        )
        return True

    return False


def _expand_block_to_dense(
    blk: CompressedBlock, n_b: int, dt: np.dtype[Any]
) -> np.ndarray:
    """Expand a scalar ``CompressedBlock`` to a full ``(n_b, n_b)`` matrix."""
    mat = np.zeros((n_b, n_b), dtype=dt)
    if blk.rank == 0:
        return mat
    if blk.is_dense_active or blk.v_factor is None:
        mat[np.ix_(blk.row_idx, blk.col_idx)] = blk.u_factor.astype(dt, copy=False)
        return mat
    if blk.skel_rows is not None and blk.rest_rows is not None:
        v = blk.v_factor.astype(dt, copy=False)
        mat[np.ix_(blk.skel_rows, blk.col_idx)] = v
        if len(blk.rest_rows) > 0:
            u = blk.u_factor.astype(dt, copy=False)
            mat[np.ix_(blk.rest_rows, blk.col_idx)] = u @ v
        return mat
    u = blk.u_factor.astype(dt, copy=False)
    v = blk.v_factor.astype(dt, copy=False)
    mat[np.ix_(blk.row_idx, blk.col_idx)] = u @ v
    return mat


def _is_full_index(idx: np.ndarray, n_b: int) -> bool:
    """Return ``True`` when *idx* is identically ``0, 1, ..., n_b - 1``."""
    return len(idx) == n_b and bool(
        np.array_equal(idx, np.arange(n_b, dtype=idx.dtype))
    )


def _pack_far_csr(
    far_neighbors: tuple[tuple[int, ...], ...],
) -> tuple[np.ndarray, np.ndarray]:
    """Pack per-panel far-neighbor lists into contiguous ``(row_ptr, src)``."""
    n_p = len(far_neighbors)
    n_tot = sum(len(nbrs) for nbrs in far_neighbors)
    row_ptr = np.zeros(n_p + 1, dtype=np.int32)
    src = np.empty(n_tot, dtype=np.int32)
    pos = 0
    for i, nbrs in enumerate(far_neighbors):
        row_ptr[i] = pos
        k = len(nbrs)
        if k > 0:
            src[pos : pos + k] = np.asarray(nbrs, dtype=np.int32)
            pos += k
    row_ptr[n_p] = pos
    return row_ptr, src

