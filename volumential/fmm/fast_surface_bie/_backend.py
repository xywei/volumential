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
from volumential.fmm.compressed_bbq import CompressedBlock, KernelFamily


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


def compiled_backend_available() -> bool:
    """Return ``True`` when the Loopty Native-C backend is ready."""
    return bool(native_c_available())


def compiled_backend_info() -> dict[str, Any]:
    """Return sanitized metadata describing the active Loopty Native-C backend."""
    if not compiled_backend_available():
        return {
            "available": False,
            "compiler": None,
            "openmp": False,
            "flags": [],
            "backend": "loopty_native_c",
        }
    try:
        flags = list(
            _surface_bie_kernel(
                "dense_csr_apply", "<f8", parallel=True
            ).compile_flags
        )
        return {
            "available": True,
            "compiler": "loopty_native_c",
            "openmp": any("openmp" in str(fl) for fl in flags),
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


def _rc_pair(name: str, re_val: Any, im_val: Any, is_cplx: bool) -> dict[str, Any]:
    """Return ``{name: re_val}`` for real or ``{name_re, name_im}`` for complex."""
    return (
        {f"{name}_re": re_val, f"{name}_im": im_val} if is_cplx else {name: re_val}
    )


def _split_f64(arr: np.ndarray, is_cplx: bool) -> tuple[np.ndarray, np.ndarray]:
    """Split array into contiguous ``(real, imag)`` float64 buffers."""
    if is_cplx:
        return np.ascontiguousarray(
            np.real(arr), dtype=np.float64
        ), np.ascontiguousarray(np.imag(arr), dtype=np.float64)
    return np.ascontiguousarray(arr, dtype=np.float64), np.empty(0, dtype=np.float64)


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
    if abs(beta) == 0.0 and abs(gamma) == 0.0:
        return True
    par = int(n_threads) != 1 and n_panels >= 4
    geom = {
        "far_src": _make_rows(far_row_ptr, far_src),
        "px": np.ascontiguousarray(
            c_nodes[:, 0].reshape(n_panels, n_c), dtype=np.float64
        ),
        "py": np.ascontiguousarray(
            c_nodes[:, 1].reshape(n_panels, n_c), dtype=np.float64
        ),
        "pz": np.ascontiguousarray(
            c_nodes[:, 2].reshape(n_panels, n_c), dtype=np.float64
        ),
        "nx": np.ascontiguousarray(
            c_nrms[:, 0].reshape(n_panels, n_c), dtype=np.float64
        ),
        "ny": np.ascontiguousarray(
            c_nrms[:, 1].reshape(n_panels, n_c), dtype=np.float64
        ),
        "nz": np.ascontiguousarray(
            c_nrms[:, 2].reshape(n_panels, n_c), dtype=np.float64
        ),
        "weights": np.ascontiguousarray(
            c_weights.reshape(n_panels, n_c), dtype=np.float64
        ),
        "param": float(param),
    }
    if not np.iscomplexobj(a_coarse):
        _surface_bie_kernel(
            "coarse_far_matrix_real",
            "<f8",
            parallel=par,
            is_yukawa=(family == "yukawa"),
        )(
            **geom,
            beta_dl=float(beta.real),
            gamma_sl=float(gamma.real),
            mat=a_coarse.reshape(n_panels, n_c, n_panels, n_c),
        )
        return True
    if family == "helmholtz":
        mat_re = np.zeros((n_panels, n_c, n_panels, n_c), dtype=np.float64)
        mat_im = np.zeros((n_panels, n_c, n_panels, n_c), dtype=np.float64)
        _surface_bie_kernel("coarse_far_matrix_helmholtz", "<f8", parallel=par)(
            **geom,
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
    v = blk.v_factor.astype(dt, copy=False)
    if blk.skel_rows is not None and blk.rest_rows is not None:
        mat[np.ix_(blk.skel_rows, blk.col_idx)] = v
        if len(blk.rest_rows) > 0:
            mat[np.ix_(blk.rest_rows, blk.col_idx)] = (
                blk.u_factor.astype(dt, copy=False) @ v
            )
        return mat
    mat[np.ix_(blk.row_idx, blk.col_idx)] = blk.u_factor.astype(dt, copy=False) @ v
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
    lengths = np.array([len(n) for n in far_neighbors], dtype=np.int32)
    row_ptr = np.empty(len(far_neighbors) + 1, dtype=np.int32)
    row_ptr[0] = 0
    np.cumsum(lengths, out=row_ptr[1:])
    src = (
        np.concatenate([np.asarray(n, dtype=np.int32) for n in far_neighbors if n])
        if int(row_ptr[-1]) > 0
        else np.empty(0, dtype=np.int32)
    )
    return row_ptr, src
