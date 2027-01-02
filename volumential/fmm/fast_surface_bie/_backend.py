# SPDX-License-Identifier: MIT
"""Loopty Native-C backend introspection, Green's eval, and CSR packing helpers."""

from __future__ import annotations

from typing import Any, Literal

import numpy as np

from volumential._runtime.native_c_backend import native_c_available
from volumential.fmm._bie_common.dispatch import (
    as_f64,
    make_rows as _make_rows,
    pack_csr as _pack_far_csr,
    rc_pair as _rc_pair,
    split_f64 as _split_f64,
)
from volumential.fmm._surface_bie_kernels import (
    native_c_surface_bie_kernel as _surface_bie_kernel,
)
from volumential.fmm.compressed_bbq import CompressedBlock, KernelFamily
from volumential.kernels.greens import (
    eval_scalar_dl_grad_y,
    eval_scalar_sl_greens,
)


LowRankFormat = Literal["row_id", "uv"]
NearBackendMode = Literal["hybrid", "dense"]

_KERNEL_LAPLACE, _KERNEL_YUKAWA, _KERNEL_HELMHOLTZ = 0, 1, 2
_FAMILY_TO_CODE: dict[str, int] = {"laplace": 0, "yukawa": 1, "helmholtz": 2}


def compiled_backend_available() -> bool:
    """Return ``True`` when the Loopty Native-C backend is ready."""
    return bool(native_c_available())


def compiled_backend_info() -> dict[str, Any]:
    """Return sanitized metadata describing the active Loopty Native-C backend."""
    off = {
        "available": False, "compiler": None, "openmp": False,
        "flags": [], "backend": "loopty_native_c",
    }
    if not compiled_backend_available():
        return off
    try:
        k = _surface_bie_kernel("dense_csr_apply", "<f8", parallel=True)
        fl = list(k.compile_flags)
        return {
            "available": True, "compiler": "loopty_native_c",
            "openmp": any("openmp" in str(x) for x in fl),
            "flags": fl, "backend": "loopty_native_c",
        }
    except Exception:
        return off


def _eval_combined_greens_3d(
    diff: np.ndarray, nrm: np.ndarray | None, *, family: str, param: float,
    beta_dl: complex | float, gamma_sl: complex | float, is_complex: bool,
) -> np.ndarray:
    """Evaluate ``beta_dl * D(x, y) + gamma_sl * S(x, y)`` via ``greens``."""
    out = np.zeros(
        diff.shape[:-1], dtype=np.complex128 if is_complex else np.float64
    )
    if abs(beta_dl) > 0.0:
        assert nrm is not None
        bv: Any = complex(beta_dl) if is_complex else float(complex(beta_dl).real)
        out += bv * np.sum(
            eval_scalar_dl_grad_y(diff, dim=3, family=family, param=param) * nrm, -1
        )
    if abs(gamma_sl) > 0.0:
        gv: Any = complex(gamma_sl) if is_complex else float(complex(gamma_sl).real)
        out += gv * eval_scalar_sl_greens(diff, dim=3, family=family, param=param)
    return out


def _assemble_coarse_far_matrix_loopty(
    n_panels: int, n_c: int, family: KernelFamily, param: float,
    beta: complex, gamma: complex, far_row_ptr: np.ndarray, far_src: np.ndarray,
    c_nodes: np.ndarray, c_nrms: np.ndarray, c_weights: np.ndarray,
    a_coarse: np.ndarray, *, n_threads: int = 0,
) -> bool:
    """Fill coarse far-field matrix blocks in-place via Loopty Native-C."""
    if not compiled_backend_available():
        return False
    if abs(beta) == 0.0 and abs(gamma) == 0.0:
        return True
    par = int(n_threads) != 1 and n_panels >= 4
    geom: dict[str, Any] = {
        "far_src": _make_rows(far_row_ptr, far_src),
        **{k: as_f64(c_nodes[:, d].reshape(n_panels, n_c))
           for d, k in enumerate(("px", "py", "pz"))},
        **{k: as_f64(c_nrms[:, d].reshape(n_panels, n_c))
           for d, k in enumerate(("nx", "ny", "nz"))},
        "weights": as_f64(c_weights.reshape(n_panels, n_c)), "param": float(param),
    }
    if not np.iscomplexobj(a_coarse):
        _surface_bie_kernel(
            "coarse_far_matrix_real", "<f8", parallel=par,
            is_yukawa=(family == "yukawa"),
        )(
            **geom, beta_dl=float(beta.real), gamma_sl=float(gamma.real),
            mat=a_coarse.reshape(n_panels, n_c, n_panels, n_c),
        )
        return True
    if family == "helmholtz":
        mr = np.zeros((n_panels, n_c, n_panels, n_c))
        mi = np.zeros((n_panels, n_c, n_panels, n_c))
        _surface_bie_kernel("coarse_far_matrix_helmholtz", "<f8", parallel=par)(
            **geom, beta_re=float(beta.real), beta_im=float(beta.imag),
            gamma_re=float(gamma.real), gamma_im=float(gamma.imag),
            mat_re=mr, mat_im=mi,
        )
        a_coarse[:, :] = (mr + 1j * mi).reshape(n_panels * n_c, n_panels * n_c)
        return True
    return False


def _expand_block_to_dense(
    blk: CompressedBlock, n_b: int, dt: np.dtype[Any]
) -> np.ndarray:
    """Expand a scalar ``CompressedBlock`` to a full ``(n_b, n_b)`` matrix."""
    mat = np.zeros((n_b, n_b), dtype=dt)
    if blk.rank == 0:
        return mat
    u = blk.u_factor.astype(dt, copy=False)
    if blk.is_dense_active or blk.v_factor is None:
        mat[np.ix_(blk.row_idx, blk.col_idx)] = u
    else:
        v = blk.v_factor.astype(dt, copy=False)
        if blk.skel_rows is not None and blk.rest_rows is not None:
            mat[np.ix_(blk.skel_rows, blk.col_idx)] = v
            if len(blk.rest_rows) > 0:
                mat[np.ix_(blk.rest_rows, blk.col_idx)] = u @ v
        else:
            mat[np.ix_(blk.row_idx, blk.col_idx)] = u @ v
    return mat


def _is_full_index(idx: np.ndarray, n_b: int) -> bool:
    return len(idx) == n_b and bool(
        np.array_equal(idx, np.arange(n_b, dtype=idx.dtype))
    )


__all__ = [
    "_FAMILY_TO_CODE", "_KERNEL_HELMHOLTZ", "_KERNEL_LAPLACE", "_KERNEL_YUKAWA",
    "LowRankFormat", "NearBackendMode", "_assemble_coarse_far_matrix_loopty",
    "_eval_combined_greens_3d", "_expand_block_to_dense", "_is_full_index",
    "_pack_far_csr", "_rc_pair", "_split_f64",
    "compiled_backend_available", "compiled_backend_info",
]
