# SPDX-License-Identifier: MIT
"""Loopty Native-C/AOT helpers, precision policy, CSR helpers, and Gegenbauer."""

from __future__ import annotations

from functools import lru_cache
from typing import Any

import numpy as np
from loopty.runtime import set_num_threads
from numpy.polynomial.legendre import legvander

from volumential._runtime.native_c_backend import native_c_available
from volumential.fmm._bie_common.dispatch import as_f64, as_i32, as_i64
from volumential.fmm._bie_common.quadrature import cached_leggauss
from volumential.fmm._universal_ts_kernels import (
    cached_l_tables as _cached_l_tables,
    make_uts_rows as _make_uts_rows,
    native_c_universal_ts_kernel as _uts_kernel,
    universal_ts_aot_helpers_available as _uts_aot_available,
)
from volumential.kernels.registry import _normalize_precision


def _resolve_uts_real_dtype(
    precision: str, *arrays: np.ndarray | None
) -> np.dtype[Any]:
    norm = _normalize_precision(precision)
    if norm in ("fp32", "fp64"):
        return np.dtype(np.float32 if norm == "fp32" else np.float64)
    if norm != "auto":
        raise ValueError(
            "universal_target_specific supports precision in "
            f"('auto', 'fp64', 'fp32'), got {precision!r}"
        )
    seen = [np.asarray(a).dtype for a in arrays if a is not None]
    return np.dtype(
        np.float32 if (seen and all(dt in (np.float32, np.complex64) for dt in seen))
        else np.float64
    )


def _make_src_tgt_rows(
    n_balls: int, n_src_shared: int, s_off: np.ndarray | None,
    t_off: np.ndarray, nt: int,
) -> tuple[Any, Any]:
    tgt_rows = _make_uts_rows(t_off, np.arange(nt, dtype=np.int32))
    if s_off is not None:
        s_idx = np.arange(int(s_off[-1]), dtype=np.int32)
        return _make_uts_rows(s_off, s_idx), tgt_rows
    s_exp = np.arange(0, (n_balls + 1) * n_src_shared, n_src_shared, dtype=np.int64)
    src_rows = _make_uts_rows(
        s_exp, np.tile(np.arange(n_src_shared, dtype=np.int32), n_balls)
    )
    return src_rows, tgt_rows


@lru_cache(maxsize=64)
def _cached_src_tgt_rows(
    nb: int, nss: int, sb: bytes | None, tb: bytes, nt: int
) -> tuple[Any, Any]:
    return _make_src_tgt_rows(
        nb, nss, None if sb is None else np.frombuffer(sb, np.int64),
        np.frombuffer(tb, np.int64), nt,
    )


def _run_uts_poly_kernel(
    kind: str, *, parallel: bool, has_ord1: bool, n_balls: int, n_src_shared: int,
    s_off: np.ndarray | None, t_off: np.ndarray, n_rec: int,
    centers: np.ndarray, sources: np.ndarray, targets: np.ndarray,
    charges: np.ndarray | None = None, forces: np.ndarray | None = None,
    normals: np.ndarray | None = None, dipoles: np.ndarray | None = None,
    scalars: tuple[tuple[str, float], ...] = (), dtype: np.dtype[Any] | None = None,
) -> np.ndarray:
    """Execute a Loopty polynomial TS kernel in ``float64`` or ``float32``."""
    dt = np.dtype(np.float64 if dtype is None else dtype)
    dt_s = "<f4" if dt == np.float32 else "<f8"
    has_dip = bool(normals is not None and dipoles is not None)
    n_src, nt = int(sources.shape[0]), int(targets.shape[0])
    if n_balls <= 4096:
        sb = None if s_off is None else as_i64(s_off).tobytes()
        src_rows, tgt_rows = _cached_src_tgt_rows(
            int(n_balls), int(n_src_shared), sb, as_i64(t_off).tobytes(), nt
        )
    else:
        src_rows, tgt_rows = _make_src_tgt_rows(
            n_balls, n_src_shared, s_off, t_off, nt
        )
    lv, inv_l = _cached_l_tables(n_rec, dt_s)
    is_el = kind == "ts_elasticity_3d"
    out = np.zeros((nt, 3) if is_el else nt, dtype=dt)
    kw: dict[str, Any] = {
        "centers": np.ascontiguousarray(centers, dtype=dt),
        "sources": np.ascontiguousarray(sources, dtype=dt),
        "targets": np.ascontiguousarray(targets, dtype=dt),
        "src_idx": src_rows, "tgt_idx": tgt_rows,
        "l_vals": lv, "inv_l": inv_l, "out": out,
        **{sk: dt.type(sv) for sk, sv in scalars},
    }
    if is_el:
        kw["forces"] = np.ascontiguousarray(forces, dtype=dt)
    else:
        kw["charges"] = np.ascontiguousarray(charges, dtype=dt)
        kw["normals"] = (
            np.ascontiguousarray(normals, dtype=dt)
            if has_dip and normals is not None else np.zeros((n_src, 3), dtype=dt)
        )
        kw["dipoles"] = (
            np.ascontiguousarray(dipoles, dtype=dt)
            if has_dip and dipoles is not None else np.zeros(n_src, dtype=dt)
        )
    _uts_kernel(kind, dt_s, parallel=parallel, has_ord1=has_ord1, has_dip=has_dip)(
        **kw
    )
    return out


_cached_uts_bound_plan = _run_uts_poly_kernel


def _set_uts_omp_threads(n_threads: int) -> None:
    set_num_threads(max(1, int(n_threads)))


def universal_ts_c_available() -> bool:
    """Return True when the Loopty Native-C and AOT helpers are ready."""
    return bool(native_c_available() and _uts_aot_available())


def _normalize_batched_inputs(
    sources: np.ndarray, targets: np.ndarray, centers: np.ndarray,
    src_offsets: np.ndarray | None, tgt_offsets: np.ndarray | None,
) -> tuple[
    np.ndarray, np.ndarray, np.ndarray, np.ndarray | None, np.ndarray, int, int
]:
    """Normalize single-ball or multi-ball inputs into CSR C-contiguous arrays."""
    s_arr, c_arr = as_f64(sources).reshape(-1, 3), as_f64(centers).reshape(-1, 3)
    nb, t_raw = int(c_arr.shape[0]), np.asarray(targets, dtype=np.float64)
    if t_raw.ndim == 3:
        if t_raw.shape[0] != nb:
            raise ValueError(f"targets leading dim {t_raw.shape[0]} != n_balls {nb}")
        if tgt_offsets is None:
            m = int(t_raw.shape[1])
            tgt_offsets = np.arange(0, (nb + 1) * m, m, dtype=np.int32)
    t_arr = as_f64(t_raw).reshape(-1, 3)
    if tgt_offsets is not None:
        t_off = as_i32(tgt_offsets).ravel()
    elif nb == 1 or t_arr.shape[0] % nb == 0:
        step = t_arr.shape[0] // nb
        t_off = (
            np.array([0, t_arr.shape[0]], dtype=np.int32) if nb == 1
            else np.arange(0, t_arr.shape[0] + 1, step, dtype=np.int32)
        )
    else:
        raise ValueError(
            "tgt_offsets required when targets.shape[0] not divisible by n_balls"
        )
    s_off = None if src_offsets is None else as_i32(src_offsets).ravel()
    return c_arr, s_arr, t_arr, s_off, t_off, nb, int(s_arr.shape[0])


def _legendre_s_d(
    alpha: np.ndarray, rho2: np.ndarray, n_max: int, need_d: bool, lam: float = 0.5
) -> tuple[np.ndarray, np.ndarray | None]:
    """Compute Gegenbauer/Legendre ``S_l`` and optionally derivative ``D_l``."""
    s = np.zeros((n_max + 1, alpha.shape[0]))
    s[0] = 1.0
    if n_max >= 1:
        s[1] = 2.0 * lam * alpha
    for ell in range(2, n_max + 1):
        s[ell] = (
            2.0 * (ell + lam - 1.0) * alpha * s[ell - 1]
            - (ell + 2.0 * lam - 2.0) * rho2 * s[ell - 2]
        ) / ell
    if not need_d:
        return s, None
    d = np.zeros((n_max + 2, alpha.shape[0]))
    d[1] = 2.0 * lam
    for ell in range(2, n_max + 2):
        d[ell] = alpha * d[ell - 1] + (ell - 1 + 2.0 * lam) * s[ell - 1]
    return s, d


def _gegenbauer_to_legendre_matrix(order: int, lam: float) -> np.ndarray:
    """Compute exact connection matrix ``Gamma[l, k]`` for Gegenbauer to Legendre."""
    p = int(order)
    t_gl, w_gl = cached_leggauss(p + 2)
    c_mat, _ = _legendre_s_d(t_gl, np.ones_like(t_gl), p, False, lam=lam)
    sc = 0.5 * (2.0 * np.arange(p + 1, dtype=np.float64) + 1.0)
    gam = ((w_gl[None, :] * c_mat) @ legvander(t_gl, p)) * sc[None, :]
    gam[np.abs(gam) < 1e-14 * (float(np.max(np.abs(gam))) + 1.0)] = 0.0
    return as_f64(gam)
