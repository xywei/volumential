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
    """Resolve real working dtype (``float32``/``float64``) from precision."""
    norm = _normalize_precision(precision)
    if norm in ("fp32", "fp64"):
        return np.dtype(np.float32 if norm == "fp32" else np.float64)
    if norm != "auto":
        raise ValueError(
            "universal_target_specific supports precision in "
            f"('auto', 'fp64', 'fp32'), got {precision!r}"
        )
    seen = [np.asarray(a).dtype for a in arrays if a is not None]
    if seen and all(dt in (np.float32, np.complex64) for dt in seen):
        return np.dtype(np.float32)
    return np.dtype(np.float64)


def _make_src_tgt_rows_uncached(
    n_balls: int, n_src_shared: int, s_off: np.ndarray | None,
    t_off: np.ndarray, nt: int,
) -> tuple[Any, Any]:
    """Construct immutable Loopty ``Rows`` CSR index tables for balls."""
    tgt_rows = _make_uts_rows(t_off, np.arange(nt, dtype=np.int32))
    if s_off is not None:
        src_rows = _make_uts_rows(s_off, np.arange(int(s_off[-1]), dtype=np.int32))
    else:
        s_exp = np.arange(
            0, (n_balls + 1) * n_src_shared, n_src_shared, dtype=np.int64
        )
        src_rows = _make_uts_rows(
            s_exp, np.tile(np.arange(n_src_shared, dtype=np.int32), n_balls)
        )
    return src_rows, tgt_rows


@lru_cache(maxsize=64)
def _cached_uts_src_tgt_rows(
    n_balls: int, n_src_shared: int, s_off_bytes: bytes | None,
    t_off_bytes: bytes, nt: int,
) -> tuple[Any, Any]:
    """Memoize immutable Loopty Rows CSR index tables across repeated calls."""
    t_off = np.frombuffer(t_off_bytes, dtype=np.int64)
    s_off = (
        None if s_off_bytes is None else np.frombuffer(s_off_bytes, dtype=np.int64)
    )
    return _make_src_tgt_rows_uncached(n_balls, n_src_shared, s_off, t_off, nt)


def _build_uts_src_tgt_rows(
    n_balls: int, n_src_shared: int, s_off: np.ndarray | None,
    t_off: np.ndarray, nt: int,
) -> tuple[Any, Any]:
    """Construct (or retrieve cached) Loopty Rows CSR indices for balls."""
    if n_balls <= 4096:
        sb = None if s_off is None else as_i64(s_off).tobytes()
        return _cached_uts_src_tgt_rows(
            int(n_balls), int(n_src_shared), sb, as_i64(t_off).tobytes(), int(nt)
        )
    return _make_src_tgt_rows_uncached(n_balls, n_src_shared, s_off, t_off, nt)


def _assemble_uts_kwargs(
    kind: str, dt: np.dtype[Any], dt_s: str, n_rec: int,
    src_rows: Any, tgt_rows: Any, bufs: dict[str, np.ndarray],
    out: np.ndarray, scalars: tuple[tuple[str, float], ...],
) -> dict[str, Any]:
    """Assemble common Loopty polynomial TS kernel keyword arguments."""
    lv, inv_l, inv_2lp3, inv_2lm1 = _cached_l_tables(n_rec, dt_s)
    kw: dict[str, Any] = {
        **bufs, "src_idx": src_rows, "tgt_idx": tgt_rows,
        "l_vals": lv, "inv_l": inv_l, "out": out,
    }
    if kind in ("ts_biharmonic_3d", "ts_elasticity_3d"):
        kw["inv_2lp3"], kw["inv_2lm1"] = inv_2lp3, inv_2lm1
    for sk, sv in scalars:
        kw[sk] = dt.type(sv)
    return kw


@lru_cache(maxsize=24)
def _cached_uts_bound_plan(
    kind: str, dtype_str: str, parallel: bool, has_ord1: bool, has_dip: bool,
    n_balls: int, n_src_shared: int, n_src: int, nt: int, n_rec: int,
    s_off_bytes: bytes | None, t_off_bytes: bytes,
    scalars: tuple[tuple[str, float], ...],
) -> tuple[dict[str, np.ndarray], np.ndarray, Any]:
    """Bind one Loopty polynomial TS kernel onto reusable staging buffers."""
    dt = np.dtype(dtype_str)
    src_rows, tgt_rows = _cached_uts_src_tgt_rows(
        n_balls, n_src_shared, s_off_bytes, t_off_bytes, nt
    )
    bufs: dict[str, np.ndarray] = {
        "centers": np.empty((n_balls, 3), dtype=dt),
        "sources": np.empty((n_src, 3), dtype=dt),
        "targets": np.empty((nt, 3), dtype=dt),
    }
    if kind == "ts_elasticity_3d":
        bufs["forces"] = np.empty((n_src, 3), dtype=dt)
        out_buf = np.empty((nt, 3), dtype=dt)
    else:
        bufs["charges"] = np.empty(n_src, dtype=dt)
        bufs["normals"] = np.zeros((n_src, 3), dtype=dt)
        bufs["dipoles"] = np.zeros(n_src, dtype=dt)
        out_buf = np.empty(nt, dtype=dt)
    kw = _assemble_uts_kwargs(
        kind, dt, dtype_str, n_rec, src_rows, tgt_rows, bufs, out_buf, scalars
    )
    kern = _uts_kernel(
        kind, dtype_str, parallel=parallel, has_ord1=has_ord1, has_dip=has_dip
    )
    return bufs, out_buf, kern.bind(**kw)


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
    if n_balls <= 4096 and n_src <= 131072 and nt <= 131072:
        sb = None if s_off is None else as_i64(s_off).tobytes()
        bufs, out_buf, fn = _cached_uts_bound_plan(
            kind, dt_s, bool(parallel), bool(has_ord1), has_dip, int(n_balls),
            int(n_src_shared), n_src, nt, int(n_rec), sb,
            as_i64(t_off).tobytes(), scalars,
        )
        for k, a in (
            ("centers", centers), ("sources", sources), ("targets", targets),
            ("forces", forces), ("charges", charges),
            ("normals", normals if has_dip else None),
            ("dipoles", dipoles if has_dip else None),
        ):
            if a is not None and k in bufs:
                np.copyto(bufs[k], a, casting="unsafe")
        fn()
        return out_buf.copy()

    src_rows, tgt_rows = _build_uts_src_tgt_rows(
        n_balls, n_src_shared, s_off, t_off, nt
    )
    out = np.zeros((nt, 3) if kind == "ts_elasticity_3d" else nt, dtype=dt)
    bufs = {
        "centers": np.ascontiguousarray(centers, dtype=dt),
        "sources": np.ascontiguousarray(sources, dtype=dt),
        "targets": np.ascontiguousarray(targets, dtype=dt),
    }
    if kind == "ts_elasticity_3d":
        bufs["forces"] = np.ascontiguousarray(forces, dtype=dt)
    else:
        bufs["charges"] = np.ascontiguousarray(charges, dtype=dt)
        bufs["normals"] = (
            np.ascontiguousarray(normals, dtype=dt)
            if has_dip and normals is not None else np.zeros((n_src, 3), dtype=dt)
        )
        bufs["dipoles"] = (
            np.ascontiguousarray(dipoles, dtype=dt)
            if has_dip and dipoles is not None else np.zeros(n_src, dtype=dt)
        )
    kw = _assemble_uts_kwargs(
        kind, dt, dt_s, n_rec, src_rows, tgt_rows, bufs, out, scalars
    )
    _uts_kernel(
        kind, dt_s, parallel=parallel, has_ord1=has_ord1, has_dip=has_dip
    )(**kw)
    return out


def _set_uts_omp_threads(n_threads: int) -> None:
    """Configure OpenMP thread count via :func:`loopty.runtime.set_num_threads`."""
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
    n_balls, t_raw = int(c_arr.shape[0]), np.asarray(targets, dtype=np.float64)
    if t_raw.ndim == 3:
        if t_raw.shape[0] != n_balls:
            raise ValueError(
                f"targets leading dim {t_raw.shape[0]} != n_balls {n_balls}"
            )
        m_per, t_arr = int(t_raw.shape[1]), as_f64(t_raw).reshape(-1, 3)
        if tgt_offsets is None:
            tgt_offsets = np.arange(0, (n_balls + 1) * m_per, m_per, dtype=np.int32)
    else:
        t_arr = as_f64(t_raw).reshape(-1, 3)
    if tgt_offsets is None:
        if n_balls == 1:
            t_off = np.array([0, t_arr.shape[0]], dtype=np.int32)
        elif t_arr.shape[0] % n_balls == 0:
            step = t_arr.shape[0] // n_balls
            t_off = np.arange(0, t_arr.shape[0] + 1, step, dtype=np.int32)
        else:
            raise ValueError(
                "tgt_offsets required when targets.shape[0] not divisible by n_balls"
            )
    else:
        t_off = as_i32(tgt_offsets).ravel()
    s_off = None if src_offsets is None else as_i32(src_offsets).ravel()
    return c_arr, s_arr, t_arr, s_off, t_off, n_balls, int(s_arr.shape[0])


def _gegenbauer_to_legendre_matrix(order: int, lam: float) -> np.ndarray:
    """Compute exact connection matrix ``Gamma[l, k]`` for Gegenbauer to Legendre."""
    p = int(order)
    t_gl, w_gl = cached_leggauss(p + 2)
    v_leg = legvander(t_gl, p)
    c_mat = np.zeros((p + 2, p + 1), dtype=np.float64)
    c_mat[:, 0] = 1.0
    if p >= 1:
        c_mat[:, 1] = 2.0 * lam * t_gl
    for ell in range(2, p + 1):
        c_mat[:, ell] = (
            2.0 * (ell + lam - 1.0) * t_gl * c_mat[:, ell - 1]
            - (ell + 2.0 * lam - 2.0) * c_mat[:, ell - 2]
        ) / float(ell)
    sc = 0.5 * (2.0 * np.arange(p + 1, dtype=np.float64) + 1.0)
    gam = ((w_gl[:, None] * c_mat).T @ v_leg) * sc[None, :]
    gam[np.abs(gam) < 1e-14 * (float(np.max(np.abs(gam))) + 1.0)] = 0.0
    return as_f64(gam)
