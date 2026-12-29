# SPDX-License-Identifier: MIT
"""Loopty Native-C/AOT helpers, CSR batch normalization, and Gegenbauer matrix."""

from __future__ import annotations

from functools import lru_cache
from typing import Any

import numpy as np
from numpy.polynomial.legendre import leggauss, legvander

from volumential._runtime.native_c_backend import native_c_available
from volumential.fmm._universal_ts_kernels import (
    cached_l_tables as _cached_l_tables,
    load_universal_ts_aot_helpers as _load_uts_aot_helpers,
    make_uts_rows as _make_uts_rows,
    native_c_universal_ts_kernel as _uts_kernel,
    universal_ts_aot_helpers_available as _uts_aot_available,
)


# ---------------------------------------------------------------------------
# 1. Loopty Native-C & Verified AOT Backend Helpers
# ---------------------------------------------------------------------------


@lru_cache(maxsize=64)
def _cached_uts_src_tgt_rows(
    n_balls: int,
    n_src_shared: int,
    s_off_bytes: bytes | None,
    t_off_bytes: bytes,
    nt: int,
) -> tuple[Any, Any]:
    """Memoize immutable Loopty Rows CSR index tables across repeated calls."""
    t_off = np.frombuffer(t_off_bytes, dtype=np.int64)
    tgt_idx = np.arange(nt, dtype=np.int32)
    tgt_rows = _make_uts_rows(t_off, tgt_idx)
    if s_off_bytes is not None:
        s_off = np.frombuffer(s_off_bytes, dtype=np.int64)
        n_s = int(s_off[-1])
        src_idx = np.arange(n_s, dtype=np.int32)
        src_rows = _make_uts_rows(s_off, src_idx)
    else:
        s_off_exp = np.arange(
            0, (n_balls + 1) * n_src_shared, n_src_shared, dtype=np.int64
        )
        src_idx = np.tile(np.arange(n_src_shared, dtype=np.int32), n_balls)
        src_rows = _make_uts_rows(s_off_exp, src_idx)
    return src_rows, tgt_rows


def _build_uts_src_tgt_rows(
    n_balls: int,
    n_src_shared: int,
    s_off: np.ndarray | None,
    t_off: np.ndarray,
    nt: int,
) -> tuple[Any, Any]:
    """Construct (or retrieve cached) Loopty Rows CSR indices for balls."""
    if n_balls <= 4096:
        t_b = np.ascontiguousarray(t_off, dtype=np.int64).tobytes()
        s_b = (
            None
            if s_off is None
            else np.ascontiguousarray(s_off, dtype=np.int64).tobytes()
        )
        return _cached_uts_src_tgt_rows(
            int(n_balls), int(n_src_shared), s_b, t_b, int(nt)
        )
    tgt_idx = np.arange(nt, dtype=np.int32)
    tgt_rows = _make_uts_rows(t_off, tgt_idx)
    if s_off is not None:
        n_s = int(s_off[-1])
        src_idx = np.arange(n_s, dtype=np.int32)
        src_rows = _make_uts_rows(s_off, src_idx)
    else:
        s_off_exp = np.arange(
            0, (n_balls + 1) * n_src_shared, n_src_shared, dtype=np.int64
        )
        src_idx = np.tile(np.arange(n_src_shared, dtype=np.int32), n_balls)
        src_rows = _make_uts_rows(s_off_exp, src_idx)
    return src_rows, tgt_rows


@lru_cache(maxsize=16)
def _cached_uts_bound_plan(
    kind: str,
    parallel: bool,
    has_ord1: bool,
    n_balls: int,
    n_src_shared: int,
    n_src: int,
    nt: int,
    n_rec: int,
    s_off_bytes: bytes | None,
    t_off_bytes: bytes,
    scalars: tuple[tuple[str, float], ...],
) -> tuple[dict[str, np.ndarray], np.ndarray, Any]:
    """Bind one Loopty polynomial TS kernel onto reusable staging buffers."""
    src_rows, tgt_rows = _cached_uts_src_tgt_rows(
        n_balls, n_src_shared, s_off_bytes, t_off_bytes, nt
    )
    l_vals, inv_l, inv_2lp3, inv_2lm1 = _cached_l_tables(n_rec)
    bufs: dict[str, np.ndarray] = {
        "centers": np.empty((n_balls, 3), dtype=np.float64),
        "sources": np.empty((n_src, 3), dtype=np.float64),
        "targets": np.empty((nt, 3), dtype=np.float64),
    }
    is_vec = kind == "ts_elasticity_3d"
    if is_vec:
        bufs["forces"] = np.empty((n_src, 3), dtype=np.float64)
        out_buf = np.empty((nt, 3), dtype=np.float64)
    else:
        bufs["charges"] = np.empty(n_src, dtype=np.float64)
        out_buf = np.empty(nt, dtype=np.float64)
        if kind.endswith("_full"):
            bufs["normals"] = np.empty((n_src, 3), dtype=np.float64)
            bufs["dipoles"] = np.empty(n_src, dtype=np.float64)
    kw: dict[str, Any] = {
        **bufs,
        "src_idx": src_rows,
        "tgt_idx": tgt_rows,
        "l_vals": l_vals,
        "inv_l": inv_l,
        "out": out_buf,
    }
    if kind in (
        "ts_biharmonic_3d_mono",
        "ts_biharmonic_3d_full",
        "ts_elasticity_3d",
    ):
        kw["inv_2lp3"] = inv_2lp3
        kw["inv_2lm1"] = inv_2lm1
    for sk, sv in scalars:
        kw[sk] = sv
    kern = _uts_kernel(kind, "<f8", parallel=parallel, has_ord1=has_ord1)
    return bufs, out_buf, kern.bind(**kw)


def _run_uts_poly_kernel(
    kind: str,
    *,
    parallel: bool,
    has_ord1: bool,
    n_balls: int,
    n_src_shared: int,
    s_off: np.ndarray | None,
    t_off: np.ndarray,
    n_rec: int,
    centers: np.ndarray,
    sources: np.ndarray,
    targets: np.ndarray,
    charges: np.ndarray | None = None,
    forces: np.ndarray | None = None,
    normals: np.ndarray | None = None,
    dipoles: np.ndarray | None = None,
    scalars: tuple[tuple[str, float], ...] = (),
) -> np.ndarray:
    """Execute a Loopty polynomial TS kernel via cached bound plan or direct."""
    n_src = int(sources.shape[0])
    nt = int(targets.shape[0])
    if n_balls <= 4096 and n_src <= 131072 and nt <= 131072:
        t_b = np.ascontiguousarray(t_off, dtype=np.int64).tobytes()
        s_b = (
            None
            if s_off is None
            else np.ascontiguousarray(s_off, dtype=np.int64).tobytes()
        )
        bufs, out_buf, fn = _cached_uts_bound_plan(
            kind,
            bool(parallel),
            bool(has_ord1),
            int(n_balls),
            int(n_src_shared),
            n_src,
            nt,
            int(n_rec),
            s_b,
            t_b,
            scalars,
        )
        np.copyto(bufs["centers"], centers)
        np.copyto(bufs["sources"], sources)
        np.copyto(bufs["targets"], targets)
        if forces is not None:
            np.copyto(bufs["forces"], forces)
        if charges is not None:
            np.copyto(bufs["charges"], charges)
        if normals is not None and "normals" in bufs:
            np.copyto(bufs["normals"], normals)
        if dipoles is not None and "dipoles" in bufs:
            np.copyto(bufs["dipoles"], dipoles)
        fn()
        return out_buf.copy()

    src_rows, tgt_rows = _build_uts_src_tgt_rows(
        n_balls, n_src_shared, s_off, t_off, nt
    )
    l_vals, inv_l, inv_2lp3, inv_2lm1 = _cached_l_tables(n_rec)
    out = (
        np.zeros((nt, 3), dtype=np.float64)
        if kind == "ts_elasticity_3d"
        else np.zeros(nt, dtype=np.float64)
    )
    kw: dict[str, Any] = {
        "centers": centers,
        "sources": sources,
        "src_idx": src_rows,
        "targets": targets,
        "tgt_idx": tgt_rows,
        "l_vals": l_vals,
        "inv_l": inv_l,
        "out": out,
    }
    if forces is not None:
        kw["forces"] = forces
    if charges is not None:
        kw["charges"] = charges
    if normals is not None and kind.endswith("_full"):
        kw["normals"] = normals
    if dipoles is not None and kind.endswith("_full"):
        kw["dipoles"] = dipoles
    if kind in (
        "ts_biharmonic_3d_mono",
        "ts_biharmonic_3d_full",
        "ts_elasticity_3d",
    ):
        kw["inv_2lp3"] = inv_2lp3
        kw["inv_2lm1"] = inv_2lm1
    for sk, sv in scalars:
        kw[sk] = sv
    kern = _uts_kernel(kind, "<f8", parallel=parallel, has_ord1=has_ord1)
    kern(**kw)
    return out


def _set_uts_omp_threads(n_threads: int) -> None:
    """Configure OpenMP thread count for compiled Loopty/AOT runs."""
    aot = _load_uts_aot_helpers()
    if aot is not None and "set_omp_threads_uts_c" in aot.external_function_names:
        aot["set_omp_threads_uts_c"](max(1, int(n_threads)))


def universal_ts_c_available() -> bool:
    """Return True when the Loopty Native-C and AOT helpers are ready."""
    return bool(native_c_available() and _uts_aot_available())



def _normalize_batched_inputs(
    sources: np.ndarray,
    targets: np.ndarray,
    centers: np.ndarray,
    src_offsets: np.ndarray | None,
    tgt_offsets: np.ndarray | None,
) -> tuple[
    np.ndarray, np.ndarray, np.ndarray, np.ndarray | None, np.ndarray, int, int
]:
    """Normalize single-ball or multi-ball inputs into CSR C-contiguous arrays."""
    s_arr = np.ascontiguousarray(sources, dtype=np.float64).reshape(-1, 3)
    c_raw = np.asarray(centers, dtype=np.float64)
    if c_raw.ndim == 1:
        c_arr = np.ascontiguousarray(c_raw.reshape(1, 3), dtype=np.float64)
    else:
        c_arr = np.ascontiguousarray(c_raw, dtype=np.float64).reshape(-1, 3)
    n_balls = int(c_arr.shape[0])

    t_raw = np.asarray(targets, dtype=np.float64)
    if t_raw.ndim == 1:
        t_arr = np.ascontiguousarray(t_raw.reshape(1, 3), dtype=np.float64)
    elif t_raw.ndim == 3:
        # (n_balls, M, 3)
        if t_raw.shape[0] != n_balls:
            raise ValueError(
                f"targets leading dim {t_raw.shape[0]} != n_balls {n_balls}"
            )
        m_per = int(t_raw.shape[1])
        t_arr = np.ascontiguousarray(t_raw.reshape(-1, 3), dtype=np.float64)
        if tgt_offsets is None:
            tgt_offsets = np.arange(0, (n_balls + 1) * m_per, m_per, dtype=np.int32)
    else:
        t_arr = np.ascontiguousarray(t_raw, dtype=np.float64).reshape(-1, 3)

    if tgt_offsets is None:
        if n_balls == 1:
            t_off = np.array([0, t_arr.shape[0]], dtype=np.int32)
        elif t_arr.shape[0] % n_balls == 0:
            step = t_arr.shape[0] // n_balls
            t_off = np.arange(0, t_arr.shape[0] + 1, step, dtype=np.int32)
        else:
            raise ValueError(
                "tgt_offsets is required when targets.shape[0] "
                "is not divisible by n_balls"
            )
    else:
        t_off = np.ascontiguousarray(tgt_offsets, dtype=np.int32).ravel()

    s_off = (
        None
        if src_offsets is None
        else np.ascontiguousarray(src_offsets, dtype=np.int32).ravel()
    )
    return c_arr, s_arr, t_arr, s_off, t_off, n_balls, int(s_arr.shape[0])


def _gegenbauer_to_legendre_matrix(order: int, lam: float) -> np.ndarray:
    """Compute exact connection matrix ``Gamma[l, k]`` for Gegenbauer to Legendre."""
    p = int(order)
    t_gl, w_gl = leggauss(p + 2)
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
    scales = 0.5 * (2.0 * np.arange(p + 1, dtype=np.float64) + 1.0)
    gam = ((w_gl[:, None] * c_mat).T @ v_leg) * scales[None, :]
    gam[np.abs(gam) < 1e-14 * (float(np.max(np.abs(gam))) + 1.0)] = 0.0
    return np.ascontiguousarray(gam, dtype=np.float64)

