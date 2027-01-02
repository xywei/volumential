# SPDX-License-Identifier: MIT
"""Configuration, timing dataclasses, constants, analytical reference & helpers."""

from __future__ import annotations

import math
from dataclasses import dataclass
from functools import lru_cache
from typing import Any, Literal

import numpy as np
from numpy.polynomial.legendre import leggauss
from scipy.special import erf


ParetoKernelKind = str
ParetoBackend = Literal["auto", "c", "numpy"]
ParetoSolverKind = Literal["sog_fmm", "native_dmk"]
_INV_4PI, _MAX_C_Q, _MAX_C_SH_P = 1.0 / (4.0 * math.pi), 64, 48
CROSS_LEVEL_SHIFTS_POS: tuple[float, ...] = (0.25, 0.75, 1.25)
CROSS_LEVEL_SHIFTS_ALL: tuple[float, ...] = (-1.25, -0.75, -0.25, 0.25, 0.75, 1.25)
_SHIFT_Q4_TO_IDX: dict[int, int] = {-5: 0, -3: 1, -1: 2, 1: 3, 3: 4, 5: 5}


@dataclass(frozen=True)
class FastSOGList1Timing:
    """Wall-clock timing and throughput metrics for :class:`FastSOGList1Engine`."""

    setup_s: float
    apply_s: float
    total_flops: int
    attained_gflops: float
    backend_used: str


@dataclass(frozen=True)
class ParetoVolumeTiming:
    """Stage timings, memory, and throughput breakdown for Pareto volume solvers."""

    setup_s: float
    near_s: float
    far_s: float
    cross_level_s: float
    total_s: float
    counted_flops: int
    attained_gflops: float
    peak_rss_mb: float
    n_boxes: int
    n_leaves: int
    n_dof: int


@dataclass(frozen=True)
class ParetoVolumeConfig:
    """Pareto-optimal solver, order, and tree-depth configuration."""

    solver: ParetoSolverKind
    quad_order: int
    min_leaf_level: int
    max_leaf_level: int
    tol: float
    adaptive: bool
    kernel: ParetoKernelKind
    kappa: float
    domain: tuple[float, float]
    rationale: str


@lru_cache(maxsize=1)
def pareto_native_c_available() -> bool:
    """Return ``True`` if Loopty compiled Native-C / AOT kernels are available."""
    try:
        from volumential.fmm._pareto_kernels import native_c_pareto_kernel

        native_c_pareto_kernel("sog_accum_modes", "<f8", parallel=False)
        return True
    except Exception:
        return False


def _i32(arr: Any) -> np.ndarray:
    """Return a C-contiguous ``int32`` view/copy."""
    return np.ascontiguousarray(arr, dtype=np.int32)


def _f64(arr: Any) -> np.ndarray:
    """Return a C-contiguous ``float64`` view/copy."""
    return np.ascontiguousarray(arr, dtype=np.float64)


def _as_ro(arr: np.ndarray, dt: Any) -> np.ndarray:
    """Return a contiguous, read-only copy cast to *dt* for Loopty checks."""
    out = np.ascontiguousarray(arr, dtype=dt).copy()
    out.setflags(write=False)
    return out


def _as_ro_i32(arr: np.ndarray) -> np.ndarray:
    """Return a contiguous, read-only ``int32`` copy for cached Loopty checks."""
    return _as_ro(arr, np.int32)


def _as_ro_f64(arr: np.ndarray) -> np.ndarray:
    """Return a contiguous, read-only ``float64`` copy for cached Loopty checks."""
    return _as_ro(arr, np.float64)


def _unit_gl_pts_w(dim: int, quad_order: int) -> tuple[np.ndarray, np.ndarray]:
    """Return unit-box tensor GL points ``(q^dim, dim)`` and weights ``(q^dim,)``."""
    xr, wr = leggauss(int(quad_order))
    xu, wu = 0.5 * xr, 0.5 * wr
    pts = _f64(np.column_stack(
        [g.ravel() for g in np.meshgrid(*([xu] * dim), indexing="ij")]
    ))
    uw = wu
    for _ in range(dim - 1):
        uw = np.multiply.outer(uw, wu)
    return pts, _f64(uw.ravel())


def _reshape_leaf_input(
    f_leaves: np.ndarray, n_leaves: int, n_q: int, base_dtype: Any
) -> tuple[np.ndarray, np.dtype[Any], tuple[int, ...]]:
    """Validate and reshape leaf density array to contiguous ``(n_leaves, n_q)``."""
    ina = np.asarray(f_leaves)
    dt, osh = np.result_type(ina.dtype, base_dtype), ina.shape
    if ina.ndim == 1 and ina.size == n_leaves * n_q:
        return np.ascontiguousarray(ina.reshape(n_leaves, n_q), dt), dt, osh
    if osh == (n_leaves, n_q):
        return np.ascontiguousarray(ina, dt), dt, osh
    raise ValueError(f"Expected {(n_leaves, n_q)}, got {osh}")


def _build_sh_2d_tables(
    order: int, a_nm: np.ndarray, b_nm: np.ndarray,
    sec_c: np.ndarray, sub_c: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Pack flat 1D Schmidt recurrence tables into dense 2D Loopty tables."""
    p = int(order)
    a_m, b_m = np.zeros((p + 1, p + 1)), np.zeros((p + 1, p + 1))
    sh_c, sh_s = (np.zeros((p + 1, p + 1), np.int32) for _ in range(2))
    idx = np.arange(p)
    a_m[idx + 1, idx] = sub_c[:p]
    for n in range(p + 1):
        sh_c[n, 0] = n * n
        for m in range(1, n + 1):
            sh_c[n, m], sh_s[n, m] = n * n + 2 * m - 1, n * n + 2 * m
        for m in range(n - 1):
            k = n * (n + 1) + m
            a_m[n, m], b_m[n, m] = float(a_nm[k]), float(b_nm[k])
    return (
        _as_ro_f64(a_m), _as_ro_f64(b_m), _as_ro_f64(sec_c[1 : p + 1]),
        _as_ro_i32(sh_c), _as_ro_i32(sh_s),
    )


def _read_vmhwm_mb() -> float:
    """Read Linux process peak resident set size (``VmHWM``) in MiB."""
    try:
        with open("/proc/self/status", encoding="utf-8") as fh:
            for line in fh:
                if line.startswith("VmHWM:"):
                    return float(line.split()[1]) / 1024.0
    except OSError:
        pass
    try:
        import resource

        return float(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss) / 1024.0
    except Exception:
        return 0.0


def eval_gaussian_laplace_potential_3d(
    pts_3xn: np.ndarray, centers: np.ndarray, alphas: np.ndarray,
    weights: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Evaluate exact 3D free-space Laplace ``(f, u)`` for a sum of Gaussians."""
    pts = np.asarray(pts_3xn, float)
    ctrs, als = np.atleast_2d(np.asarray(centers, float)), np.atleast_1d(
        np.asarray(alphas, float)
    )
    ws = (
        np.ones(als.size) if weights is None
        else np.atleast_1d(np.asarray(weights, float))
    )
    n_pts, sqpi = int(pts.shape[1]), math.sqrt(math.pi)
    f_tot, u_tot = np.zeros(n_pts), np.zeros(n_pts)
    for a, w, c in zip(als.tolist(), ws.tolist(), ctrs, strict=True):
        r2 = (pts[0] - c[0]) ** 2 + (pts[1] - c[1]) ** 2 + (pts[2] - c[2]) ** 2
        f_tot += w * np.exp(-a * r2)
        r = np.sqrt(r2)
        sr = math.sqrt(a) * r
        sm, val = sr < 1e-4, np.empty(n_pts)
        if np.any(sm):
            s2 = sr[sm] ** 2
            val[sm] = (w / (2.0 * a)) * (
                1.0 - s2 / 3.0 + s2 * s2 / 10.0 - s2**3 / 42.0
            )
        if np.any(~sm):
            val[~sm] = w * (sqpi / (4.0 * a**1.5)) * (erf(sr[~sm]) / r[~sm])
        u_tot += val
    return f_tot, u_tot


_UNIFORM_TIERS = (
    (5e-4, 8, 2, 2, "L=2 (64 boxes) q=8 minimizes DOFs and List-1 FLOPs at 1e-3"),
    (5e-6, 10, 2, 2, "L=2 (64 boxes) q=10 hits 1e-5 with L3-resident SOG sweeps"),
    (5e-8, 12, 2, 2, "L=2 (64 boxes) q=12 achieves 1e-7 with minimal far-field"),
    (5e-10, 14, 2, 2, "L=2 (64 boxes) q=14 achieves 1e-9 on AVX2 SOG sweeps"),
    (0.0, 16, 2, 2, "L=2 (64 boxes) q=16 achieves <=1e-10 with 262k DOFs"),
)
_ADAPTIVE_TIERS = (
    (5e-4, 6, 1, 5, "Adaptive q=6 (L=1..5) resolves sharp spikes cheaply at 1e-3"),
    (5e-6, 8, 1, 6, "Adaptive q=8 (L=1..6) balances local SOG and depth at 1e-5"),
    (5e-8, 10, 1, 6, "Adaptive q=10 (L=1..6) cuts box count sharply at 1e-7"),
    (5e-10, 12, 1, 6, "Adaptive q=12 (L=1..6) reaches 1e-9 with <300 MB RSS"),
    (0.0, 12, 1, 7, "Adaptive q=12 (L=1..7) reaches <=1e-10 with SOG List-3/4"),
)


def select_pareto_volume_config(
    tol: float, *, adaptive: bool = False, kernel: ParetoKernelKind = "laplace",
    kappa: float = 0.0, domain: tuple[float, float] = (-1.0, 1.0),
    solver: ParetoSolverKind | None = None,
) -> ParetoVolumeConfig:
    """Select Pareto-optimal ``(solver, quad_order, tree_levels)`` for *tol*."""
    tol_f = float(tol)
    if not math.isfinite(tol_f) or not (0.0 < tol_f < 1.0):
        raise ValueError(f"tol must lie in (0, 1), got {tol!r}")
    for thresh, q, min_l, max_l, note in (
        _ADAPTIVE_TIERS if adaptive else _UNIFORM_TIERS
    ):
        if tol_f >= thresh:
            return ParetoVolumeConfig(
                "sog_fmm" if solver is None else solver, q, min_l, max_l, tol_f,
                bool(adaptive), kernel, float(kappa),
                (float(domain[0]), float(domain[1])), note,
            )
    raise AssertionError("unreachable")
