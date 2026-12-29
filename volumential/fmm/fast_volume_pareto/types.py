# SPDX-License-Identifier: MIT
"""Configuration, timing dataclasses, constants, and low-level helpers."""

from __future__ import annotations

import math
from dataclasses import dataclass
from functools import lru_cache
from typing import Literal

import numpy as np


#: Supported constant-coefficient 3D elliptic PDE kernel families.
ParetoKernelKind = Literal["laplace", "yukawa"]


#: Execution backend selector (``"auto"`` uses compiled C99+OpenMP+AVX2).
ParetoBackend = Literal["auto", "c", "numpy"]


#: Solver family selector for Pareto-frontier volume evaluation.
ParetoSolverKind = Literal["sog_fmm", "native_dmk"]


_INV_4PI: float = 1.0 / (4.0 * math.pi)


_MAX_C_Q: int = 64


_MAX_C_SH_P: int = 48


#: Canonical 1D cross-level positive center shifts (in coarser-box units).
CROSS_LEVEL_SHIFTS_POS: tuple[float, ...] = (0.25, 0.75, 1.25)


#: Full 1D cross-level center shifts ``(-1.25, -0.75, -0.25, 0.25, 0.75, 1.25)``.
CROSS_LEVEL_SHIFTS_ALL: tuple[float, ...] = (-1.25, -0.75, -0.25, 0.25, 0.75, 1.25)


#: Map from quarter-unit integer shift ``{-5,-3,-1,1,3,5}`` to shift table index.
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


def _as_ro_i32(arr: np.ndarray) -> np.ndarray:
    """Return a contiguous, read-only ``int32`` copy for cached Loopty checks."""
    out = np.ascontiguousarray(arr, dtype=np.int32).copy()
    out.setflags(write=False)
    return out


def _as_ro_f64(arr: np.ndarray) -> np.ndarray:
    """Return a contiguous, read-only ``float64`` copy for cached Loopty checks."""
    out = np.ascontiguousarray(arr, dtype=np.float64).copy()
    out.setflags(write=False)
    return out


def _build_sh_2d_tables(
    order: int,
    a_nm: np.ndarray,
    b_nm: np.ndarray,
    sec_c: np.ndarray,
    sub_c: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Pack flat 1D Schmidt recurrence tables into dense 2D Loopty lookup tables."""
    p = int(order)
    a_mat = np.zeros((p + 1, p + 1), dtype=np.float64)
    b_mat = np.zeros((p + 1, p + 1), dtype=np.float64)
    sh_cos = np.zeros((p + 1, p + 1), dtype=np.int32)
    sh_sin = np.zeros((p + 1, p + 1), dtype=np.int32)
    for m in range(p):
        a_mat[m + 1, m] = float(sub_c[m])
    for n in range(p + 1):
        sh_cos[n, 0] = n * n
        for m in range(1, n + 1):
            sh_cos[n, m] = n * n + 2 * m - 1
            sh_sin[n, m] = n * n + 2 * m
        for m in range(n - 1):
            idx_ab = n * (n + 1) + m
            a_mat[n, m] = float(a_nm[idx_ab])
            b_mat[n, m] = float(b_nm[idx_ab])
    sec_shift = np.ascontiguousarray(sec_c[1 : p + 1], dtype=np.float64)
    return (
        _as_ro_f64(a_mat),
        _as_ro_f64(b_mat),
        _as_ro_f64(sec_shift),
        _as_ro_i32(sh_cos),
        _as_ro_i32(sh_sin),
    )


def _read_vmhwm_mb() -> float:
    """Read Linux process peak resident set size (``VmHWM``) in MiB."""
    try:
        with open("/proc/self/status", encoding="utf-8") as fh:
            for line in fh:
                if line.startswith("VmHWM:"):
                    parts = line.split()
                    return float(parts[1]) / 1024.0
    except OSError:
        pass
    try:
        import resource

        return float(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss) / 1024.0
    except Exception:
        return 0.0
