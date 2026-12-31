# SPDX-License-Identifier: MIT
"""Types, configs, timing records, and validation helpers for fast native FMM."""

from __future__ import annotations

import math
import os
from dataclasses import dataclass, fields, replace
from typing import Any, Literal

import numpy as np

from volumential._runtime.precision import PrecisionPolicy
from volumential.fmm.list1_factored_table import FactoringMode
from volumential.fmm.list1_fold import List1Fold
from volumential.fmm.near_field_selection import (
    DensityKind,
    NearFieldMethod,
    NearFieldOption,
)


FastKernelKind = str
KernelNormalization = Literal["green", "raw"]
PointsLayout = Literal["auto", "3xN", "Nx3"]
_INV_4PI: float = 1.0 / (4.0 * math.pi)
_FOUR_PI: float = 4.0 * math.pi
_METHOD_OF_TABLE: dict[tuple[FactoringMode, bool], NearFieldMethod] = {
    ("pde_conforming", True): "folded_pde", ("pde_conforming", False): "pde",
    ("exact_orbit", True): "folded_svd", ("exact_orbit", False): "svd",
}


def _c(arr: Any, dtype: Any = np.float64) -> np.ndarray:
    """Return a C-contiguous NumPy array with *dtype*."""
    return np.ascontiguousarray(arr, dtype=dtype)


def _ro(arr: Any, dtype: Any = np.int32) -> np.ndarray:
    """Return a read-only C-contiguous NumPy array with *dtype*."""
    out = np.ascontiguousarray(arr, dtype=dtype)
    out.setflags(write=False)
    return out


def _csr_offsets(counts: np.ndarray, dtype: Any = np.int32) -> np.ndarray:
    """Prefix-sum 1D *counts* into a length-``len(counts)+1`` CSR offset array."""
    out = np.zeros(int(counts.size) + 1, dtype=dtype)
    np.cumsum(counts, dtype=dtype, out=out[1:])
    return out


def _override_config[T](base: T, **overrides: Any) -> T:
    """Return *base* dataclass with all non-``None`` *overrides* applied."""
    bad = overrides.keys() - {f.name for f in fields(base)}  # type: ignore[arg-type]
    if bad:
        raise TypeError(f"unexpected keyword argument {sorted(bad)[0]!r}")
    kw = {k: v for k, v in overrides.items() if v is not None}
    return replace(base, **kw) if kw else base  # type: ignore[type-var]


def _validate_kernel_args(
    kernel: str, kappa: float, normalization: str = "green"
) -> tuple[FastKernelKind, float, KernelNormalization, float]:
    """Validate kernel, screening parameter, and normalization scale."""
    from volumential.kernels.registry import resolve_kernel

    knl, kap = str(kernel).lower().strip(), float(kappa)
    norm = str(normalization).lower().strip()
    if knl not in ("laplace", "yukawa"):
        raise ValueError(f"unsupported kernel={kernel!r}")
    resolve_kernel(knl)
    if (not math.isfinite(kap) or kap < 0.0
            or (knl == "laplace" and kap != 0.0)
            or (knl == "yukawa" and kap <= 0.0)):
        raise ValueError(f"invalid kappa={kappa!r} for {knl}")
    if norm not in ("green", "raw"):
        raise ValueError(f"unsupported normalization={normalization!r}")
    is_g = norm == "green"
    return knl, kap, "green" if is_g else "raw", _INV_4PI if is_g else 1.0


def _normalize_points_3d(
    sources: np.ndarray, *, points_layout: PointsLayout = "auto"
) -> tuple[np.ndarray, np.ndarray, np.ndarray, int]:
    """Accept ``(3, N)`` or ``(N, 3)`` points and return SoA ``(x, y, z, n)``."""
    layout = str(points_layout)
    if layout not in ("auto", "3xN", "Nx3"):
        raise ValueError(f"unsupported points_layout={points_layout!r}")
    arr = np.asarray(sources, dtype=np.float64)
    if arr.ndim != 2 or (layout == "auto" and 3 not in arr.shape):
        raise ValueError(f"sources must be (3, N) or (N, 3), got {arr.shape!r}")
    if (layout == "3xN" and arr.shape[0] != 3) or (
        layout == "Nx3" and arr.shape[1] != 3
    ):
        raise ValueError(f"points_layout={layout!r} mismatches shape {arr.shape!r}")
    use_3xn = layout == "3xN" or (
        layout == "auto" and arr.shape[0] == 3 and arr.shape[1] != 3
    )
    rows = arr if use_3xn else arr.T
    x, y, z = (_c(rows[d]) for d in range(3))
    return x, y, z, int(x.size)


def _select_point_fmm_order(tol: float, *, kappa_b: float = 0.0) -> int:
    """Select spherical-harmonic order *p* for scattered 3D point clouds."""
    tol_f = float(tol)
    if not math.isfinite(tol_f) or not 0.0 < tol_f <= 0.1:
        raise ValueError(f"tol must lie in (0, 0.1], got {tol!r}")
    base_p = math.ceil(math.log(1.3 * tol_f) / math.log(0.405))
    return max(4, min(34, base_p + math.ceil(0.35 * max(0.0, float(kappa_b)))))


def _select_point_fmm_level(
    n_points: int, *, kernel: FastKernelKind, tol: float,
    order: int | None, max_leaf_size: int | None,
) -> int:
    """Select balanced uniform octree depth *L* minimizing near + far time."""
    if n_points <= 1024:
        return 0
    if max_leaf_size is not None:
        target = max(8, int(max_leaf_size))
    else:
        eff_p = _select_point_fmm_order(float(tol)) if order is None else int(order)
        lo, hi, c = (48, 180, 0.55) if kernel == "yukawa" else (56, 220, 0.65)
        target = max(lo, min(hi, round(c * eff_p * eff_p)))
    return max(2, min(6, round(math.log2(max(1.0, n_points / target)) / 3.0)))


def _openmp_threads() -> int:
    """Return the number of threads that OpenMP will use, as far as is known."""
    first = os.environ.get("OMP_NUM_THREADS", "").split(",")[0].strip()
    if first.isdigit() and int(first) > 0:
        return int(first)
    return len(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else (
        os.cpu_count() or 1
    )


def _scale_for_work_dtype(
    arr: np.ndarray, work_dtype: np.dtype[Any], name: str
) -> tuple[float, float]:
    """Validate finiteness and return ``(arr_max, scale)`` for *work_dtype*."""
    arr_max = float(np.max(np.abs(arr)))
    if not math.isfinite(arr_max):
        raise ValueError(f"{name} contain non-finite values")
    need = arr_max > 0.0 and (
        work_dtype != np.dtype(np.float64) or arr_max > 1.0e100 or arr_max < 1.0e-100
    )
    return arr_max, (arr_max if need else 1.0)


@dataclass(frozen=True)
class _BaseFMMConfig:
    """Shared far-field and kernel configuration fields."""

    kernel: FastKernelKind = "laplace"
    kappa: float = 0.0
    tol: float = 1.0e-9
    order: int | None = None
    precision: str = "auto"
    precision_policy: PrecisionPolicy | None = None
    use_merge_shift: bool = True
    m2m_mode: str = "auto"
    points_layout: PointsLayout = "auto"


@dataclass(frozen=True)
class FastNativePointFMMConfig(_BaseFMMConfig):
    """Configuration for :class:`FastNativePointFMM`."""

    normalization: KernelNormalization = "green"
    level: int | None = None
    max_leaf_size: int | None = None


@dataclass(frozen=True)
class FastNativeVolumeFMMConfig(_BaseFMMConfig):
    """Configuration for :class:`FastNativeVolumeFMM`."""

    level: int = 3
    quad_order: int = 4
    domain: tuple[float, float] = (-1.0, 1.0)
    factoring_mode: FactoringMode | None = None
    use_c_list1_driver: bool = True
    use_table_cache: bool = True
    list1_fold: List1Fold = "auto"
    near_field: NearFieldOption = "auto"
    density: DensityKind = "resolved"
    near_field_max_bytes: int | None = None


@dataclass(frozen=True)
class _BaseFMMTiming:
    """Shared FMM stage timings (seconds) with ``to_dict`` helper."""

    near_field_s: float
    far_field_s: float
    p2m_s: float
    m2m_s: float
    m2l_s: float
    l2l_s: float
    l2p_s: float
    total_s: float

    def to_dict(self) -> dict[str, float]:
        """Return timing breakdown as a plain ``dict[str, float]``."""
        return {f.name: float(getattr(self, f.name)) for f in fields(self)}


@dataclass(frozen=True)
class FastNativePointFMMTiming(_BaseFMMTiming):
    """End-to-end timing breakdown (seconds) for :class:`FastNativePointFMM`."""

    tree_setup_s: float
    reorder_s: float


@dataclass(frozen=True)
class FastNativeVolumeFMMTiming(_BaseFMMTiming):
    """End-to-end timing breakdown (seconds) for :class:`FastNativeVolumeFMM`."""

    setup_s: float
