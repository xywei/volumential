# SPDX-License-Identifier: MIT
"""Types, configs, timing records, and validation helpers for fast native FMM."""

from __future__ import annotations

import math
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
from volumential.tree.geometry import normalize_points


FastKernelKind = str
KernelNormalization = Literal["green", "raw"]
PointsLayout = Literal["auto", "3xN", "Nx3"]
_INV_4PI, _FOUR_PI = 1.0 / (4.0 * math.pi), 4.0 * math.pi
_METHOD_OF_TABLE: dict[tuple[FactoringMode, bool], NearFieldMethod] = {
    ("pde_conforming", True): "folded_pde", ("pde_conforming", False): "pde",
    ("exact_orbit", True): "folded_svd", ("exact_orbit", False): "svd",
}


def _c(arr: Any, dtype: Any = np.float64) -> np.ndarray:
    return np.ascontiguousarray(arr, dtype=dtype)


def _ro(arr: Any, dtype: Any = np.int32) -> np.ndarray:
    out = np.ascontiguousarray(arr, dtype=dtype)
    out.setflags(write=False)
    return out


def _csr_offsets(counts: np.ndarray, dtype: Any = np.int32) -> np.ndarray:
    out = np.zeros(int(counts.size) + 1, dtype=dtype)
    np.cumsum(counts, dtype=dtype, out=out[1:])
    return out


def _override_config[T](base: T, **overrides: Any) -> T:
    if bad := overrides.keys() - {f.name for f in fields(base)}:  # type: ignore[arg-type]
        raise TypeError(f"unexpected keyword argument {sorted(bad)[0]!r}")
    kw = {k: v for k, v in overrides.items() if v is not None}
    return replace(base, **kw) if kw else base  # type: ignore[type-var]


def _validate_kernel_args(
    kernel: str, kappa: float, normalization: str = "green"
) -> tuple[FastKernelKind, float, KernelNormalization, float]:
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
    return knl, kap, ("green" if is_g else "raw"), (_INV_4PI if is_g else 1.0)


def _normalize_points_3d(
    sources: np.ndarray, *, points_layout: PointsLayout = "auto"
) -> tuple[np.ndarray, np.ndarray, np.ndarray, int]:
    layout = str(points_layout)
    if layout not in ("auto", "3xN", "Nx3"):
        raise ValueError(f"unsupported points_layout={points_layout!r}")
    arr = np.asarray(sources, dtype=np.float64)
    eff = "Nx3" if (layout == "auto" and arr.shape == (3, 3)) else layout
    pts, _ = normalize_points(arr, dim=3, layout=eff)  # type: ignore[arg-type]
    return _c(pts[0]), _c(pts[1]), _c(pts[2]), int(pts.shape[1])


def _validate_target_indices(target_indices: np.ndarray, n: int) -> np.ndarray:
    t_idx = _c(target_indices, np.int64)
    if t_idx.ndim != 1:
        raise ValueError(f"target_indices must be 1D, got {t_idx.shape!r}")
    if t_idx.size and (int(t_idx.min()) < 0 or int(t_idx.max()) >= n):
        raise IndexError("target_indices out of range [0, N)")
    return t_idx


def _select_point_fmm_order(tol: float, *, kappa_b: float = 0.0) -> int:
    tol_f = float(tol)
    if not math.isfinite(tol_f) or not 0.0 < tol_f <= 0.1:
        raise ValueError(f"tol must lie in (0, 0.1], got {tol!r}")
    base_p = math.ceil(math.log(1.3 * tol_f) / math.log(0.405))
    return max(4, min(34, base_p + math.ceil(0.35 * max(0.0, float(kappa_b)))))


def _select_point_fmm_level(
    n_points: int, *, kernel: FastKernelKind, tol: float,
    order: int | None, max_leaf_size: int | None,
) -> int:
    if n_points <= 1024:
        return 0
    if max_leaf_size is not None:
        target = max(8, int(max_leaf_size))
    else:
        p = _select_point_fmm_order(float(tol)) if order is None else int(order)
        lo, hi, c = (48, 180, 0.55) if kernel == "yukawa" else (56, 220, 0.65)
        target = max(lo, min(hi, round(c * p * p)))
    return max(2, min(6, round(math.log2(max(1.0, n_points / target)) / 3.0)))


def _scale_for_work_dtype(
    arr: np.ndarray, work_dtype: np.dtype[Any], name: str
) -> tuple[float, float]:
    m = float(np.max(np.abs(arr)))
    if not math.isfinite(m):
        raise ValueError(f"{name} contain non-finite values")
    need = m > 0.0 and (
        work_dtype != np.dtype(np.float64) or m > 1.0e100 or m < 1.0e-100
    )
    return m, (m if need else 1.0)


def _record_timing(
    owner: Any, cls: Any, timing_data: dict[str, float] | None, *,
    t_near: float, t_p2m: float, t_m2m: float, t_m2l: float, t_l2l: float,
    t_l2p: float, total_s: float, **extra: float,
) -> None:
    rec = cls(
        near_field_s=t_near, far_field_s=t_p2m + t_m2m + t_m2l + t_l2l + t_l2p,
        p2m_s=t_p2m, m2m_s=t_m2m, m2l_s=t_m2l, l2l_s=t_l2l, l2p_s=t_l2p,
        total_s=total_s, **extra,
    )
    owner.last_timing = rec
    if timing_data is not None:
        timing_data.update(rec.to_dict())


@dataclass(frozen=True)
class _BaseFMMConfig:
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
