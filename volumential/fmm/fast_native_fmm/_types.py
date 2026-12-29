# SPDX-License-Identifier: MIT
"""Types, configs, timing records, and validation helpers for fast native FMM."""

from __future__ import annotations

import math
import os
from dataclasses import dataclass
from typing import Literal

import numpy as np

from volumential._runtime.precision import PrecisionPolicy
from volumential.fmm.list1_factored_table import FactoringMode
from volumential.fmm.list1_fold import List1Fold
from volumential.fmm.near_field_selection import (
    DensityKind,
    NearFieldMethod,
    NearFieldOption,
)


#: Supported 3D kernel families for fast native FMM.
FastKernelKind = Literal["laplace", "yukawa"]

#: Supported kernel normalizations (``1/(4*pi*r)`` or raw ``1/r``).
KernelNormalization = Literal["green", "raw"]

#: Explicit layout selector for 3D point coordinate arrays.
PointsLayout = Literal["auto", "3xN", "Nx3"]

_INV_4PI: float = 1.0 / (4.0 * math.pi)
_FOUR_PI: float = 4.0 * math.pi




def _validate_kernel_args(
    kernel: str,
    kappa: float,
    normalization: str = "green",
) -> tuple[FastKernelKind, float, KernelNormalization, float]:
    """Validate kernel, screening parameter, and normalization scale."""
    knl = str(kernel).lower().strip()
    if knl not in ("laplace", "yukawa"):
        raise ValueError(
            f"unsupported kernel={kernel!r}; expected 'laplace' or 'yukawa'"
        )
    kap = float(kappa)
    if not math.isfinite(kap) or kap < 0.0:
        raise ValueError(f"kappa must be finite and >= 0, got {kappa!r}")
    if knl == "laplace":
        if kap != 0.0:
            raise ValueError(f"laplace kernel requires kappa=0.0, got {kappa!r}")
    elif kap <= 0.0:
        raise ValueError(f"yukawa kernel requires kappa > 0, got {kappa!r}")

    norm = str(normalization).lower().strip()
    if norm == "green":
        scale = _INV_4PI
    elif norm == "raw":
        scale = 1.0
    else:
        raise ValueError(
            f"unsupported normalization={normalization!r}; expected 'green' or 'raw'"
        )
    return (
        "laplace" if knl == "laplace" else "yukawa",
        kap,
        "green" if norm == "green" else "raw",
        scale,
    )


def _normalize_points_3d(
    sources: np.ndarray,
    *,
    points_layout: PointsLayout = "auto",
) -> tuple[np.ndarray, np.ndarray, np.ndarray, int]:
    """Accept ``(3, N)`` or ``(N, 3)`` points and return SoA ``(x, y, z, n)``.

    Parameters
    ----------
    sources:
        2D array of 3D point coordinates.
    points_layout:
        ``"auto"`` (default: treats ``(3, N)`` with ``N != 3`` as coordinate-first
        and ``(N, 3)`` including ``(3, 3)`` as point-first), ``"3xN"``
        (coordinate-first), or ``"Nx3"`` (point-first).
    """
    layout = str(points_layout)
    if layout not in ("auto", "3xN", "Nx3"):
        raise ValueError(
            f"unsupported points_layout={points_layout!r}; "
            "expected 'auto', '3xN', or 'Nx3'"
        )
    arr = np.asarray(sources, dtype=np.float64)
    if arr.ndim != 2:
        raise ValueError(
            f"sources must have shape (3, N) or (N, 3), got {arr.shape!r}"
        )
    if layout == "3xN":
        if arr.shape[0] != 3:
            raise ValueError(
                f"points_layout='3xN' requires shape (3, N), got {arr.shape!r}"
            )
        use_3xn = True
    elif layout == "Nx3":
        if arr.shape[1] != 3:
            raise ValueError(
                f"points_layout='Nx3' requires shape (N, 3), got {arr.shape!r}"
            )
        use_3xn = False
    else:
        if arr.shape[0] != 3 and arr.shape[1] != 3:
            raise ValueError(
                f"sources must have shape (3, N) or (N, 3), got {arr.shape!r}"
            )
        use_3xn = arr.shape[0] == 3 and arr.shape[1] != 3

    if use_3xn:
        x = np.ascontiguousarray(arr[0], dtype=np.float64)
        y = np.ascontiguousarray(arr[1], dtype=np.float64)
        z = np.ascontiguousarray(arr[2], dtype=np.float64)
    else:
        x = np.ascontiguousarray(arr[:, 0], dtype=np.float64)
        y = np.ascontiguousarray(arr[:, 1], dtype=np.float64)
        z = np.ascontiguousarray(arr[:, 2], dtype=np.float64)
    return x, y, z, int(x.size)




@dataclass(frozen=True)
class FastNativePointFMMConfig:
    """Configuration for :class:`FastNativePointFMM`."""

    kernel: FastKernelKind = "laplace"
    kappa: float = 0.0
    tol: float = 1.0e-9
    order: int | None = None
    normalization: KernelNormalization = "green"
    level: int | None = None
    max_leaf_size: int | None = None
    precision: str = "auto"
    precision_policy: PrecisionPolicy | None = None
    use_merge_shift: bool = True
    m2m_mode: str = "auto"
    points_layout: PointsLayout = "auto"


@dataclass(frozen=True)
class FastNativePointFMMTiming:
    """End-to-end timing breakdown (seconds) for :class:`FastNativePointFMM`."""

    tree_setup_s: float
    near_field_s: float
    far_field_s: float
    p2m_s: float
    m2m_s: float
    m2l_s: float
    l2l_s: float
    l2p_s: float
    reorder_s: float
    total_s: float

    def to_dict(self) -> dict[str, float]:
        """Return timing breakdown as a plain ``dict[str, float]``."""
        return {
            "tree_setup_s": float(self.tree_setup_s),
            "near_field_s": float(self.near_field_s),
            "far_field_s": float(self.far_field_s),
            "p2m_s": float(self.p2m_s),
            "m2m_s": float(self.m2m_s),
            "m2l_s": float(self.m2l_s),
            "l2l_s": float(self.l2l_s),
            "l2p_s": float(self.l2p_s),
            "reorder_s": float(self.reorder_s),
            "total_s": float(self.total_s),
        }


def _select_point_fmm_order(tol: float, *, kappa_b: float = 0.0) -> int:
    """Select spherical-harmonic order *p* for scattered 3D point clouds.

    Scattered points can reach box corners ``(±0.5, ±0.5, ±0.5)`` (radius
    :math:`\\sqrt{3}/2`), requiring a slightly tighter convergence factor than
    interior Gauss--Legendre volume nodes so relative :math:`L^2` error stays
    below *tol* across ``1e-3 .. 1e-12``.
    """
    tol_f = float(tol)
    if not math.isfinite(tol_f) or tol_f <= 0.0 or tol_f > 0.1:
        raise ValueError(f"tol must lie in (0, 0.1], got {tol!r}")
    base_p = math.ceil(math.log(1.3 * tol_f) / math.log(0.405))
    extra = math.ceil(0.35 * max(0.0, float(kappa_b)))
    return max(4, min(34, base_p + extra))


def _select_point_fmm_level(
    n_points: int,
    *,
    kernel: FastKernelKind,
    tol: float,
    order: int | None,
    max_leaf_size: int | None,
) -> int:
    """Select balanced uniform octree depth *L* minimizing near + far time."""
    if n_points <= 1024:
        return 0
    if max_leaf_size is not None:
        target_leaf = max(8, int(max_leaf_size))
    else:
        # Balance O(N * s) AVX2 Newton-3rd-law P2P vs O(N/s * p^3) ExpM2L.
        eff_p = _select_point_fmm_order(float(tol)) if order is None else int(order)
        if kernel == "yukawa":
            target_leaf = max(48, min(180, round(0.55 * eff_p * eff_p)))
        else:
            target_leaf = max(56, min(220, round(0.65 * eff_p * eff_p)))
    est_boxes = max(1.0, float(n_points) / float(target_leaf))
    lev = round(math.log2(est_boxes) / 3.0)
    return max(2, min(6, lev))




#: Near-field methods by ``(factoring_mode, folded)``.
_METHOD_OF_TABLE: dict[tuple[FactoringMode, bool], NearFieldMethod] = {
    ("pde_conforming", True): "folded_pde",
    ("pde_conforming", False): "pde",
    ("exact_orbit", True): "folded_svd",
    ("exact_orbit", False): "svd",
}


def _openmp_threads() -> int:
    """Return the number of threads that OpenMP will use, as far as is known."""
    first = os.environ.get("OMP_NUM_THREADS", "").split(",")[0].strip()
    if first.isdigit() and int(first) > 0:
        return int(first)
    try:
        return len(os.sched_getaffinity(0))
    except AttributeError:
        return os.cpu_count() or 1




@dataclass(frozen=True)
class FastNativeVolumeFMMConfig:
    """Configuration for :class:`FastNativeVolumeFMM`.

    :arg near_field: Near-field method, one of
        :data:`~volumential.fmm.near_field_selection.NearFieldOption` except
        ``"plain"``. ``"auto"`` takes the fastest measured one that *density* and
        *near_field_max_bytes* allow. A named method is used or refused with an
        error.
    :arg density: ``"resolved"``, or ``"any"`` for densities that the boxes do not
        resolve. ``"any"`` rules the PDE-conforming tables out.
    :arg near_field_max_bytes: Limit for the memory of the near field, held
        against an estimate before anything is built.
    :arg factoring_mode: Older option that fixes the kind of table. ``None``
        leaves it to *near_field*. ``solver.config`` keeps what was given, and
        ``solver.factoring_mode`` is the mode in use.
    :arg list1_fold: Older option that fixes whether mirrored neighbours share
        products. ``"auto"`` leaves it to *near_field*.
    """

    level: int = 3
    quad_order: int = 4
    kernel: FastKernelKind = "laplace"
    kappa: float = 0.0
    tol: float = 1.0e-9
    order: int | None = None
    domain: tuple[float, float] = (-1.0, 1.0)
    factoring_mode: FactoringMode | None = None
    precision: str = "auto"
    precision_policy: PrecisionPolicy | None = None
    use_merge_shift: bool = True
    m2m_mode: str = "auto"
    points_layout: PointsLayout = "auto"
    use_c_list1_driver: bool = True
    use_table_cache: bool = True
    list1_fold: List1Fold = "auto"
    near_field: NearFieldOption = "auto"
    density: DensityKind = "resolved"
    near_field_max_bytes: int | None = None


@dataclass(frozen=True)
class FastNativeVolumeFMMTiming:
    """End-to-end timing breakdown (seconds) for :class:`FastNativeVolumeFMM`."""

    setup_s: float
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
        return {
            "setup_s": float(self.setup_s),
            "near_field_s": float(self.near_field_s),
            "far_field_s": float(self.far_field_s),
            "p2m_s": float(self.p2m_s),
            "m2m_s": float(self.m2m_s),
            "m2l_s": float(self.m2l_s),
            "l2l_s": float(self.l2l_s),
            "l2p_s": float(self.l2p_s),
            "total_s": float(self.total_s),
        }


