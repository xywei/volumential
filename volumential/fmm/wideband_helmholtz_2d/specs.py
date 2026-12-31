# SPDX-License-Identifier: MIT
"""Config, result types, and normalization facades for 2D wideband FMM."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Literal

import numpy as np

from volumential.fmm._wideband_core import (
    build_adaptive_tree_pair_dict,
    make_readonly as _make_readonly,  # noqa: F401
    normalize_dipoles_dim,
    normalize_points_dim,
    rows_view as _rows,  # noqa: F401
    validate_wideband_config,
)


#: Supported 2D Helmholtz kernel normalizations.
Helmholtz2DNormalization = Literal["green", "hankel"]

#: Explicit layout selector for 2D point coordinate arrays.
PointsLayout2D = Literal["auto", "2xN", "Nx2"]

#: Maximum scratch bytes for chunked high-frequency Rokhlin signature buffers.
_SIG_CHUNK_BYTES: int = 4 * 1024 * 1024

#: Maximum persistent far-field workspace bytes.
_MAX_PERSISTENT_WS_BYTES: int = 64 * 1024 * 1024


def _load_c_lib(real_dtype_str: str = "<f8") -> Any | None:
    """Load the compiled 100%-Loopty 2D wideband ``StageBundle`` handle."""
    try:
        from volumential.fmm._wideband_2d_kernels import (
            load_wideband_2d_aot_helpers,
        )
    except ImportError:
        return None
    return load_wideband_2d_aot_helpers(real_dtype_str)


def wideband_helmholtz_2d_c_available() -> bool:
    """Return ``True`` when the compiled Loopty 2D wideband backend is available."""
    try:
        from volumential.fmm._wideband_2d_kernels import (
            wideband_2d_aot_helpers_available,
        )
    except ImportError:
        return False
    return wideband_2d_aot_helpers_available()


@dataclass(frozen=True)
class WidebandHelmholtz2DConfig:
    """Configuration for :class:`WidebandHelmholtz2DFMM`.

    Parameters
    ----------
    k:
        Helmholtz wavenumber (real positive or complex with ``Im(k) >= 0``).
    tol:
        Target relative accuracy tolerance (e.g. ``1e-6``, ``1e-9``, ``1e-12``).
    ncrit:
        Optional maximum sources/targets per adaptive leaf box.
    max_level:
        Maximum adaptive quadtree depth (``1 <= max_level <= 28``).
    normalization:
        ``"green"`` (:math:`\\frac{i}{4} H_0^{(1)}(kr)`) or ``"hankel"``
        (:math:`H_0^{(1)}(kr)`).
    crossover_kh:
        Optional manual low-to-high frequency crossover :math:`k h`.
    use_native_c:
        Use OpenMP-parallel compiled Loopty when ``True``; ``False`` forces
        serial Loopty execution and the pure-NumPy tree builder.
    num_threads:
        Optional OpenMP thread count override.
    points_layout:
        Coordinate layout selector (``"auto"``, ``"2xN"``, or ``"Nx2"``).
    dtype:
        Output/evaluation complex precision (``complex128`` or ``complex64``).
    """

    k: complex = 1.0
    tol: float = 1e-6
    ncrit: int | None = None
    max_level: int = 24
    normalization: Helmholtz2DNormalization = "green"
    crossover_kh: float | None = None
    use_native_c: bool = True
    num_threads: int | None = None
    points_layout: PointsLayout2D = "auto"
    dtype: np.dtype[Any] | type | str = "complex128"

    def __post_init__(self) -> None:
        """Validate configuration parameters."""
        validate_wideband_config(
            dim=2,
            k=self.k,
            tol=self.tol,
            ncrit=self.ncrit,
            max_level=self.max_level,
            max_level_upper=28,
            normalization=self.normalization,
            valid_normalizations=("green", "hankel"),
            points_layout=self.points_layout,
            valid_layouts=("auto", "2xN", "Nx2"),
            crossover_kh=self.crossover_kh,
            num_threads=self.num_threads,
            dtype=self.dtype,
        )


@dataclass
class WidebandHelmholtz2DResult:
    """Output container returned by :meth:`WidebandHelmholtz2DFMM.evaluate`."""

    potential: np.ndarray
    grad: np.ndarray | None
    timings: dict[str, float]
    stats: dict[str, Any]


@dataclass
class _LevelOps:
    """Precomputed translation operators for a single quadtree level."""

    level: int
    h: float
    p: int
    rscale: float
    is_high: bool
    L_rokhlin: int
    P_sig: int
    m2l_low_t_r: np.ndarray | None = None
    m2l_low_t_i: np.ndarray | None = None
    T14_r: np.ndarray | None = None
    T14_i: np.ndarray | None = None
    pack_bins: np.ndarray | None = None
    pack_sc_r: np.ndarray | None = None
    pack_sc_i: np.ndarray | None = None
    unpack_bins: np.ndarray | None = None
    unpack_sc_r: np.ndarray | None = None
    unpack_sc_i: np.ndarray | None = None
    m2m_pack_bins: np.ndarray | None = None
    m2m_pack_sc_r: np.ndarray | None = None
    m2m_pack_sc_i: np.ndarray | None = None
    l2l_unpack_bins: np.ndarray | None = None
    l2l_unpack_sc_r: np.ndarray | None = None
    l2l_unpack_sc_i: np.ndarray | None = None
    m2l_d4_chunks: tuple[Any, ...] = ()
    m2m_hi_chunks: tuple[Any, ...] = ()
    l2l_hi_chunks: tuple[Any, ...] = ()
    m2m_low_t_r: np.ndarray | None = None
    m2m_low_t_i: np.ndarray | None = None
    l2l_low_t_r: np.ndarray | None = None
    l2l_low_t_i: np.ndarray | None = None
    shift_up_r: np.ndarray | None = None
    shift_up_i: np.ndarray | None = None
    shift_dn_r: np.ndarray | None = None
    shift_dn_i: np.ndarray | None = None


_F64_2D: np.dtype[Any] = np.dtype(np.float64)


def _normalize_points_2d(
    pts: np.ndarray,
    layout: PointsLayout2D,
    name: str,
    real_dtype: np.dtype[Any] = _F64_2D,
) -> tuple[np.ndarray, np.ndarray]:
    """Normalize a 2D point cloud into contiguous ``(x, y)`` arrays."""
    x, y = normalize_points_dim(
        pts, dim=2, layout=layout, name=name, real_dtype=real_dtype
    )
    return x, y


def _normalize_dipoles_2d(
    n_src: int,
    dipstr: np.ndarray | None,
    dipvec: np.ndarray | None,
    dipoles: np.ndarray | None,
    layout: PointsLayout2D,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray] | None:
    """Normalize dipole inputs into contiguous ``(px_r, px_i, py_r, py_i)``."""
    res = normalize_dipoles_dim(2, n_src, dipstr, dipvec, dipoles, layout)
    if res is None:
        return None
    return res[0], res[1], res[2], res[3]


def _auto_ncrit(n_total: int, tol: float, kd: float) -> int:
    """Choose a balanced leaf capacity ``ncrit`` for 2D wideband Helmholtz FMM."""
    if n_total <= 256:
        return max(16, n_total)
    digits = max(3.0, -math.log10(max(tol, 1e-15)))
    base = round(24.0 + 4.5 * digits)
    if kd > 500.0:
        base = max(base, 64)
    return max(32, min(base, 128))


def _build_tree_and_lists_numpy(
    sx: np.ndarray,
    sy: np.ndarray,
    tx: np.ndarray,
    ty: np.ndarray,
    same_src_tgt: bool,
    root_cx: float,
    root_cy: float,
    root_side: float,
    ncrit: int,
    max_level: int,
) -> dict[str, Any]:
    """Pure-NumPy builder for the adaptive quadtree and Lists 1--4."""
    return build_adaptive_tree_pair_dict(
        2,
        (sx, sy),
        (tx, ty),
        same_src_tgt=same_src_tgt,
        root_center=(root_cx, root_cy),
        root_side=root_side,
        ncrit=ncrit,
        max_level=max_level,
        use_native_c=False,
        key_style="wh2d",
    )
