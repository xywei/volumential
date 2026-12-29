# SPDX-License-Identifier: MIT
"""Config, result types, normalization, and C99 helpers for 2D wideband FMM."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Literal

import numpy as np

from volumential.tree.adaptive import (
    adaptive_tree_to_pair_dict,
    build_adaptive_tree_numpy,
)
from volumential.tree.geometry import normalize_points


#: Supported 2D Helmholtz kernel normalizations.
Helmholtz2DNormalization = Literal["green", "hankel"]

#: Explicit layout selector for 2D point coordinate arrays.
PointsLayout2D = Literal["auto", "2xN", "Nx2"]

#: Maximum scratch bytes for chunked high-frequency Rokhlin signature buffers.
_SIG_CHUNK_BYTES: int = 4 * 1024 * 1024

#: Maximum persistent far-field workspace bytes for pre-bound Loopty kernels.
_MAX_PERSISTENT_WS_BYTES: int = 64 * 1024 * 1024


# ---------------------------------------------------------------------------
# 1. Verified Loopty AOT External Helpers & Native-C Loopty Kernels
# ---------------------------------------------------------------------------


def _rows(values: np.ndarray, *, offsets: np.ndarray) -> Any:
    """Lazily construct a :class:`loopty.Rows` wrapper without top-level import."""
    from loopty import Rows

    return Rows(values, offsets=offsets)


def _load_c_lib() -> Any | None:
    """Load the SHA-256 verified 2D wideband AOT helper library."""
    try:
        from volumential.fmm._wideband_2d_kernels import (
            load_wideband_2d_aot_helpers,
        )
    except ImportError:
        return None
    return load_wideband_2d_aot_helpers()


def wideband_helmholtz_2d_c_available() -> bool:
    """Return ``True`` when the compiled Loopty + AOT 2D backend is available."""
    try:
        from volumential.fmm._wideband_2d_kernels import (
            wideband_2d_aot_helpers_available,
        )
    except ImportError:
        return False
    return wideband_2d_aot_helpers_available()


def _make_readonly(*arrays: np.ndarray) -> None:
    """Mark fixed index arrays read-only for Loopty ``auto_checking_once``."""
    for arr in arrays:
        arr.setflags(write=False)


# ---------------------------------------------------------------------------
# 4. Configuration, Result, and Per-Level Precomputed Operators
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class WidebandHelmholtz2DConfig:
    """Configuration for :class:`WidebandHelmholtz2DFMM`.

    Parameters
    ----------
    k:
        Helmholtz wavenumber (real positive or complex with
        ``Im(k) >= 0`` and ``|k| > 0``).
    tol:
        Target relative accuracy tolerance (e.g. ``1e-6``, ``1e-9``,
        ``1e-12``).
    ncrit:
        Maximum number of sources or targets per adaptive leaf box. If
        ``None``, selected automatically from problem size and tolerance.
    max_level:
        Maximum adaptive quadtree refinement depth.
    normalization:
        Kernel normalization: ``"green"`` for
        :math:`\\frac{i}{4} H_0^{(1)}(k r)` (matching Volumential PDEs and
        ``FMM2D``) or ``"hankel"`` for raw :math:`H_0^{(1)}(k r)`.
    crossover_kh:
        Optional manual override for the box-electrical-size threshold
        :math:`k h` above which Rokhlin diagonal translation is used. When
        ``None``, an FP64-safe crossover is chosen automatically per level.
    use_native_c:
        If ``True``, execute all tree, near-field, and far-field stages
        via the compiled C99+OpenMP backend (falling back to pure NumPy if
        no compiler is available). If ``False``, force the pure-NumPy path.
    num_threads:
        Optional OpenMP thread count override. ``None`` uses the runtime
        default (``OMP_NUM_THREADS``).
    points_layout:
        Coordinate array layout selector: ``"auto"``, ``"2xN"``, or
        ``"Nx2"``.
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

    def __post_init__(self) -> None:
        """Validate configuration parameters."""
        kc = complex(self.k)
        if not (math.isfinite(kc.real) and math.isfinite(kc.imag)):
            raise ValueError(f"k must be finite, got {self.k!r}")
        if abs(kc) == 0.0:
            raise ValueError("k must be nonzero for Helmholtz2D")
        if kc.imag < -1e-15:
            raise ValueError(
                f"Im(k) must be non-negative for outgoing Hankel kernel, got {kc!r}"
            )
        if kc.real < -1e-15:
            raise ValueError(f"Re(k) must be non-negative, got {kc!r}")
        if not (0.0 < self.tol < 1.0):
            raise ValueError(f"tol must be in (0, 1), got {self.tol!r}")
        if self.ncrit is not None and self.ncrit < 1:
            raise ValueError(f"ncrit must be >= 1, got {self.ncrit!r}")
        if self.max_level < 1 or self.max_level > 28:
            raise ValueError(f"max_level must be in [1, 28], got {self.max_level!r}")
        if self.normalization not in ("green", "hankel"):
            raise ValueError(f"unknown normalization={self.normalization!r}")
        if self.points_layout not in ("auto", "2xN", "Nx2"):
            raise ValueError(f"unknown points_layout={self.points_layout!r}")
        if self.num_threads is not None and self.num_threads < 1:
            raise ValueError(f"num_threads must be >= 1, got {self.num_threads!r}")


@dataclass
class WidebandHelmholtz2DResult:
    """Output container returned by :meth:`WidebandHelmholtz2DFMM.evaluate`.

    Parameters
    ----------
    potential:
        Complex potential evaluated at all target locations, shape
        ``(n_targets,)``.
    grad:
        Complex gradient ``(du/dx, du/dy)`` of shape ``(2, n_targets)``
        when ``pg == 2``, or ``None`` when ``pg == 1``.
    timings:
        Wall-clock timing breakdown in seconds (``tree_s``, ``setup_s``,
        ``near_s``, ``far_s``, ``total_s``, and sub-stage timings).
    stats:
        Diagnostic metadata including box counts, level orders, signature
        grid sizes, crossover level, backend, and peak far-field bytes.
    """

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
    # Low-frequency 40 canonical M2L matrices: (40, 2p+1, 2p+1) + transposed SIMD
    m2l_low_r: np.ndarray | None = None
    m2l_low_i: np.ndarray | None = None
    m2l_low_t_r: np.ndarray | None = None
    m2l_low_t_i: np.ndarray | None = None
    # High-frequency 7 canonical D4-orbit Rokhlin diagonal tables: (7, P_sig)
    T_high_r: np.ndarray | None = None
    T_high_i: np.ndarray | None = None
    # Mirrored 14-row quadrant layout (14, 4, P_sig // 4) for branchless SIMD D4 M2L
    T14_r: np.ndarray | None = None
    T14_i: np.ndarray | None = None
    # Precomputed Bessel <-> Fourier spectrum pack/unpack tables (read-only)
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
    # Precomputed read-only chunk plans for zero-overhead auto_checking_once
    m2l_d4_chunks: tuple[Any, ...] = ()
    m2m_hi_chunks: tuple[Any, ...] = ()
    l2l_hi_chunks: tuple[Any, ...] = ()
    # Upward/downward shift operators from child level ell+1 to parent level ell:
    # Low-to-low: (4, 2p_p+1, 2p_c+1) and transposed for unit-stride output SIMD
    m2m_low_r: np.ndarray | None = None
    m2m_low_i: np.ndarray | None = None
    m2m_low_t_r: np.ndarray | None = None
    m2m_low_t_i: np.ndarray | None = None
    l2l_low_r: np.ndarray | None = None
    l2l_low_i: np.ndarray | None = None
    l2l_low_t_r: np.ndarray | None = None
    l2l_low_t_i: np.ndarray | None = None
    # High-freq parent shifts: exp(-/+ i k d_q . s(theta)) of shape (4, P_sig)
    shift_up_r: np.ndarray | None = None
    shift_up_i: np.ndarray | None = None
    shift_dn_r: np.ndarray | None = None
    shift_dn_i: np.ndarray | None = None


def _normalize_points_2d(
    pts: np.ndarray,
    layout: PointsLayout2D,
    name: str,
) -> tuple[np.ndarray, np.ndarray]:
    """Normalize a 2D point cloud into contiguous FP64 ``(x, y)`` arrays."""
    coords, _ = normalize_points(pts, dim=2, layout=layout, name=name)
    return (
        np.ascontiguousarray(coords[0], dtype=np.float64),
        np.ascontiguousarray(coords[1], dtype=np.float64),
    )


def _normalize_dipoles_2d(
    n_src: int,
    dipstr: np.ndarray | None,
    dipvec: np.ndarray | None,
    dipoles: np.ndarray | None,
    layout: PointsLayout2D,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray] | None:
    """Normalize dipole inputs into contiguous ``(px_r, px_i, py_r, py_i)``."""
    if dipoles is not None and (dipstr is not None or dipvec is not None):
        raise ValueError(
            "Specify either 'dipoles' or ('dipstr', 'dipvec'), not both."
        )
    if dipoles is not None:
        arr = np.asarray(dipoles, dtype=np.complex128)
        if arr.ndim != 2:
            raise ValueError(f"dipoles must be a 2D array, got shape {arr.shape}")
        if layout == "2xN" or (
            layout == "auto" and arr.shape[0] == 2 and arr.shape[1] == n_src
        ):
            px, py = arr[0], arr[1]
        elif layout == "Nx2" or (
            layout == "auto" and arr.shape[1] == 2 and arr.shape[0] == n_src
        ):
            px, py = arr[:, 0], arr[:, 1]
        else:
            raise ValueError(
                f"dipoles shape {arr.shape} incompatible with n_src={n_src}"
            )
        return (
            np.ascontiguousarray(px.real, dtype=np.float64),
            np.ascontiguousarray(px.imag, dtype=np.float64),
            np.ascontiguousarray(py.real, dtype=np.float64),
            np.ascontiguousarray(py.imag, dtype=np.float64),
        )
    if dipstr is None and dipvec is None:
        return None
    if dipstr is None or dipvec is None:
        raise ValueError("Both 'dipstr' and 'dipvec' must be provided together.")
    ds = np.asarray(dipstr, dtype=np.complex128).ravel()
    if ds.shape[0] != n_src:
        raise ValueError(f"dipstr length {ds.shape[0]} != n_src={n_src}")
    vx, vy = _normalize_points_2d(dipvec, layout, "dipvec")
    if vx.shape[0] != n_src:
        raise ValueError(f"dipvec length {vx.shape[0]} != n_src={n_src}")
    px = ds * vx
    py = ds * vy
    return (
        np.ascontiguousarray(px.real, dtype=np.float64),
        np.ascontiguousarray(px.imag, dtype=np.float64),
        np.ascontiguousarray(py.real, dtype=np.float64),
        np.ascontiguousarray(py.imag, dtype=np.float64),
    )


def _auto_ncrit(n_total: int, tol: float, kd: float) -> int:
    """Choose a balanced leaf capacity ``ncrit`` for 2D wideband Helmholtz FMM."""
    if n_total <= 256:
        return max(16, n_total)
    # Tighter tolerances increase expansion order p, favouring larger leaves
    digits = max(3.0, -math.log10(max(tol, 1e-15)))
    base = round(24.0 + 4.5 * digits)
    if kd > 500.0:
        base = max(base, 64)
    return max(32, min(base, 128))


# ---------------------------------------------------------------------------
# 5. Pure-NumPy Fallback Tree & List Builder
# ---------------------------------------------------------------------------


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
    """Pure-NumPy fallback builder for the adaptive quadtree and Lists 1--4."""
    src = np.vstack((sx, sy))
    tgt = None if same_src_tgt else np.vstack((tx, ty))
    tree = build_adaptive_tree_numpy(
        2,
        src,
        tgt,
        np.array([root_cx, root_cy], dtype=np.float64),
        float(root_side),
        int(ncrit),
        int(max_level),
    )
    return adaptive_tree_to_pair_dict(tree, key_style="wh2d")
