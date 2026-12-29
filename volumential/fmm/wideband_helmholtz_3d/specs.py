# SPDX-License-Identifier: MIT
"""Config, result types, normalization, and C99 helpers for 3D wideband FMM."""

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


#: Supported 3D Helmholtz kernel normalizations.
Helmholtz3DNormalization = Literal["green", "raw"]

#: Explicit layout selector for 3D point coordinate arrays.
PointsLayout3D = Literal["auto", "3xN", "Nx3"]

_INV_4PI: float = 1.0 / (4.0 * math.pi)


_DUMMY_F64: np.ndarray = np.zeros(1, dtype=np.float64)
_DUMMY_I32: np.ndarray = np.zeros(1, dtype=np.int32)
_DUMMY_F64.setflags(write=False)
_DUMMY_I32.setflags(write=False)
ROKHLIN_TILE_WIDTH: int = 64


def _rows(values: np.ndarray, *, offsets: np.ndarray) -> Any:
    """Lazily construct a :class:`loopty.Rows` wrapper without top-level import."""
    from loopty import Rows

    return Rows(values, offsets=offsets)


def native_c_wideband_3d_kernel(
    kind: str,
    dtype_str: str = "<c16",
    *,
    parallel: bool = True,
    is_real_k: bool = True,
) -> Any:
    """Lazily load and compile one Native-C 3D wideband Loopty kernel."""
    from volumential.fmm._wideband_3d_kernels import (
        native_c_wideband_3d_kernel as _get_knl,
    )

    return _get_knl(kind, dtype_str, parallel=parallel, is_real_k=is_real_k)


def _load_c_lib() -> Any | None:
    """Compile (if needed) and load the SHA-256 verified 3D wideband AOT helpers."""
    try:
        from volumential.fmm._wideband_3d_kernels import (
            load_wideband_3d_aot_helpers,
        )
    except ImportError:
        return None
    return load_wideband_3d_aot_helpers()


def wideband_helmholtz_3d_c_available() -> bool:
    """Return ``True`` if the compiled Loopty/AOT 3D wideband backend works."""
    try:
        from volumential.fmm._wideband_3d_kernels import (
            wideband_3d_aot_helpers_available,
        )
    except ImportError:
        return False
    return wideband_3d_aot_helpers_available()


@dataclass
class _PWAxisPlan:
    """Precomputed plane-wave tables for one axis pair (``±z``, ``±y``, ``±x``)."""

    n_rad: int
    n_dir: int
    ring_off: np.ndarray
    ring_m: np.ndarray
    cos_phi: np.ndarray
    sin_phi: np.ndarray
    qm2e_r: np.ndarray
    qm2e_i: np.ndarray
    qe2l_r: np.ndarray
    qe2l_i: np.ndarray
    t_uv_r: np.ndarray
    t_uv_i: np.ndarray
    t_w_r: np.ndarray
    t_w_i: np.ndarray


@dataclass
class _RokhlinGrid3D:
    """Gauss--Legendre polar x 5-smooth azimuthal spherical signature grid."""

    L: int
    n_th: int
    n_ph: int
    n_dir: int
    u_th: np.ndarray
    w_th: np.ndarray
    dir_x: np.ndarray
    dir_y: np.ndarray
    dir_z: np.ndarray
    weights: np.ndarray
    c_rev_r: np.ndarray
    c_rev_i: np.ndarray
    a_rev: np.ndarray
    b_rev: np.ndarray


def _normalize_points_3d(
    pts: np.ndarray, layout: PointsLayout3D, name: str
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Validate and unpack 3D coordinates into contiguous ``(x, y, z)`` arrays."""
    coords, _ = normalize_points(pts, dim=3, layout=layout, name=name)
    return (
        np.ascontiguousarray(coords[0], dtype=np.float64),
        np.ascontiguousarray(coords[1], dtype=np.float64),
        np.ascontiguousarray(coords[2], dtype=np.float64),
    )


def _normalize_dipoles_3d(
    n_src: int,
    dipstr: np.ndarray | None,
    dipvec: np.ndarray | None,
    dipoles: np.ndarray | None,
    layout: PointsLayout3D,
) -> (
    tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]
    | None
):
    """Normalize optional 3D dipole inputs into contiguous
    ``(pxr, pxi, pyr, pyi, pzr, pzi)``.
    """
    if dipoles is not None:
        if dipstr is not None or dipvec is not None:
            raise ValueError(
                "Provide either 'dipoles' or ('dipstr', 'dipvec'), not both."
            )
        arr = np.asarray(dipoles, dtype=np.complex128)
        if arr.ndim != 2:
            raise ValueError(f"dipoles must be 2D, got shape {arr.shape}")
        if layout == "3xN" or (layout == "auto" and arr.shape == (3, n_src)):
            if arr.shape != (3, n_src):
                raise ValueError(
                    f"dipoles expected shape (3, {n_src}), got {arr.shape}"
                )
            vec = arr
        elif layout == "Nx3" or (layout == "auto" and arr.shape == (n_src, 3)):
            if arr.shape != (n_src, 3):
                raise ValueError(
                    f"dipoles expected shape ({n_src}, 3), got {arr.shape}"
                )
            vec = arr.T
        else:
            raise ValueError(
                f"dipoles shape {arr.shape} incompatible with n_src={n_src}"
            )
        return (
            np.ascontiguousarray(vec[0].real, dtype=np.float64),
            np.ascontiguousarray(vec[0].imag, dtype=np.float64),
            np.ascontiguousarray(vec[1].real, dtype=np.float64),
            np.ascontiguousarray(vec[1].imag, dtype=np.float64),
            np.ascontiguousarray(vec[2].real, dtype=np.float64),
            np.ascontiguousarray(vec[2].imag, dtype=np.float64),
        )
    if dipstr is None and dipvec is None:
        return None
    if dipstr is None or dipvec is None:
        raise ValueError("Both 'dipstr' and 'dipvec' must be provided together.")
    ds = np.asarray(dipstr, dtype=np.complex128).ravel()
    if ds.size != n_src:
        raise ValueError(f"dipstr length {ds.size} != n_src {n_src}")
    vx, vy, vz = _normalize_points_3d(dipvec, layout, "dipvec")
    if vx.size != n_src:
        raise ValueError(f"dipvec length {vx.size} != n_src {n_src}")
    px = ds * vx
    py = ds * vy
    pz = ds * vz
    return (
        np.ascontiguousarray(px.real, dtype=np.float64),
        np.ascontiguousarray(px.imag, dtype=np.float64),
        np.ascontiguousarray(py.real, dtype=np.float64),
        np.ascontiguousarray(py.imag, dtype=np.float64),
        np.ascontiguousarray(pz.real, dtype=np.float64),
        np.ascontiguousarray(pz.imag, dtype=np.float64),
    )


# ---------------------------------------------------------------------------
# 5. Pure-NumPy Fallback Helpers (Tree, Lists, Operators)
# ---------------------------------------------------------------------------


def _build_octree_and_lists_numpy(
    sx: np.ndarray,
    sy: np.ndarray,
    sz: np.ndarray,
    tx: np.ndarray,
    ty: np.ndarray,
    tz: np.ndarray,
    same_src_tgt: bool,
    root_cx: float,
    root_cy: float,
    root_cz: float,
    root_size: float,
    ncrit: int,
    max_level: int,
) -> dict[str, Any]:
    """Pure-NumPy adaptive 3D octree and exact Lists 1--4 builder."""
    src = np.vstack((sx, sy, sz))
    tgt = None if same_src_tgt else np.vstack((tx, ty, tz))
    tree = build_adaptive_tree_numpy(
        3,
        src,
        tgt,
        np.array([root_cx, root_cy, root_cz], dtype=np.float64),
        float(root_size),
        int(ncrit),
        int(max_level),
    )
    return adaptive_tree_to_pair_dict(tree, key_style="wh3d")


@dataclass(frozen=True)
class WidebandHelmholtz3DConfig:
    """Configuration for :class:`WidebandHelmholtz3DFMM`.

    Parameters
    ----------
    k:
        Helmholtz wavenumber (real positive or complex with ``Im(k) >= 0``).
    tol:
        Target relative accuracy tolerance (``1e-13 <= tol < 1``).
    ncrit:
        Optional maximum leaf capacity. When ``None``, automatically selected
        from ``(n_src, n_tgt, tol, k * D)``.
    max_level:
        Maximum octree depth (``1 <= max_level <= 20``).
    normalization:
        ``"green"`` (:math:`e^{ikr} / (4\\pi r)`) or ``"raw"``
        (:math:`e^{ikr} / r`).
    crossover_kh:
        Optional manual low-to-high frequency crossover ``Re(k) * H``.
        When ``None``, automatically selected for FP64 stability at ``tol``.
    use_native_c:
        Prefer the compiled C99+OpenMP backend when a C compiler is available.
    num_threads:
        Optional OpenMP thread count (defaults to runtime OpenMP max threads).
    points_layout:
        Coordinate array layout selector (``"auto"``, ``"3xN"``, ``"Nx3"``).
    """

    k: complex = 1.0
    tol: float = 1e-6
    ncrit: int | None = None
    max_level: int = 20
    normalization: Helmholtz3DNormalization = "green"
    crossover_kh: float | None = None
    use_native_c: bool = True
    num_threads: int | None = None
    points_layout: PointsLayout3D = "auto"

    def __post_init__(self) -> None:
        kc = complex(self.k)
        if abs(kc) == 0.0:
            raise ValueError("k must be nonzero")
        if kc.imag < 0.0:
            raise ValueError(f"Im(k) must be non-negative, got {kc.imag!r}")
        if not (0.0 < self.tol < 1.0):
            raise ValueError(f"tol must lie in (0, 1), got {self.tol!r}")
        if self.ncrit is not None and self.ncrit < 1:
            raise ValueError(f"ncrit must be >= 1, got {self.ncrit!r}")
        if not (1 <= self.max_level <= 20):
            raise ValueError(
                f"max_level must lie in [1, 20], got {self.max_level!r}"
            )
        if self.normalization not in ("green", "raw"):
            raise ValueError(f"Unsupported normalization {self.normalization!r}")
        if self.crossover_kh is not None and self.crossover_kh <= 0.0:
            raise ValueError(
                f"crossover_kh must be positive, got {self.crossover_kh!r}"
            )
        if self.num_threads is not None and self.num_threads < 1:
            raise ValueError(f"num_threads must be >= 1, got {self.num_threads!r}")


@dataclass(frozen=True)
class WidebandHelmholtz3DResult:
    """Output container returned by :meth:`WidebandHelmholtz3DFMM.evaluate`.

    Parameters
    ----------
    potential:
        Complex potential array of shape ``(n_tgt,)``.
    grad:
        Complex gradient array of shape ``(3, n_tgt)`` when ``pg == 2``,
        otherwise ``None``.
    timings:
        Dictionary of stage wall-clock times in seconds (``tree_s``,
        ``setup_s``, ``near_s``, ``far_s``, ``p2m_s``, ``upward_s``,
        ``m2l_s``, ``downward_s``, ``l2p_s``, ``list3_s``, ``list4_s``,
        ``eval_s``, ``total_s``).
    stats:
        Dictionary of tree, regime, and peak far-field memory diagnostics.
    """

    potential: np.ndarray
    grad: np.ndarray | None
    timings: dict[str, float]
    stats: dict[str, Any]


@dataclass
class _LevelOp3D:
    """Precomputed per-level operators and interaction plans for level ``ell``."""

    level: int
    box_size: float
    is_high: bool
    p: int  # Low-freq spherical harmonic order (or 0 if high)
    rscale: float
    grid: _RokhlinGrid3D | None
    # Low-freq operators
    pw_z: _PWAxisPlan | None = None
    pw_y: _PWAxisPlan | None = None
    pw_x: _PWAxisPlan | None = None
    m2l_cones: (
        dict[str, tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]] | None
    ) = None
    # High-freq operators
    rokhlin_cousins: (
        tuple[
            np.ndarray,
            np.ndarray,
            np.ndarray,
            np.ndarray,
            np.ndarray,
            np.ndarray,
            np.ndarray,
        ]
        | None
    ) = None
    # Parent-to-child transfers (stored on parent level ell for child ell+1)
    coax_m2m_r: np.ndarray | None = None
    coax_m2m_i: np.ndarray | None = None
    coax_l2l_r: np.ndarray | None = None
    coax_l2l_i: np.ndarray | None = None
    i_even: np.ndarray | None = None
    i_odd: np.ndarray | None = None
    an_even: np.ndarray | None = None
    an_odd: np.ndarray | None = None
    bridge_b_r: np.ndarray | None = None
    bridge_b_i: np.ndarray | None = None
    bridge_a_r: np.ndarray | None = None
    bridge_a_i: np.ndarray | None = None
    sh_up_r: np.ndarray | None = None
    sh_up_i: np.ndarray | None = None
    sh_dn_r: np.ndarray | None = None
    sh_dn_i: np.ndarray | None = None
    l_eff_list34: int = 0
    # Precomputed Loopty high-frequency descriptors
    rokhlin_n_dir_pad: int = 0
    rokhlin_sx_t: np.ndarray | None = None
    rokhlin_sy_t: np.ndarray | None = None
    rokhlin_sz_t: np.ndarray | None = None
    rokhlin_p_src_rows: Any | None = None
    rokhlin_p_tgt_rows: Any | None = None
    p2m_leaf_cx: np.ndarray | None = None
    p2m_leaf_cy: np.ndarray | None = None
    p2m_leaf_cz: np.ndarray | None = None
    p2m_leaf_src_rows: Any | None = None
    l2p_tgt_idx: np.ndarray | None = None
    l2p_tgt_loc: np.ndarray | None = None
    l2p_rx: np.ndarray | None = None
    l2p_ry: np.ndarray | None = None
    l2p_rz: np.ndarray | None = None
