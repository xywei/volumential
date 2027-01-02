# SPDX-License-Identifier: MIT
"""Config, result types, normalization, and kernel loaders for 3D wideband FMM."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Literal

import numpy as np

from volumential.fmm._wideband_core import (
    build_adaptive_tree_pair_dict,
    normalize_dipoles_dim,
    normalize_points_dim,
    rows_view as _rows,  # noqa: F401
    validate_wideband_config,
)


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
_F64_3D: np.dtype[Any] = np.dtype(np.float64)


def native_c_wideband_3d_kernel(
    kind: str, dtype_str: str = "<c16", *, parallel: bool = True,
    is_real_k: bool = True,
) -> Any:
    """Lazily load and compile one Native-C 3D wideband Loopty kernel."""
    from volumential.fmm._wideband_3d_kernels import (
        native_c_wideband_3d_kernel as _get_knl,
    )

    return _get_knl(kind, dtype_str, parallel=parallel, is_real_k=is_real_k)


def _load_c_lib(real_dtype_str: str = "<f8") -> Any | None:
    """Compile (cached) and load the 100%-Loopty 3D wideband StageBundle."""
    try:
        from volumential.fmm._wideband_3d_kernels import (
            load_wideband_3d_aot_helpers,
        )
    except ImportError:
        return None
    return load_wideband_3d_aot_helpers(real_dtype_str)


def wideband_helmholtz_3d_c_available() -> bool:
    """Return ``True`` if the compiled Loopty 3D wideband backend works."""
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
    pts: np.ndarray, layout: PointsLayout3D, name: str, *,
    real_dtype: np.dtype[Any] = _F64_3D,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Validate and unpack 3D coordinates into contiguous ``(x, y, z)`` arrays."""
    x, y, z = normalize_points_dim(
        pts, dim=3, layout=layout, name=name, real_dtype=real_dtype
    )
    return x, y, z


def _normalize_dipoles_3d(
    n_src: int, dipstr: np.ndarray | None, dipvec: np.ndarray | None,
    dipoles: np.ndarray | None, layout: PointsLayout3D, *,
    real_dtype: np.dtype[Any] = _F64_3D,
) -> tuple[np.ndarray, ...] | None:
    """Normalize optional 3D dipole inputs into split real/imag components."""
    out = normalize_dipoles_dim(
        3, n_src, dipstr, dipvec, dipoles, layout, real_dtype=real_dtype
    )
    return None if out is None else out


def _build_octree_and_lists_numpy(
    sx: np.ndarray, sy: np.ndarray, sz: np.ndarray, tx: np.ndarray,
    ty: np.ndarray, tz: np.ndarray, same_src_tgt: bool, root_cx: float,
    root_cy: float, root_cz: float, root_size: float, ncrit: int,
    max_level: int,
) -> dict[str, Any]:
    """Pure-NumPy adaptive 3D octree and exact Lists 1--4 builder."""
    return build_adaptive_tree_pair_dict(
        3, (sx, sy, sz), (tx, ty, tz), same_src_tgt=same_src_tgt,
        root_center=(root_cx, root_cy, root_cz), root_side=root_size,
        ncrit=ncrit, max_level=max_level, use_native_c=False, key_style="wh3d",
    )


@dataclass(frozen=True)
class WidebandHelmholtz3DConfig:
    """Configuration for :class:`WidebandHelmholtz3DFMM`."""

    k: complex = 1.0
    tol: float = 1e-6
    ncrit: int | None = None
    max_level: int = 20
    normalization: Helmholtz3DNormalization = "green"
    crossover_kh: float | None = None
    use_native_c: bool = True
    num_threads: int | None = None
    points_layout: PointsLayout3D = "auto"
    dtype: np.dtype[Any] | type | str = "complex128"
    include_near_field: bool = True

    def __post_init__(self) -> None:
        """Validate configuration parameters."""
        validate_wideband_config(
            dim=3, k=self.k, tol=self.tol, ncrit=self.ncrit,
            max_level=self.max_level, max_level_upper=20,
            normalization=self.normalization,
            valid_normalizations=("green", "raw"),
            points_layout=self.points_layout,
            valid_layouts=("auto", "3xN", "Nx3"),
            crossover_kh=self.crossover_kh, num_threads=self.num_threads,
            dtype=self.dtype, include_near_field=self.include_near_field,
        )


@dataclass(frozen=True)
class WidebandHelmholtz3DResult:
    """Output container returned by :meth:`WidebandHelmholtz3DFMM.evaluate`."""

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
    p: int
    rscale: float
    grid: _RokhlinGrid3D | None
    pw_z: _PWAxisPlan | None = None
    pw_y: _PWAxisPlan | None = None
    pw_x: _PWAxisPlan | None = None
    m2l_cones: dict[str, tuple[np.ndarray, ...]] | None = None
    rokhlin_cousins: tuple[np.ndarray, ...] | None = None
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
    rokhlin_n_dir_pad: int = 0
    rokhlin_sx_t: np.ndarray | None = None
    rokhlin_sy_t: np.ndarray | None = None
    rokhlin_sz_t: np.ndarray | None = None
    rokhlin_c_rev_r: np.ndarray | None = None
    rokhlin_c_rev_i: np.ndarray | None = None
    rokhlin_a_rev: np.ndarray | None = None
    rokhlin_b_rev: np.ndarray | None = None
    rokhlin_dir_x: np.ndarray | None = None
    rokhlin_dir_y: np.ndarray | None = None
    rokhlin_dir_z: np.ndarray | None = None
    rokhlin_weights: np.ndarray | None = None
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
