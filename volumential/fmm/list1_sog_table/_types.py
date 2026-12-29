# SPDX-License-Identifier: MIT
"""Configuration, report, and internal data structures for List 1 SOG tables."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Literal

import numpy as np
from numpy.polynomial.legendre import leggauss

from volumential.mesh.lagrange import barycentric_lagrange_weights


#: Supported constant-coefficient 3D elliptic PDE kernel families.
KernelKind = Literal["laplace", "yukawa", "helmholtz"]

#: Execution backend selector for List 1 SOG application.
ApplyBackend = Literal["auto", "c", "numpy"]

#: Canonical integer box-unit offsets for the 3 non-self 3D List 1 orbits.
CANONICAL_NONSELF_OFFSETS_3D: tuple[tuple[int, int, int], ...] = (
    (-1, 0, 0),
    (-1, -1, 0),
    (-1, -1, -1),
)

#: All 26 non-self 3D same-level List 1 integer offsets.
ALL_NONSELF_OFFSETS_3D: tuple[tuple[int, int, int], ...] = tuple(
    (dx, dy, dz)
    for dx in (-1, 0, 1)
    for dy in (-1, 0, 1)
    for dz in (-1, 0, 1)
    if (dx, dy, dz) != (0, 0, 0)
)

#: Maximum supported Helmholtz dimensionless wavenumber ``k * h`` for SOG tables.
MAX_HELMHOLTZ_KH: float = 8.0

_MAX_C_Q = 64


def _validate_kernel_and_param(
    kernel: str, param: float
) -> tuple[KernelKind, float, np.dtype[Any]]:
    """Validate *kernel* and *param*, returning ``(kind, param_f, dtype)``."""
    kind = str(kernel).lower().strip()
    p_val = float(param)
    if not math.isfinite(p_val) or p_val < 0.0:
        raise ValueError(f"param must be finite and >= 0, got {param!r}")
    if kind == "laplace":
        if p_val != 0.0:
            raise ValueError(f"laplace kernel requires param=0.0, got {param!r}")
        return "laplace", 0.0, np.dtype(np.float64)
    if kind == "yukawa":
        if p_val <= 0.0:
            raise ValueError(f"yukawa kernel requires param > 0, got {param!r}")
        return "yukawa", p_val, np.dtype(np.float64)
    if kind == "helmholtz":
        if p_val <= 0.0:
            raise ValueError(f"helmholtz kernel requires param > 0, got {param!r}")
        return "helmholtz", p_val, np.dtype(np.complex128)
    raise ValueError(
        f"unsupported kernel={kernel!r}; "
        "expected 'laplace', 'yukawa', or 'helmholtz'"
    )


def _gl_second_derivative_1d(q_order: int) -> np.ndarray:
    """Return exact 1D second-derivative matrix on GL nodes in ``[-0.5, 0.5]``."""
    xi_raw, _ = leggauss(int(q_order))
    xi = 0.5 * xi_raw
    bw = barycentric_lagrange_weights(xi)
    diff = xi[:, None] - xi[None, :]
    np.fill_diagonal(diff, 1.0)
    d1 = (bw[None, :] / bw[:, None]) / diff
    np.fill_diagonal(d1, 0.0)
    np.fill_diagonal(d1, -np.sum(d1, axis=1))
    return np.ascontiguousarray(d1 @ d1, dtype=np.float64)


def _centrosymmetric_parity_blocks(
    mat: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Split a centrosymmetric ``(q, q)`` matrix into exact even/odd blocks.

    For any vector :math:`v \\in \\mathbb{K}^q`, letting
    :math:`v_e[j] = v[j] + v[q-1-j]` (and :math:`v_e[h] = v[h]` for odd
    :math:`q`) and :math:`v_o[j] = v[j] - v[q-1-j]`, the matrix-vector product
    satisfies :math:`(M v)[i] = (E v_e)[i] + (O v_o)[i]` and
    :math:`(M v)[q-1-i] = (E v_e)[i] - (O v_o)[i]`.
    """
    q = int(mat.shape[0])
    q_half = q // 2
    q_ev = (q + 1) // 2
    q_od = q_half
    e_blk = np.empty((q_ev, q_ev), dtype=mat.dtype)
    o_blk = np.empty((q_od, q_od), dtype=mat.dtype)
    if q_half > 0:
        e_blk[:, :q_half] = 0.5 * (
            mat[:q_ev, :q_half] + mat[:q_ev, q - 1 : q - 1 - q_half : -1]
        )
        o_blk[:, :] = 0.5 * (
            mat[:q_od, :q_half] - mat[:q_od, q - 1 : q - 1 - q_half : -1]
        )
    if q & 1:
        e_blk[:, q_half] = mat[:q_ev, q_half]
    return np.ascontiguousarray(e_blk), np.ascontiguousarray(o_blk)


def _apply_parity_1d_last(
    arr: np.ndarray, e_blk: np.ndarray, o_blk: np.ndarray
) -> np.ndarray:
    """Apply parity-folded centrosymmetric operator along the last axis."""
    q = int(arr.shape[-1])
    q_half = q // 2
    out_dt = np.result_type(arr.dtype, e_blk.dtype)
    arr_prom = np.asarray(arr, dtype=out_dt)
    out = np.empty(arr_prom.shape, dtype=out_dt)

    if q_half > 0:
        lo = arr_prom[..., :q_half]
        hi = arr_prom[..., q - 1 : q - 1 - q_half : -1]
        ve_head = lo + hi
        vo = lo - hi
        if q & 1:
            ve = np.concatenate(
                [ve_head, arr_prom[..., q_half : q_half + 1]], axis=-1
            )
        else:
            ve = ve_head
        ye = ve @ e_blk.T
        yo = vo @ o_blk.T
        out[..., :q_half] = ye[..., :q_half] + yo
        out[..., q - 1 : q - 1 - q_half : -1] = ye[..., :q_half] - yo
        if q & 1:
            out[..., q_half] = ye[..., q_half]
    else:
        out[..., 0] = arr_prom[..., 0] * e_blk[0, 0]
    return out




@dataclass(frozen=True)
class List1SOGConfig:
    """Configuration for a separable Sum-of-Gaussians 3D List 1 table.

    :arg quad_order: 1D Gauss--Legendre polynomial order :math:`q \\ge 2`.
    :arg kernel: PDE kernel family (``"laplace"``, ``"yukawa"``, or
        ``"helmholtz"``).
    :arg param: Screening :math:`\\kappa > 0` for Yukawa, wavenumber
        :math:`k > 0` for Helmholtz, or ``0.0`` for Laplace.
    :arg box_extent: Physical side length :math:`h > 0` of a leaf box.
    :arg tol: Target relative volume-integral accuracy in ``(0, 1)``
        (e.g. ``1e-10`` or ``1e-12``).
    :arg compress_offbox_svd: If ``True``, SVD-factor off-box 1D matrices
        :math:`G^{(1D)}_{m, +1}` whenever :math:`2 r_m < q` to cut storage
        and FLOPs.
    """

    quad_order: int
    kernel: KernelKind = "laplace"
    param: float = 0.0
    box_extent: float = 1.0
    tol: float = 1.0e-10
    compress_offbox_svd: bool = True

    def __post_init__(self) -> None:
        if isinstance(self.quad_order, bool) or int(self.quad_order) < 2:
            raise ValueError(
                f"quad_order must be an integer >= 2, got {self.quad_order!r}"
            )
        kind, p_val, _ = _validate_kernel_and_param(self.kernel, self.param)
        if (
            not math.isfinite(float(self.box_extent))
            or float(self.box_extent) <= 0.0
        ):
            raise ValueError(
                f"box_extent must be finite and > 0, got {self.box_extent!r}"
            )
        if kind == "helmholtz" and p_val * float(self.box_extent) > MAX_HELMHOLTZ_KH:
            raise ValueError(
                f"helmholtz SOG tables require param * box_extent <= "
                f"{MAX_HELMHOLTZ_KH}, got {p_val * float(self.box_extent)!r}"
            )
        tol_f = float(self.tol)
        if not math.isfinite(tol_f) or not (0.0 < tol_f < 1.0):
            raise ValueError(f"tol must lie in (0, 1), got {self.tol!r}")


@dataclass(frozen=True)
class SOGKernelExpansion:
    """Sum-of-Gaussians expansion of a 3D radial Green's function on a unit box.

    Separates purely real singular/screened Gaussians from complex smooth
    remainder Gaussians (used only by Helmholtz), and carries the exact
    analytic moments ``(c0, c1, c2)`` of the truncated large-:math:`\\alpha`
    tail scaled to the physical box width :math:`h`.
    """

    real_weights: np.ndarray
    real_alphas: np.ndarray
    complex_weights: np.ndarray
    complex_alphas: np.ndarray
    tail_moments: tuple[float, float, float]
    h_s: float
    t_max: float

    @property
    def n_terms(self) -> int:
        """Total number of Gaussian terms (real + complex)."""
        return int(self.real_weights.size + self.complex_weights.size)


@dataclass(frozen=True)
class SOGMemoryReport:
    """Exact storage breakdown of a :class:`List1SOGTable` vs dense tables."""

    quad_order: int
    n_q: int
    n_terms: int
    n_real_terms: int
    n_complex_terms: int
    n_coupled_terms: int
    n_self_only_terms: int
    sog_real_scalars: int
    sog_storage_scalars: int
    sog_total_bytes: int
    dense_26_neighbors_bytes: int
    dense_all_27_bytes: int
    total_compression_ratio: float


@dataclass(frozen=True)
class SOGFlopReport:
    """Exact counted floating-point work per box for 3-stage separable SOG apply."""

    quad_order: int
    n_terms: int
    n_coupled_terms: int
    n_self_only_terms: int
    real_flops_per_box: int
    tail_flops_per_box: int
    total_flops_per_box: int
    dense_27_flops_per_box: int
    flops_speedup_vs_dense: float




@dataclass(frozen=True)
class _PackedTermGroup:
    """Packed parity-folded and off-box-compressed 1D factors for one dtype."""

    is_complex: bool
    q: int
    q_ev: int
    q_od: int
    n_terms: int
    weights: np.ndarray  # (M,)
    e_blocks: np.ndarray  # (M, q_ev, q_ev)
    o_blocks: np.ndarray  # (M, q_od, q_od)
    # Off-box representation mode per term:
    # 0 = self-only (G_{+1} == 0), 1 = low-rank (U @ V), 2 = dense G_{+1}
    off_mode: np.ndarray  # (M,) int32
    off_rank: np.ndarray  # (M,) int32
    # Flattened payload for C99 & NumPy:
    # For mode 1: U_flat[off_u_pos[m] : +q*r] (q, r), V_flat[off_v_pos[m] : +r*q]
    # For mode 2: gp_dense[off_d_pos[m] : +q*q] (q, q)
    off_u_pos: np.ndarray  # (M,) int32
    off_v_pos: np.ndarray  # (M,) int32
    off_d_pos: np.ndarray  # (M,) int32
    u_flat: np.ndarray
    v_flat: np.ndarray
    d_flat: np.ndarray

    @property
    def nbytes(self) -> int:
        """Exact NumPy payload size in bytes for this term group."""
        return int(
            self.weights.nbytes
            + self.e_blocks.nbytes
            + self.o_blocks.nbytes
            + self.off_mode.nbytes
            + self.off_rank.nbytes
            + self.off_u_pos.nbytes
            + self.off_v_pos.nbytes
            + self.off_d_pos.nbytes
            + self.u_flat.nbytes
            + self.v_flat.nbytes
            + self.d_flat.nbytes
        )

    @property
    def n_coupled(self) -> int:
        """Number of terms with nonzero off-box coupling."""
        return int(np.sum(self.off_mode > 0))

    @property
    def n_self_only(self) -> int:
        """Number of terms that act only on the self box."""
        return int(np.sum(self.off_mode == 0))




@dataclass(frozen=True)
class _LowrankBatch:
    """Batched coupled low-rank terms sharing the same SVD rank ``r``."""

    rank: int
    weights: np.ndarray
    e_blocks: np.ndarray
    o_blocks: np.ndarray
    u_pos: np.ndarray
    v_pos: np.ndarray
    u_neg: np.ndarray
    v_neg: np.ndarray


@dataclass(frozen=True)
class _DenseBatch:
    """Batched coupled dense off-box terms."""

    weights: np.ndarray
    e_blocks: np.ndarray
    o_blocks: np.ndarray
    g_pos: np.ndarray
    g_neg: np.ndarray


@dataclass(frozen=True)
class _LooptyGroupCache:
    """Pre-batched self-only, dense, and per-rank low-rank arrays for apply."""

    dtype: np.dtype[Any]
    self_weights: np.ndarray
    self_e_blocks: np.ndarray
    self_o_blocks: np.ndarray
    dense_batch: _DenseBatch | None
    lowrank_batches: tuple[_LowrankBatch, ...]


