# SPDX-License-Identifier: MIT
"""Configuration, cost metrics, and upsampling tables for Compressed BBQ."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any, Literal

import numpy as np

from volumential.fmm.compressed_bbq.geometry import (
    IntrinsicPatchSurface,
    _cached_leggauss,
    eval_intrinsic_patch_chart_batched,
    lagrange_1d_val_deriv,
)
from volumential.fmm.compressed_bbq.kernels import VALID_SETUP_MODES, BBQKernelSpec


@dataclass(frozen=True)
class FarFieldFMMCost:
    """Honest counted FLOPs and storage for smooth far-field FMM (List 2+)."""

    expansion_order: int
    n_leaf_boxes: int
    setup_flops: int
    apply_flops: int
    storage_scalars: int


def estimate_smooth_far_field_fmm_cost(
    surface: IntrinsicPatchSurface,
    spec: BBQKernelSpec,
    tol: float,
) -> FarFieldFMMCost:
    """Count exact panel-based separable FMM FLOPs and storage for List 2+."""
    n_p, q = surface.n_panels, surface.quad_order
    p_fmm = 11 if tol <= 5e-10 else (9 if tol <= 5e-8 else 7)
    p_1d = min(q, max(6, p_fmm - 2))
    n_pw = (p_fmm + 1) * (p_fmm + 2)
    avg_list2 = min(max(n_p - 9, 0), 27)
    n_fmm_ch = 4 if spec.is_stokeslet else 1
    c_flop = 4 if spec.is_complex else 1
    c_vec = 2 if spec.is_complex else 1
    p2m_l2p = n_p * 2 * (2 * q * p_1d * (q + p_1d)) * n_fmm_ch * c_vec
    m2l_apply = n_p * avg_list2 * 2 * n_pw * n_fmm_ch * c_flop
    return FarFieldFMMCost(
        expansion_order=p_fmm,
        n_leaf_boxes=n_p,
        setup_flops=int(n_p * 4 * q * p_1d * p_1d + 189 * n_pw * 20 * c_flop),
        apply_flops=int(p2m_l2p + m2l_apply + round(0.15 * p2m_l2p)),
        storage_scalars=int((n_p * 2 * n_pw + 189 * n_pw) * n_fmm_ch * c_vec),
    )


@dataclass(frozen=True)
class CompressedBBQConfig:
    """Configuration for :class:`CompressedBBQOperator`."""

    kernel: BBQKernelSpec = BBQKernelSpec()  # noqa: RUF009
    tol: float = 1e-10
    windowed_dmk: bool = False
    sigma_ratio: float = 0.058
    setup_mode: Literal["proxy_row_id", "full_dense_svd"] = "proxy_row_id"
    seam_strip_split: bool = False
    bbq_order: int | None = None
    use_native_c: bool = False

    def __post_init__(self) -> None:
        if not (0.0 < self.tol <= 0.1):
            raise ValueError(f"tol must lie in (0, 0.1], got {self.tol!r}")
        if not (0.04 <= self.sigma_ratio <= 0.5):
            raise ValueError(
                f"sigma_ratio must lie in [0.04, 0.5], got {self.sigma_ratio!r}"
            )
        if self.setup_mode not in VALID_SETUP_MODES:
            raise ValueError(f"Unsupported setup_mode: {self.setup_mode!r}")


@dataclass(frozen=True)
class PairClassStats:
    """Rank, compression, storage, and FLOP statistics for one pair class."""

    pair_kind: Literal["edge_sharing", "vertex_sharing", "near_non_touching"]
    n_pairs: int
    n_compressed_pairs: int
    n_dense_fallback_pairs: int
    mean_rank: float
    median_rank: float
    max_rank: int
    storage_scalars: int
    dense_equivalent_scalars: int
    compression_ratio: float
    apply_flops: int
    setup_flops: int

    def to_dict(self) -> dict[str, Any]:
        """Serialize pair-class statistics to a JSON-friendly dictionary."""
        return asdict(self)


@dataclass(frozen=True)
class ApplyExecutionCounters:
    """Runtime execution counters recorded directly inside apply routines."""

    near_short_matvec_flops: int = 0
    upsample_density_flops: int = 0
    near_long_kernel_evals: int = 0
    near_long_matvec_flops: int = 0
    mid_upsampled_kernel_evals: int = 0
    mid_upsampled_matvec_flops: int = 0
    far_direct_kernel_evals: int = 0
    far_direct_matvec_flops: int = 0


@dataclass(frozen=True)
class BBQCostMetrics:
    """Exact four-component counted work, storage, and rank diagnostics."""

    n_panels: int
    quad_order: int
    n_b: int
    n_near_pairs: int
    mean_rank: float
    max_rank: int
    mean_skel_rows_evaluated: float
    self_storage_scalars: int
    nbr_storage_scalars: int
    near_storage_scalars: int
    far_storage_scalars: int
    total_storage_scalars: int
    near_apply_flops: int
    far_apply_flops: int
    total_apply_flops: int
    self_setup_flops: int
    nbr_setup_flops: int
    far_setup_flops: int
    total_setup_flops: int
    setup_ms: float
    windowed_dmk: bool = False
    q_up_long: int = 0
    q_mid: int = 0
    n_mid_pairs: int = 0
    near_short_apply_flops: int = 0
    near_long_upsampled_apply_flops: int = 0
    near_long_kernel_evals: int = 0
    near_long_matvec_flops: int = 0
    mid_upsampled_apply_flops: int = 0
    mid_upsampled_kernel_evals: int = 0
    mid_upsampled_matvec_flops: int = 0
    upsample_density_apply_flops: int = 0
    far_list2_fmm_apply_flops: int = 0
    upsample_storage_scalars: int = 0
    upsample_setup_flops: int = 0
    pair_class_stats: tuple[PairClassStats, ...] = ()


def _build_upsampling_table(
    surface: IntrinsicPatchSurface,
    q_out: int,
    *,
    retain_l2d: bool = False,
) -> tuple[
    np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray | None, int, int
]:
    """Build panel-local upsampled chart nodes, normals, weights, and basis."""
    n_p, q, m_out = surface.n_panels, surface.quad_order, q_out * q_out
    gx, gw = _cached_leggauss(q_out)
    up_1d, _ = lagrange_1d_val_deriv(surface.gl_x, gx)
    gu, gv = np.meshgrid(gx, gx, indexing="ij")
    lu, du = lagrange_1d_val_deriv(surface.gl_x, gu.ravel())
    lv, dv = lagrange_1d_val_deriv(surface.gl_x, gv.ravel())
    up_pts, up_nrm, up_jac = eval_intrinsic_patch_chart_batched(
        surface.panel_nodes.reshape(n_p, q, q, 3), lu, du, lv, dv
    )
    up_nodes = np.ascontiguousarray(up_pts, dtype=np.float64)
    up_normals = np.ascontiguousarray(up_nrm, dtype=np.float64)
    up_weights = np.ascontiguousarray(
        up_jac * (gw[:, None] * gw[None, :]).ravel()[None, :], dtype=np.float64
    )
    up_l2d = (
        np.ascontiguousarray(
            (lu[:, :, None] * lv[:, None, :]).reshape(m_out, surface.n_b),
            dtype=np.float64,
        )
        if retain_l2d
        else None
    )
    setup_flops = int(18 * n_p * m_out * surface.n_b + n_p * m_out * 16)
    storage = int(
        up_nodes.size
        + up_normals.size
        + up_weights.size
        + up_1d.size
        + (0 if up_l2d is None else up_l2d.size)
    )
    return (
        np.ascontiguousarray(up_1d, dtype=np.float64),
        up_nodes,
        up_normals,
        up_weights,
        up_l2d,
        setup_flops,
        storage,
    )
