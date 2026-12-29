# SPDX-License-Identifier: MIT
"""Configuration, cost metrics, and upsampling tables for Compressed BBQ."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Literal

import numpy as np

from volumential.fmm.compressed_bbq.geometry import (
    IntrinsicPatchSurface,
    _cached_leggauss,
    eval_intrinsic_patch_chart_batched,
    lagrange_1d_val_deriv,
)
from volumential.fmm.compressed_bbq.kernels import (
    VALID_SETUP_MODES,
    BBQKernelSpec,
)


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
    """Count exact panel-based separable FMM FLOPs and storage for List 2+.

    Models a 3D surface FMM with 1 patch per leaf box using separable 1D
    Chebyshev/Lagrange P2M/L2P anterpolation of per-axis order
    :math:`p_{\\mathrm{1d}}` and diagonal exponential/plane-wave M2L
    translations (identical across Compressed BBQ and Uncompressed Polar-Duffy
    far fields).
    """
    n_p = surface.n_panels
    q = surface.quad_order
    # Expansion order matching target tolerance for List-2 separation
    p_fmm = 11 if tol <= 5e-10 else (9 if tol <= 5e-8 else 7)
    p_1d = min(q, max(6, p_fmm - 2))
    # Number of diagonal plane-wave modes and average List-2 boxes per leaf
    n_pw = (p_fmm + 1) * (p_fmm + 2)
    avg_list2 = min(max(n_p - 9, 0), 27)

    # Scalar channel multiplier (Stokeslet uses 4 Laplace FMMs; Helmholtz complex)
    n_fmm_ch = 4 if spec.is_stokeslet else 1
    c_flop = 4 if spec.is_complex else 1
    # 1D Chebyshev/Lagrange anterpolation matrices are real (2x for complex vec)
    c_p2m = 2 if spec.is_complex else 1
    c_stor = 2 if spec.is_complex else 1

    # Separable 2D P2M + L2P per patch: 2 * (2 * q * p_1d * (q + p_1d))
    p2m_l2p = n_p * 2 * (2 * q * p_1d * (q + p_1d)) * n_fmm_ch * c_p2m
    # Diagonal plane-wave M2L: n_p * avg_list2 * 2 * n_pw
    m2l_apply = n_p * avg_list2 * 2 * n_pw * n_fmm_ch * c_flop
    # Upward/downward tree passes (~15% of P2M+L2P)
    tree_pass = round(0.15 * p2m_l2p)
    apply_flops = int(p2m_l2p + m2l_apply + tree_pass)

    # Setup: precomputing 1D anterpolation tables + diagonal M2L stencils
    setup_flops = int(n_p * 4 * q * p_1d * p_1d + 189 * n_pw * 20 * c_flop)
    # Storage: per-patch multipole/local buffers + translation stencils
    storage_scalars = int(
        (n_p * 2 * n_pw + 189 * n_pw) * n_fmm_ch * c_stor
    )
    return FarFieldFMMCost(
        expansion_order=p_fmm,
        n_leaf_boxes=n_p,
        setup_flops=setup_flops,
        apply_flops=apply_flops,
        storage_scalars=storage_scalars,
    )


@dataclass(frozen=True)
class CompressedBBQConfig:
    """Configuration for
    :class:`~volumential.fmm.compressed_bbq.CompressedBBQOperator`.

    Parameters
    ----------
    kernel:
        Unified :class:`~volumential.fmm.compressed_bbq.BBQKernelSpec`.
    tol:
        Target relative accuracy tolerance (e.g. ``1e-9`` or ``1e-10``).
    windowed_dmk:
        If ``False`` (default), compress full :math:`G_{\\mathrm{full}}`
        directly on self + touching + near-non-touching panels so List-2+
        far-field interactions are identically :math:`G_{\\mathrm{full}}` with
        zero near-set :math:`G_{\\mathrm{long}}` summation.  If ``True``, use
        exact :math:`C^\\infty` Windowed-DMK splitting
        :math:`G = G_{\\mathrm{long}} + G_{\\mathrm{short}}` (with full honest
        accounting of the upsampled near-set :math:`G_{\\mathrm{long}}` sum).
    sigma_ratio:
        Ratio :math:`\\sigma / h_{\\mathrm{eff}}` for windowed splitting.
    setup_mode:
        ``"proxy_row_id"`` (default, active-strip proxy-ring Row-ID avoiding
        dense :math:`O(q^6)` setup) or ``"full_dense_svd"`` (for baseline
        setup comparison).
    seam_strip_split:
        If ``True`` (for ``windowed_dmk=False``), test a 2x2 seam-strip
        partition on edge-sharing pairs and retain it whenever its storage
        strictly beats single-block Row-ID or dense storage.
    bbq_order:
        Spherical harmonic order :math:`p` for analytic local-ball off-surface
        evaluation (auto-selected from ``tol`` when ``None``).
    use_native_c:
        If ``True``, dispatch dense block GEMMs through Loopty Native-C when
        available.
    """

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
        return {
            "pair_kind": self.pair_kind,
            "n_pairs": self.n_pairs,
            "n_compressed_pairs": self.n_compressed_pairs,
            "n_dense_fallback_pairs": self.n_dense_fallback_pairs,
            "mean_rank": self.mean_rank,
            "median_rank": self.median_rank,
            "max_rank": self.max_rank,
            "storage_scalars": self.storage_scalars,
            "dense_equivalent_scalars": self.dense_equivalent_scalars,
            "compression_ratio": self.compression_ratio,
            "apply_flops": self.apply_flops,
            "setup_flops": self.setup_flops,
        }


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
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray | None,
    int,
    int,
]:
    """Build panel-local upsampled chart nodes, normals, weights, and basis."""
    n_p = surface.n_panels
    q = surface.quad_order
    gx, gw = _cached_leggauss(q_out)
    up_1d, _ = lagrange_1d_val_deriv(surface.gl_x, gx)
    gu_u, gv_u = np.meshgrid(gx, gx, indexing="ij")
    lu_u, du_u = lagrange_1d_val_deriv(surface.gl_x, gu_u.ravel())
    lv_u, dv_u = lagrange_1d_val_deriv(surface.gl_x, gv_u.ravel())
    p_grid = surface.panel_nodes.reshape(n_p, q, q, 3)
    up_pts, up_nrm, up_jac = eval_intrinsic_patch_chart_batched(
        p_grid, lu_u, du_u, lv_u, dv_u
    )
    w_ref = (gw[:, None] * gw[None, :]).ravel()
    up_nodes = np.ascontiguousarray(up_pts, dtype=np.float64)
    up_normals = np.ascontiguousarray(up_nrm, dtype=np.float64)
    up_weights = np.ascontiguousarray(up_jac * w_ref[None, :], dtype=np.float64)
    up_l2d: np.ndarray | None = (
        np.ascontiguousarray(
            (lu_u[:, :, None] * lv_u[:, None, :]).reshape(
                q_out * q_out, surface.n_b
            ),
            dtype=np.float64,
        )
        if retain_l2d
        else None
    )
    # Exact setup FLOPs for the dense (3*m_out, n_b) @ (n_b, 3*n_p) GEMM in
    # eval_intrinsic_patch_chart_batched plus cross products and weights
    m_out = q_out * q_out
    setup_flops = int(
        18 * n_p * m_out * surface.n_b + n_p * m_out * 16
    )
    # Storage: nodes (3), normals (3), weights (1) + 1D table (+ l2d if kept)
    storage_scalars = int(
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
        storage_scalars,
    )
