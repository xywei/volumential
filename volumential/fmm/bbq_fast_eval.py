# SPDX-License-Identifier: MIT
"""High-performance compiled C99+OpenMP BBQ (Ball + RKE) 3D surface evaluators.

Provides two complementary acceleration paths for high-order 3D boundary
integral layer potentials (Laplace, Yukawa, and Helmholtz single-layer,
double-layer, and CFIE operators) on smooth curved intrinsic-patch surfaces:

1. **GIGAQBX-Style Ball-Expansion-to-Local** (:class:`BallLocalExpansionBBQ`):
   Single-evaluation accelerator that eliminates the per-target smooth kernel
   loop by accumulating far-field octree M2L/L2L contributions and near
   non-self smooth panel P2L contributions directly into compact spherical-
   harmonic/Bessel local expansions inside surface patch balls, combining a
   fused compiled L2P pass with matrix-free compiled C99+OpenMP BBQ
   (Ball + RKE) polar/sinh-graded singular quadrature.

2. **Hybrid Precompute for Repeated Evaluations** (:class:`HybridPrecomputeBBQ`):
   Iterative-solve accelerator that precomputes the entire near-field operator
   in compiled C99+OpenMP using pair-class-aware hybrid storage (contiguous
   dense blocks for self and edge-sharing pairs; analytic ball-expansion
   factored transfers ``"ball_p2l_l2p"`` or rank-checked randomized SVD
   ``"adaptive_svd"`` with a strict dense-fallback guard for vertex-sharing
   and near non-touching pairs).  Every runtime ``apply()`` executes zero
   near-field kernel evaluations and couples directly with two-level spectral
   coarse-grid preconditioning (:class:`TwoLevelSpectralPreconditioner`).

3. **Target-Specific Addition-Theorem Summation** (:class:`TargetSpecificBBQ`):
   Per-node ``O(p)`` addition-theorem BBQ (Ball + RKE) evaluator that collapses
   the ``(p + 1)^2`` spherical-harmonic local expansion into a 1D ``p + 1``
   Legendre recurrence ``P_l(a_hat . b_hat)`` around each target's own ball
   center ``c_i``, paired with matrix-free compiled BBQ (Ball + RKE) singular
   quadrature and the matched compiled octree FMM far field.  The same ``O(p)``
   addition-theorem reduction generalizes directly to isotropic and reducible
   orthonormal sphere bases (biharmonic, modified biharmonic, rotated
   anisotropic diffusion via ``A^{-1/2}``, and advection-diffusion via
   exponential rescaling to Yukawa; see
   :func:`eval_reducible_pde_addition_theorem`).

4. **Unified Front-End & Compiled Baselines**:
   :class:`FastBBQEvaluator` dispatches across ``"ball_local"``,
   ``"target_specific"``, ``"hybrid_precompute"``, and ``"auto"`` modes using
   an explicit breakeven crossover model.  :class:`CompiledQBXBaseline`
   (``O(p)`` Target-Specific QBX, ``TSQBX``) and
   :class:`CompiledPolarDuffyReference` provide apples-to-apples compiled
   C99+OpenMP reference evaluators for head-to-head benchmarking.
"""

from __future__ import annotations

import math
import os
import time
from dataclasses import dataclass
from functools import lru_cache
from typing import Any, Literal

import numpy as np
from numpy.polynomial.legendre import leggauss
from scipy import linalg as sla
from scipy.sparse.linalg import LinearOperator, gmres

from volumential._runtime.native_c_backend import native_c_available
from volumential.fmm._bbq_aot_helpers import (
    BBQAOTHelpers,
    bbq_aot_helpers_available,
    bbq_aot_helpers_info,
    load_bbq_aot_helpers,
)
from volumential.fmm._bbq_kernels import (
    make_bbq_rows as _make_bbq_rows,
    native_c_bbq_kernel as _bbq_kernel,
)
from volumential.fmm._surface_bie_kernels import (
    native_c_surface_bie_kernel as _surface_bie_kernel,
)
from volumential.fmm.compressed_bbq import (
    BBQKernelSpec,
    IntrinsicPatchSurface,
    _compute_panel_corners,
    classify_panel_pair,
    closest_point_on_patch_batch,
    eval_bbq_outgoing_and_grad,
    eval_bbq_regular_basis,
    eval_intrinsic_patch_chart_batched,
    eval_windowed_kernel,
)
from volumential.fmm.fast_surface_bie import (
    build_spectral_grid_transfer_1d,
    prolongate_patch_field,
    restrict_patch_field,
)
from volumential.kernels.greens import eval_addition_theorem_layer_3d


FastKernelFamily = Literal["laplace", "yukawa", "helmholtz"]
HybridCompressionMode = Literal["ball_p2l_l2p", "adaptive_svd", "dense"]
FarFieldMode = Literal["fmm", "direct"]
FastBBQMode = Literal[
    "ball_local", "target_specific", "hybrid_precompute", "auto"
]
BallCenterMode = Literal["off_surface", "patch_center"]
ReduciblePDEKind = Literal[
    "biharmonic",
    "modified_biharmonic",
    "anisotropic_diffusion",
    "advection_diffusion",
]
PairClassKind = Literal[
    "self", "edge_sharing", "vertex_sharing", "near_non_touching"
]

_KERNEL_LAPLACE = 0
_KERNEL_YUKAWA = 1
_KERNEL_HELMHOLTZ = 2

_FAMILY_TO_CODE: dict[str, int] = {
    "laplace": _KERNEL_LAPLACE,
    "yukawa": _KERNEL_YUKAWA,
    "helmholtz": _KERNEL_HELMHOLTZ,
}


# ---------------------------------------------------------------------------
# 1. Operator Specification and Telemetry Dataclasses
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class FastBBQOperatorSpec:
    """Unified 3D scalar BIE operator specification ``alpha*I + beta*D + gamma*S``.

    Parameters
    ----------
    family:
        PDE kernel family: ``"laplace"``, ``"yukawa"``, or ``"helmholtz"``.
    param:
        Screening parameter ``kappa > 0`` for Yukawa, wavenumber ``k > 0``
        for Helmholtz, or ``0.0`` for Laplace.
    alpha:
        Identity coefficient (e.g., ``-0.5`` for interior Dirichlet DLP,
        ``0.5`` for exterior CFIE, or ``0.0`` for pure layer potentials).
    beta_dl:
        Double-layer potential coefficient.
    gamma_sl:
        Single-layer potential coefficient (e.g., ``-1j * k`` for CFIE).
    """

    family: FastKernelFamily = "laplace"
    param: float = 0.0
    alpha: complex | float = 0.0
    beta_dl: complex | float = 1.0
    gamma_sl: complex | float = 0.0

    def __post_init__(self) -> None:
        if self.family not in _FAMILY_TO_CODE:
            raise ValueError(f"Unsupported kernel family: {self.family!r}")
        if self.family in ("yukawa", "helmholtz") and float(self.param) <= 0.0:
            raise ValueError(f"{self.family} kernel requires param > 0")
        if self.family == "laplace" and float(self.param) != 0.0:
            raise ValueError("Laplace kernel requires param == 0.0")

    @property
    def is_complex(self) -> bool:
        """Whether the operator produces complex-valued outputs."""
        return bool(
            self.family == "helmholtz"
            or complex(self.alpha).imag != 0.0
            or complex(self.beta_dl).imag != 0.0
            or complex(self.gamma_sl).imag != 0.0
        )

    @property
    def has_dl(self) -> bool:
        """Whether the double-layer term is active."""
        return abs(complex(self.beta_dl)) > 0.0

    @property
    def has_sl(self) -> bool:
        """Whether the single-layer term is active."""
        return abs(complex(self.gamma_sl)) > 0.0

    @property
    def kernel_code(self) -> int:
        """Integer kernel identifier passed to compiled C99 routines."""
        return _FAMILY_TO_CODE[self.family]


@dataclass(frozen=True)
class PairClassCompressionStats:
    """Per-pair-class compression and storage diagnostics.

    Reported separately for ``"self"``, ``"edge_sharing"``,
    ``"vertex_sharing"``, and ``"near_non_touching"`` pairs.
    """

    pair_kind: PairClassKind
    n_pairs: int
    n_compressed_pairs: int
    n_dense_fallback_pairs: int
    dense_fallback_fraction: float
    median_rank: float
    mean_rank: float
    max_rank: int
    storage_floats: int
    dense_equivalent_floats: int
    floats_per_node: float
    storage_mb: float
    compression_ratio: float

    def to_dict(self) -> dict[str, Any]:
        """Serialize diagnostics to a JSON-safe dictionary."""
        return {
            "pair_kind": self.pair_kind,
            "n_pairs": int(self.n_pairs),
            "n_compressed_pairs": int(self.n_compressed_pairs),
            "n_dense_fallback_pairs": int(self.n_dense_fallback_pairs),
            "dense_fallback_fraction": float(self.dense_fallback_fraction),
            "median_rank": float(self.median_rank),
            "mean_rank": float(self.mean_rank),
            "max_rank": int(self.max_rank),
            "storage_floats": int(self.storage_floats),
            "dense_equivalent_floats": int(self.dense_equivalent_floats),
            "floats_per_node": float(self.floats_per_node),
            "storage_mb": float(self.storage_mb),
            "compression_ratio": float(self.compression_ratio),
        }


@dataclass(frozen=True)
class FastBBQApplyStats:
    """Execution timing and kernel-evaluation telemetry for one apply."""

    method: str
    setup_ms: float
    apply_ms: float
    far_apply_ms: float
    p2l_apply_ms: float
    l2p_apply_ms: float
    singular_apply_ms: float
    near_apply_ms: float
    runtime_near_kernel_evals: int
    runtime_far_kernel_evals: int
    n_balls: int
    ball_order: int
    n_modes: int
    storage_floats: int
    storage_mb: float

    def to_dict(self) -> dict[str, Any]:
        """Serialize apply telemetry to a JSON-safe dictionary."""
        return {
            "method": self.method,
            "setup_ms": float(self.setup_ms),
            "apply_ms": float(self.apply_ms),
            "far_apply_ms": float(self.far_apply_ms),
            "p2l_apply_ms": float(self.p2l_apply_ms),
            "l2p_apply_ms": float(self.l2p_apply_ms),
            "singular_apply_ms": float(self.singular_apply_ms),
            "near_apply_ms": float(self.near_apply_ms),
            "runtime_near_kernel_evals": int(self.runtime_near_kernel_evals),
            "runtime_far_kernel_evals": int(self.runtime_far_kernel_evals),
            "n_balls": int(self.n_balls),
            "ball_order": int(self.ball_order),
            "n_modes": int(self.n_modes),
            "storage_floats": int(self.storage_floats),
            "storage_mb": float(self.storage_mb),
        }


@dataclass(frozen=True)
class FastBBQGMRESResult:
    """Result and timing breakdown from GMRES iterative solves."""

    converged: bool
    n_iterations: int
    final_rel_residual: float
    operator_setup_ms: float
    precond_setup_ms: float
    gmres_solve_ms: float
    total_ms: float
    near_apply_ms: float
    far_apply_ms: float
    precond_apply_ms: float
    n_matvecs: int
    total_runtime_near_kernel_evals: int
    residual_history: tuple[float, ...]
    solution: np.ndarray


# ---------------------------------------------------------------------------
# 2. Loopty Native-C & Verified AOT Backend Helpers
# ---------------------------------------------------------------------------


def _f64p(arr: np.ndarray) -> np.ndarray:
    """Return a C-contiguous ``float64`` array view/copy for AOT calls."""
    return np.ascontiguousarray(arr, dtype=np.float64)


def _i32p(arr: np.ndarray) -> np.ndarray:
    """Return a C-contiguous ``int32`` array view/copy for AOT calls."""
    return np.ascontiguousarray(arr, dtype=np.int32)


def _i64p(arr: np.ndarray) -> np.ndarray:
    """Return a C-contiguous ``int64`` array view/copy for AOT calls."""
    return np.ascontiguousarray(arr, dtype=np.int64)


def _can_use_compiled(
    surface: IntrinsicPatchSurface,
    order: int,
    use_compiled: bool,
) -> bool:
    """Return ``True`` iff compiled Loopty/AOT kernels are enabled and valid."""
    return bool(
        use_compiled and surface.quad_order <= 20 and 0 <= int(order) <= 32
    )


def _get_bbq_fast_lib() -> BBQAOTHelpers | None:
    """Load (or compile once with SHA-256 verification) the BBQ AOT helpers."""
    return load_bbq_aot_helpers()


def bbq_fast_backend_available() -> bool:
    """Return ``True`` when the Loopty Native-C and BBQ AOT helpers are ready."""
    return bool(native_c_available() and bbq_aot_helpers_available())


def bbq_fast_backend_info() -> dict[str, Any]:
    """Return sanitized metadata describing the active Loopty/AOT backend."""
    return bbq_aot_helpers_info()


def _set_bbq_omp_threads(nt: int) -> None:
    """Configure OpenMP thread count for compiled Loopty/AOT execution."""
    if nt > 0:
        aot = load_bbq_aot_helpers()
        if (
            aot is not None
            and "set_omp_threads_bbq_c" in aot.external_function_names
        ):
            aot["set_omp_threads_bbq_c"](int(nt))


def _loopty_bbq_l2p_add_f64(
    n_balls: int,
    m_b: int,
    n_modes: int,
    reg_mats: np.ndarray,
    loc_coeffs: np.ndarray,
    out: np.ndarray,
    nt: int,
) -> None:
    """Accumulate real ball local expansions via Loopty Native-C."""
    if n_balls <= 0 or m_b <= 0 or n_modes <= 0:
        return
    par = int(nt) != 1 and n_balls >= 2
    if par and int(nt) > 1:
        _set_bbq_omp_threads(int(nt))
    kern = _bbq_kernel("bbq_l2p_add_real", "<f8", parallel=par)
    kern(
        reg_mats=np.ascontiguousarray(reg_mats, dtype=np.float64).reshape(
            n_balls, m_b, n_modes
        ),
        loc_coeffs=np.ascontiguousarray(loc_coeffs, dtype=np.float64).reshape(
            n_balls, n_modes
        ),
        out=out.reshape(n_balls, m_b),
    )


def _loopty_bbq_l2p_add_c128(
    n_balls: int,
    m_b: int,
    n_modes: int,
    reg_mats: np.ndarray,
    loc_r: np.ndarray,
    loc_i: np.ndarray,
    out_r: np.ndarray,
    out_i: np.ndarray,
    nt: int,
) -> None:
    """Accumulate complex ball local expansions via Loopty Native-C."""
    if n_balls <= 0 or m_b <= 0 or n_modes <= 0:
        return
    par = int(nt) != 1 and n_balls >= 2
    if par and int(nt) > 1:
        _set_bbq_omp_threads(int(nt))
    kern = _bbq_kernel("bbq_l2p_add_complex", "<f8", parallel=par)
    kern(
        reg_mats=np.ascontiguousarray(reg_mats, dtype=np.float64).reshape(
            n_balls, m_b, n_modes
        ),
        loc_re=np.ascontiguousarray(loc_r, dtype=np.float64).reshape(
            n_balls, n_modes
        ),
        loc_im=np.ascontiguousarray(loc_i, dtype=np.float64).reshape(
            n_balls, n_modes
        ),
        out_re=out_r.reshape(n_balls, m_b),
        out_im=out_i.reshape(n_balls, m_b),
    )


def _loopty_octree_m2l_apply_mats_f64(
    n_tgt_boxes: int,
    n_modes: int,
    tgt_ptr: np.ndarray,
    pair_src: np.ndarray,
    pair_grp: np.ndarray,
    t_mats: np.ndarray,
    mult_in: np.ndarray,
    loc_out: np.ndarray,
    nt: int,
) -> None:
    """Apply precomputed real octree M2L matrices via Loopty Native-C."""
    if n_tgt_boxes <= 0 or pair_src.size == 0 or n_modes <= 0:
        return
    par = int(nt) != 1 and n_tgt_boxes >= 2
    if par and int(nt) > 1:
        _set_bbq_omp_threads(int(nt))
    kern = _bbq_kernel("octree_m2l_apply_mats", "<f8", parallel=par)
    kern(
        pair_src=_make_bbq_rows(tgt_ptr, pair_src),
        pair_grp=_make_bbq_rows(tgt_ptr, pair_grp),
        t_mats=np.ascontiguousarray(t_mats, dtype=np.float64).reshape(
            -1, n_modes, n_modes
        ),
        mult_in=np.ascontiguousarray(mult_in, dtype=np.float64).reshape(
            -1, n_modes
        ),
        loc_out=loc_out.reshape(n_tgt_boxes, n_modes),
    )


def _loopty_octree_m2l_apply_mats_c128(
    n_tgt_boxes: int,
    n_modes: int,
    tgt_ptr: np.ndarray,
    pair_src: np.ndarray,
    pair_grp: np.ndarray,
    t_re: np.ndarray,
    t_im: np.ndarray,
    mult_r: np.ndarray,
    mult_i: np.ndarray,
    loc_r: np.ndarray,
    loc_i: np.ndarray,
    nt: int,
) -> None:
    """Apply precomputed complex octree M2L matrices via Loopty Native-C."""
    if n_tgt_boxes <= 0 or pair_src.size == 0 or n_modes <= 0:
        return
    par = int(nt) != 1 and n_tgt_boxes >= 2
    if par and int(nt) > 1:
        _set_bbq_omp_threads(int(nt))
    kern = _bbq_kernel("octree_m2l_apply_mats", "<c16", parallel=par)
    kern(
        pair_src=_make_bbq_rows(tgt_ptr, pair_src),
        pair_grp=_make_bbq_rows(tgt_ptr, pair_grp),
        t_mats_re=np.ascontiguousarray(t_re, dtype=np.float64).reshape(
            -1, n_modes, n_modes
        ),
        t_mats_im=np.ascontiguousarray(t_im, dtype=np.float64).reshape(
            -1, n_modes, n_modes
        ),
        mult_in_re=np.ascontiguousarray(mult_r, dtype=np.float64).reshape(
            -1, n_modes
        ),
        mult_in_im=np.ascontiguousarray(mult_i, dtype=np.float64).reshape(
            -1, n_modes
        ),
        loc_out_re=loc_r.reshape(n_tgt_boxes, n_modes),
        loc_out_im=loc_i.reshape(n_tgt_boxes, n_modes),
    )


def _loopty_bbq_smooth_rows_apply_f64(
    n_panels: int,
    n_b: int,
    m_src: int,
    kernel_code: int,
    param: float,
    beta_dl: float,
    gamma_sl: float,
    task_ptr: np.ndarray,
    task_tgt_local: np.ndarray,
    task_src_panel: np.ndarray,
    tx: np.ndarray,
    ty: np.ndarray,
    tz: np.ndarray,
    sx: np.ndarray,
    sy: np.ndarray,
    sz: np.ndarray,
    snx: np.ndarray,
    sny: np.ndarray,
    snz: np.ndarray,
    sw: np.ndarray,
    out: np.ndarray,
    keval_count_out: np.ndarray,
    nt: int,
) -> None:
    """Apply real smooth quadrature rows via Loopty Native-C."""
    if n_panels <= 0 or task_tgt_local.size == 0 or m_src <= 0:
        return
    par = int(nt) != 1 and n_panels >= 4
    if par and int(nt) > 1:
        _set_bbq_omp_threads(int(nt))
    kern = _bbq_kernel(
        "bbq_smooth_rows_apply_real",
        "<f8",
        parallel=par,
        is_yukawa=(int(kernel_code) == 1),
    )
    kern(
        task_tgt_local=_make_bbq_rows(task_ptr, task_tgt_local),
        task_src_panel=_make_bbq_rows(task_ptr, task_src_panel),
        tx=np.ascontiguousarray(tx, dtype=np.float64).reshape(n_panels, n_b),
        ty=np.ascontiguousarray(ty, dtype=np.float64).reshape(n_panels, n_b),
        tz=np.ascontiguousarray(tz, dtype=np.float64).reshape(n_panels, n_b),
        sx=np.ascontiguousarray(sx, dtype=np.float64).reshape(n_panels, m_src),
        sy=np.ascontiguousarray(sy, dtype=np.float64).reshape(n_panels, m_src),
        sz=np.ascontiguousarray(sz, dtype=np.float64).reshape(n_panels, m_src),
        snx=np.ascontiguousarray(snx, dtype=np.float64).reshape(n_panels, m_src),
        sny=np.ascontiguousarray(sny, dtype=np.float64).reshape(n_panels, m_src),
        snz=np.ascontiguousarray(snz, dtype=np.float64).reshape(n_panels, m_src),
        sw=np.ascontiguousarray(sw, dtype=np.float64).reshape(n_panels, m_src),
        param=float(param),
        beta_dl=float(beta_dl),
        gamma_sl=float(gamma_sl),
        out=out.reshape(n_panels, n_b),
    )
    keval_count_out[0] += int(task_tgt_local.size) * int(m_src)


def _loopty_bbq_smooth_rows_apply_c128(
    n_panels: int,
    n_b: int,
    m_src: int,
    param: float,
    beta_r: float,
    beta_i: float,
    gamma_r: float,
    gamma_i: float,
    task_ptr: np.ndarray,
    task_tgt_local: np.ndarray,
    task_src_panel: np.ndarray,
    tx: np.ndarray,
    ty: np.ndarray,
    tz: np.ndarray,
    sx: np.ndarray,
    sy: np.ndarray,
    sz: np.ndarray,
    snx: np.ndarray,
    sny: np.ndarray,
    snz: np.ndarray,
    sw_r: np.ndarray,
    sw_i: np.ndarray,
    out_r: np.ndarray,
    out_i: np.ndarray,
    keval_count_out: np.ndarray,
    nt: int,
) -> None:
    """Apply complex Helmholtz smooth quadrature rows via Loopty Native-C."""
    if n_panels <= 0 or task_tgt_local.size == 0 or m_src <= 0:
        return
    par = int(nt) != 1 and n_panels >= 4
    if par and int(nt) > 1:
        _set_bbq_omp_threads(int(nt))
    kern = _bbq_kernel("bbq_smooth_rows_apply_helmholtz", "<f8", parallel=par)
    kern(
        task_tgt_local=_make_bbq_rows(task_ptr, task_tgt_local),
        task_src_panel=_make_bbq_rows(task_ptr, task_src_panel),
        tx=np.ascontiguousarray(tx, dtype=np.float64).reshape(n_panels, n_b),
        ty=np.ascontiguousarray(ty, dtype=np.float64).reshape(n_panels, n_b),
        tz=np.ascontiguousarray(tz, dtype=np.float64).reshape(n_panels, n_b),
        sx=np.ascontiguousarray(sx, dtype=np.float64).reshape(n_panels, m_src),
        sy=np.ascontiguousarray(sy, dtype=np.float64).reshape(n_panels, m_src),
        sz=np.ascontiguousarray(sz, dtype=np.float64).reshape(n_panels, m_src),
        snx=np.ascontiguousarray(snx, dtype=np.float64).reshape(n_panels, m_src),
        sny=np.ascontiguousarray(sny, dtype=np.float64).reshape(n_panels, m_src),
        snz=np.ascontiguousarray(snz, dtype=np.float64).reshape(n_panels, m_src),
        sw_re=np.ascontiguousarray(sw_r, dtype=np.float64).reshape(n_panels, m_src),
        sw_im=np.ascontiguousarray(sw_i, dtype=np.float64).reshape(n_panels, m_src),
        param=float(param),
        beta_re=float(beta_r),
        beta_im=float(beta_i),
        gamma_re=float(gamma_r),
        gamma_im=float(gamma_i),
        out_re=out_r.reshape(n_panels, n_b),
        out_im=out_i.reshape(n_panels, n_b),
    )
    keval_count_out[0] += int(task_tgt_local.size) * int(m_src)

# ---------------------------------------------------------------------------
# 3. Reference Quadrature Tables and Compiled 3D Octree FMM Far Field
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class _SelfPolarSinhTable:
    """Geometry-independent reference-square 1D polar-sinh tables for order ``q``."""

    quad_order: int
    n_rad: int
    n_ang: int
    psi_panel_width: float
    n_tris: int
    tri_tgt_node: np.ndarray
    tri_is_u_perp: np.ndarray
    tri_n_rad: np.ndarray
    tri_n_psi: np.ndarray
    tri_lp_off: np.ndarray
    tri_lpar_off: np.ndarray
    tri_w_off: np.ndarray
    all_l_perp: np.ndarray
    all_d_perp: np.ndarray
    all_l_par: np.ndarray
    all_d_par: np.ndarray
    all_w_tri: np.ndarray
    total_quad_pts_per_panel: int


@lru_cache(maxsize=32)
def _cached_bary_diff_1d(
    nodes_bytes: bytes, q: int
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return cached ``(gl_x, bary_w, diff_mat)`` for 1D Lagrange interpolation."""
    x = np.frombuffer(nodes_bytes, dtype=np.float64).copy()
    diff = x[:, None] - x[None, :]
    np.fill_diagonal(diff, 1.0)
    bw = np.ascontiguousarray(1.0 / np.prod(diff, axis=1), dtype=np.float64)
    d_nod = (bw[None, :] / bw[:, None]) / diff
    np.fill_diagonal(d_nod, 0.0)
    np.fill_diagonal(d_nod, -np.sum(d_nod, axis=1))
    return x, bw, np.ascontiguousarray(d_nod, dtype=np.float64)


def _lagrange_1d_val_deriv_safe(
    src_nodes: np.ndarray, eval_pts: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """Compute cancellation-free 1D barycentric Lagrange values and derivatives.

    Evaluates derivatives via ``D(t) = L(t) @ D_nodal``, avoiding catastrophic
    ``1 / (t - x_j)`` cancellation near interpolation nodes.
    """
    x_in = np.ascontiguousarray(src_nodes, dtype=np.float64)
    x, bw, d_nod = _cached_bary_diff_1d(x_in.tobytes(), len(x_in))
    t = np.asarray(eval_pts, dtype=np.float64).ravel()
    if t.size == 0:
        q = x.size
        return np.empty((0, q), dtype=np.float64), np.empty((0, q), dtype=np.float64)

    dt = t[:, None] - x[None, :]
    ex = np.abs(dt) < 1e-14
    safe = np.where(ex, 1.0, dt)
    w_over_dt = bw[None, :] / safe
    s0 = np.sum(w_over_dt, axis=1, keepdims=True)
    l_mat = w_over_dt / s0

    er = np.any(ex, axis=1)
    if np.any(er):
        l_mat[er] = ex[er].astype(np.float64)

    d_mat = l_mat @ d_nod
    return (
        np.ascontiguousarray(l_mat, dtype=np.float64),
        np.ascontiguousarray(d_mat, dtype=np.float64),
    )


@lru_cache(maxsize=32)
def _build_self_polar_sinh_table(
    quad_order: int,
    n_rad: int,
    n_ang: int,
    psi_panel_width: float,
) -> _SelfPolarSinhTable:
    """Build cached geometry-independent 1D polar-sinh tables on ``[-1, 1]^2``."""
    q = int(quad_order)
    gl_x, _ = leggauss(q)
    gu, gv = np.meshgrid(gl_x, gl_x, indexing="ij")
    u_ref = gu.ravel()
    v_ref = gv.ravel()
    n_b = q * q

    ga, gwa = leggauss(n_ang)
    gr, gwr = leggauss(n_rad)
    t_rad = 0.5 * (gr + 1.0)
    wt_rad = 0.5 * gwr

    tri_tgt: list[int] = []
    tri_u: list[int] = []
    tri_nr: list[int] = []
    tri_np: list[int] = []
    perp_pts_list: list[np.ndarray] = []
    par_pts_list: list[np.ndarray] = []
    w_list: list[np.ndarray] = []
    lp_offs: list[int] = []
    lpar_offs: list[int] = []
    w_offs: list[int] = []

    lp_pos = 0
    lpar_pos = 0
    w_pos = 0
    total_q = 0

    for a in range(n_b):
        u0 = float(u_ref[a])
        v0 = float(v_ref[a])
        tri_specs = (
            (1.0 - u0, 1.0, v0, True),
            (1.0 + u0, -1.0, v0, True),
            (1.0 - v0, 1.0, u0, False),
            (1.0 + v0, -1.0, u0, False),
        )
        for h_perp, sign_perp, par0, is_u_perp in tri_specs:
            if h_perp <= 1e-12:
                continue
            p_min = math.asinh((-1.0 - par0) / h_perp)
            p_max = math.asinh((1.0 - par0) / h_perp)
            if p_min < -0.25 and p_max > 0.25:
                n_lo = max(1, math.ceil(-p_min / psi_panel_width))
                n_hi = max(1, math.ceil(p_max / psi_panel_width))
                cuts = list(np.linspace(p_min, 0.0, n_lo + 1))[:-1] + list(
                    np.linspace(0.0, p_max, n_hi + 1)
                )
            else:
                n_a = max(1, math.ceil((p_max - p_min) / psi_panel_width))
                cuts = list(np.linspace(p_min, p_max, n_a + 1))
            psi = np.concatenate(
                [
                    0.5 * (cuts[k] + cuts[k + 1])
                    + 0.5 * (cuts[k + 1] - cuts[k]) * ga
                    for k in range(len(cuts) - 1)
                ]
            )
            w_psi = np.concatenate(
                [0.5 * (cuts[k + 1] - cuts[k]) * gwa for k in range(len(cuts) - 1)]
            )
            n_psi = len(psi)
            ch = np.cosh(psi)
            sh = np.sinh(psi)

            perp_1d = (u0 if is_u_perp else v0) + t_rad * (sign_perp * h_perp)
            par_2d = par0 + t_rad[:, None] * (h_perp * sh[None, :])
            w_tri = (t_rad * wt_rad)[:, None] * (h_perp * h_perp * ch * w_psi)[
                None, :
            ]

            tri_tgt.append(a)
            tri_u.append(1 if is_u_perp else 0)
            tri_nr.append(n_rad)
            tri_np.append(n_psi)
            lp_offs.append(lp_pos)
            lpar_offs.append(lpar_pos)
            w_offs.append(w_pos)

            perp_pts_list.append(perp_1d)
            par_pts_list.append(par_2d.ravel())
            w_f = np.ascontiguousarray(w_tri.ravel(), dtype=np.float64)
            w_list.append(w_f)

            lp_pos += n_rad * q
            lpar_pos += n_rad * n_psi * q
            w_pos += w_f.size
            total_q += n_rad * n_psi

    # Two batched cancellation-free Lagrange evaluations instead of 2*n_tris calls
    all_l_perp, all_d_perp = _lagrange_1d_val_deriv_safe(
        gl_x, np.concatenate(perp_pts_list)
    )
    all_l_par, all_d_par = _lagrange_1d_val_deriv_safe(
        gl_x, np.concatenate(par_pts_list)
    )

    return _SelfPolarSinhTable(
        quad_order=q,
        n_rad=n_rad,
        n_ang=n_ang,
        psi_panel_width=psi_panel_width,
        n_tris=len(tri_tgt),
        tri_tgt_node=np.ascontiguousarray(tri_tgt, dtype=np.int32),
        tri_is_u_perp=np.ascontiguousarray(tri_u, dtype=np.int32),
        tri_n_rad=np.ascontiguousarray(tri_nr, dtype=np.int32),
        tri_n_psi=np.ascontiguousarray(tri_np, dtype=np.int32),
        tri_lp_off=np.ascontiguousarray(lp_offs, dtype=np.int64),
        tri_lpar_off=np.ascontiguousarray(lpar_offs, dtype=np.int64),
        tri_w_off=np.ascontiguousarray(w_offs, dtype=np.int64),
        all_l_perp=np.ascontiguousarray(all_l_perp.ravel(), dtype=np.float64),
        all_d_perp=np.ascontiguousarray(all_d_perp.ravel(), dtype=np.float64),
        all_l_par=np.ascontiguousarray(all_l_par.ravel(), dtype=np.float64),
        all_d_par=np.ascontiguousarray(all_d_par.ravel(), dtype=np.float64),
        all_w_tri=np.ascontiguousarray(np.concatenate(w_list), dtype=np.float64),
        total_quad_pts_per_panel=int(total_q),
    )


def _barycentric_weights_1d(gl_x: np.ndarray) -> np.ndarray:
    """Return barycentric interpolation weights for 1D Gauss--Legendre nodes."""
    diff = gl_x[:, None] - gl_x[None, :]
    np.fill_diagonal(diff, 1.0)
    return np.ascontiguousarray(1.0 / np.prod(diff, axis=1), dtype=np.float64)


def _gl_sphere_quadrature(n_theta: int) -> tuple[np.ndarray, np.ndarray]:
    """Return exact Gauss--Legendre x equispaced unit-sphere nodes and weights."""
    mu, wmu = leggauss(n_theta)
    st = np.sqrt(np.maximum(0.0, 1.0 - mu * mu))
    n_phi = 2 * n_theta
    phi = np.linspace(0.0, 2.0 * math.pi, n_phi, endpoint=False, dtype=np.float64)
    w_phi = 2.0 * math.pi / float(n_phi)
    pts = np.stack(
        [
            (st[:, None] * np.cos(phi)[None, :]).ravel(),
            (st[:, None] * np.sin(phi)[None, :]).ravel(),
            np.broadcast_to(mu[:, None], (n_theta, n_phi)).ravel(),
        ],
        axis=-1,
    )
    wts = np.broadcast_to(wmu[:, None] * w_phi, (n_theta, n_phi)).ravel()
    return (
        np.ascontiguousarray(pts, dtype=np.float64),
        np.ascontiguousarray(wts, dtype=np.float64),
    )


@lru_cache(maxsize=32)
def _cached_check_sphere_basis(
    order_fmm: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return cached ``(chk_dirs, chk_wts, y_chk_T)`` for spherical check grids."""
    dirs, wts = _gl_sphere_quadrature(int(order_fmm) + 1)
    y_chk, _ = eval_bbq_regular_basis(
        dirs, 1.0, int(order_fmm), family="laplace", param=0.0
    )
    y_chk_t = np.ascontiguousarray(y_chk.T, dtype=np.float64)
    return dirs, wts, y_chk_t


def _build_panel_upsampling_geometry(
    surface: IntrinsicPatchSurface, q_up: int
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Return ``(l_1d, up_nodes, up_normals, up_weights)`` for order ``q_up``."""
    xu, wu = leggauss(q_up)
    gu, gv = np.meshgrid(xu, xu, indexing="ij")
    lu_1d, _du_1d = _lagrange_1d_val_deriv_safe(surface.gl_x, xu)
    lu_2d, du_2d = _lagrange_1d_val_deriv_safe(surface.gl_x, gu.ravel())
    lv_2d, dv_2d = _lagrange_1d_val_deriv_safe(surface.gl_x, gv.ravel())
    p_grid = surface.panel_nodes.reshape(
        surface.n_panels, surface.quad_order, surface.quad_order, 3
    )
    coords, nrms, jac = eval_intrinsic_patch_chart_batched(
        p_grid, lu_2d, du_2d, lv_2d, dv_2d
    )
    w2d = (wu[:, None] * wu[None, :]).ravel()
    wts = jac * w2d[None, :]
    return (
        np.ascontiguousarray(lu_1d, dtype=np.float64),
        np.ascontiguousarray(coords, dtype=np.float64),
        np.ascontiguousarray(nrms, dtype=np.float64),
        np.ascontiguousarray(wts, dtype=np.float64),
    )


def _select_quadrature_params(
    surface: IntrinsicPatchSurface, tol: float
) -> tuple[int, int, float, int, float, float, float]:
    """Return ``(n_rad, n_ang, psi_pw, n_sinh, sinh_pw, d_sinh_cut, d_mid_cut)``."""
    q = surface.quad_order
    aniso = surface.metric_anisotropy
    if tol <= 5e-10:
        n_rad, n_ang, n_sinh, sinh_pw = max(11, q + 1), 12, max(11, q), 1.95
        d_sinh_cut = 0.70
        d_mid_cut = 1.65 if q <= 8 else 1.40
    elif tol <= 5e-8:
        n_rad, n_ang, n_sinh, sinh_pw = max(10, q + 1), 12, max(10, q), 2.05
        d_sinh_cut = 0.65
        d_mid_cut = 1.55 if q <= 8 else 1.30
    else:
        n_rad, n_ang, n_sinh, sinh_pw = max(9, q), 9, max(9, q - 1), 2.4
        d_sinh_cut = 0.45
        d_mid_cut = 1.15
    psi_pw = min(2.3, max(1.0, 3.0 / max(aniso, 1.0)))
    if aniso > 2.0:
        n_ang = max(n_ang, 14)
        sinh_pw = min(sinh_pw, 1.75 if aniso > 2.6 else 1.95)
    return n_rad, n_ang, psi_pw, n_sinh, sinh_pw, d_sinh_cut, d_mid_cut


def _select_ball_order(tol: float) -> int:
    """Select spherical-harmonic/Bessel local-ball order for ``tol``."""
    if tol <= 2e-9:
        return 14
    if tol <= 5e-8:
        return 12
    return 10


class _CompiledOctreeFarField:
    """Compiled C99+OpenMP spherical-harmonic/Bessel 3D Octree FMM far field.

    Supports Laplace, Yukawa, and Helmholtz (with resonance-free Robin check-
    sphere projection) for fused ``beta*D + gamma*S`` surface layer potentials.
    Translates well-separated octree List-2+ boxes directly into leaf-box local
    expansions and then either directly into BBQ patch balls (``L2L-to-ball``)
    or directly onto target points.
    """

    def __init__(
        self,
        surface: IntrinsicPatchSurface,
        spec: FastBBQOperatorSpec,
        *,
        tol: float = 1e-9,
        order_fmm: int | None = None,
        sep_factor: float = 1.95,
        cache_m2l: bool = False,
        n_threads: int = 0,
        use_compiled: bool = True,
    ) -> None:
        self.surface = surface
        self.spec = spec
        self.tol = float(tol)
        self.cache_m2l = bool(cache_m2l)
        self.n_threads = int(n_threads)
        self.order_fmm = (
            _select_ball_order(tol) if order_fmm is None else int(order_fmm)
        )
        self.use_compiled = _can_use_compiled(
            surface, self.order_fmm, bool(use_compiled)
        )
        self.n_modes = (self.order_fmm + 1) * (self.order_fmm + 1)
        self.sep_factor = float(sep_factor)

        n_p = surface.n_panels
        nodes = surface.nodes
        mins = np.min(nodes, axis=0)
        maxs = np.max(nodes, axis=0)
        span = float(np.max(maxs - mins))
        if span <= 0.0:
            span = 1.0
        pad = 1e-5 * span
        extent = span + 2.0 * pad
        origin = 0.5 * (mins + maxs) - 0.5 * extent

        # Select octree depth L so nonempty leaf boxes hold ~1-4 patches
        if n_p <= 24:
            lev = 0
        elif n_p <= 44:
            lev = 2
        elif n_p <= 450:
            lev = 3
        elif n_p <= 1800:
            lev = 4
        elif n_p <= 7200:
            lev = 5
        else:
            lev = 6
        self.level = lev
        self.enabled = lev >= 2

        # Flat SoA source geometry arrays
        self._sx = np.ascontiguousarray(nodes[:, 0], dtype=np.float64)
        self._sy = np.ascontiguousarray(nodes[:, 1], dtype=np.float64)
        self._sz = np.ascontiguousarray(nodes[:, 2], dtype=np.float64)
        nrms = surface.normals
        self._snx = np.ascontiguousarray(nrms[:, 0], dtype=np.float64)
        self._sny = np.ascontiguousarray(nrms[:, 1], dtype=np.float64)
        self._snz = np.ascontiguousarray(nrms[:, 2], dtype=np.float64)

        self.panel_to_leaf = np.zeros(n_p, dtype=np.int32)
        self.pt_to_leaf = np.zeros(surface.n_nodes, dtype=np.int32)
        self.near_panels: list[tuple[int, ...]] = []
        self.far_panels: list[tuple[int, ...]] = []
        self._levels_data: list[dict[str, Any]] = []
        self._chk_dirs, self._chk_wts, self._y_chk_T = _cached_check_sphere_basis(
            self.order_fmm
        )
        self._n_chk = int(self._chk_dirs.shape[0])
        self.storage_floats = 0

        if not self.enabled:
            self.n_leaves = 1
            self.leaf_centers = np.ascontiguousarray(
                np.mean(surface.panel_centers, axis=0, keepdims=True),
                dtype=np.float64,
            )
            self.leaf_radius = float(
                np.max(np.linalg.norm(nodes - self.leaf_centers[0], axis=-1))
            )
            for i in range(n_p):
                self.near_panels.append(tuple(j for j in range(n_p) if j != i))
                self.far_panels.append(())
            return

        # Build uniform octree hierarchy from lev down to level 2
        nb = 1 << lev
        side = extent / float(nb)
        c_p = surface.panel_centers
        ijk = np.clip(
            np.floor((c_p - origin[None, :]) / side).astype(np.int32), 0, nb - 1
        )
        keys = (ijk[:, 0] * nb + ijk[:, 1]) * nb + ijk[:, 2]
        uniq_keys, inv = np.unique(keys, return_inverse=True)
        n_leaves = int(uniq_keys.size)
        self.n_leaves = n_leaves
        self.panel_to_leaf = np.ascontiguousarray(inv, dtype=np.int32)
        self.pt_to_leaf = np.ascontiguousarray(
            np.repeat(self.panel_to_leaf, surface.n_b), dtype=np.int32
        )

        # CSR panels per leaf box
        order_p = np.argsort(inv, kind="stable").astype(np.int32)
        counts = np.bincount(inv, minlength=n_leaves).astype(np.int32)
        leaf_panel_ptr = np.zeros(n_leaves + 1, dtype=np.int32)
        np.cumsum(counts, out=leaf_panel_ptr[1:])
        self._leaf_panel_ptr = leaf_panel_ptr
        self._leaf_panels = np.ascontiguousarray(order_p, dtype=np.int32)

        # Build box geometry and hierarchy for levels [2, ..., lev]
        # Leaf coordinates and centers
        liz = uniq_keys % nb
        lrem = uniq_keys // nb
        liy = lrem % nb
        lix = lrem // nb
        leaf_ijk = np.column_stack((lix, liy, liz)).astype(np.int32)
        leaf_centers = origin[None, :] + (leaf_ijk.astype(np.float64) + 0.5) * side

        # Actual per-box enclosing radii at leaf level
        leaf_box_radii = np.empty(n_leaves, dtype=np.float64)
        leaf_pts_by_box: list[np.ndarray] = []
        for b in range(n_leaves):
            ps, pe = int(leaf_panel_ptr[b]), int(leaf_panel_ptr[b + 1])
            pids = order_p[ps:pe]
            pts_b = surface.panel_nodes[pids].reshape(-1, 3)
            leaf_pts_by_box.append(pts_b)
            leaf_box_radii[b] = float(
                np.max(np.linalg.norm(pts_b - leaf_centers[b], axis=-1))
            )
        self.leaf_centers = np.ascontiguousarray(leaf_centers, dtype=np.float64)
        self.leaf_box_radii = leaf_box_radii
        self.leaf_radius = float(max(float(np.max(leaf_box_radii)), 0.5 * side))

        # Construct level hierarchy (from coarse level 2 up to leaf level `lev`)
        cur_ijk = leaf_ijk
        cur_centers = self.leaf_centers
        cur_box_radii = leaf_box_radii
        cur_pts_by_box = leaf_pts_by_box
        cur_radius = self.leaf_radius
        cur_side = side
        level_dicts: dict[int, dict[str, Any]] = {}

        for lv in range(lev, 1, -1):
            n_b_lv = int(cur_ijk.shape[0])
            level_dicts[lv] = {
                "level": lv,
                "n_boxes": n_b_lv,
                "ijk": cur_ijk,
                "centers": np.ascontiguousarray(cur_centers, dtype=np.float64),
                "side": float(cur_side),
                "radius": float(cur_radius),
                "box_radii": np.ascontiguousarray(cur_box_radii, dtype=np.float64),
            }
            if lv > 2:
                p_ijk = cur_ijk // 2
                p_nb = 1 << (lv - 1)
                p_keys = (p_ijk[:, 0] * p_nb + p_ijk[:, 1]) * p_nb + p_ijk[:, 2]
                up_keys, p_inv = np.unique(p_keys, return_inverse=True)
                level_dicts[lv]["parent_of"] = np.ascontiguousarray(
                    p_inv, dtype=np.int32
                )
                level_dicts[lv]["octant_of"] = np.ascontiguousarray(
                    (cur_ijk[:, 0] & 1) * 4
                    + (cur_ijk[:, 1] & 1) * 2
                    + (cur_ijk[:, 2] & 1),
                    dtype=np.int32,
                )
                piz = up_keys % p_nb
                prem = up_keys // p_nb
                piy = prem % p_nb
                pix = prem // p_nb
                next_ijk = np.column_stack((pix, piy, piz)).astype(np.int32)
                next_side = 2.0 * cur_side
                next_centers = (
                    origin[None, :] + (next_ijk.astype(np.float64) + 0.5) * next_side
                )
                n_par = int(up_keys.size)
                next_pts_by_box: list[np.ndarray] = []
                next_box_radii = np.empty(n_par, dtype=np.float64)
                for pb in range(n_par):
                    ch_ids = np.flatnonzero(p_inv == pb)
                    pts_pb = np.vstack([cur_pts_by_box[int(c)] for c in ch_ids])
                    next_pts_by_box.append(pts_pb)
                    next_box_radii[pb] = float(
                        np.max(np.linalg.norm(pts_pb - next_centers[pb], axis=-1))
                    )
                next_rad = float(max(float(np.max(next_box_radii)), 0.5 * next_side))
                cur_ijk = next_ijk
                cur_centers = next_centers
                cur_box_radii = next_box_radii
                cur_pts_by_box = next_pts_by_box
                cur_radius = next_rad
                cur_side = next_side

        # Determine List-2 M2L pairs using level check-sphere radius safely:
        # Target check sphere sits at radius `R_level = ld["radius"]`, so require
        # `dist >= sep_factor * (R_level + r_box[a])` to guarantee `r_box[a]/(dist
        # - R_level) <= 1/(sep_factor - 1)`!
        top_lv = 2
        top_d = level_dicts[top_lv]
        n_top = top_d["n_boxes"]
        c_top = top_d["centers"]
        r_top = top_d["box_radii"]
        r_top_lvl = float(top_d["radius"])
        d_top = np.linalg.norm(c_top[:, None, :] - c_top[None, :, :], axis=-1)
        top_m2l_pairs: list[tuple[int, int]] = []
        colleagues: dict[int, set[int]] = {b: set() for b in range(n_top)}
        for b in range(n_top):
            for a in range(n_top):
                if a == b:
                    colleagues[b].add(a)
                elif (
                    d_top[b, a]
                    >= self.sep_factor * (r_top_lvl + float(r_top[a]))
                    + 0.15 * r_top_lvl
                ):
                    top_m2l_pairs.append((b, a))
                else:
                    colleagues[b].add(a)
        top_d["m2l_pairs"] = top_m2l_pairs

        # Refine colleagues down to leaf level
        for lv in range(3, lev + 1):
            ld = level_dicts[lv]
            n_cur = ld["n_boxes"]
            par_of = ld["parent_of"]
            children_of: dict[int, list[int]] = {}
            for c_idx, p_idx in enumerate(par_of):
                children_of.setdefault(int(p_idx), []).append(c_idx)
            ld["children_of"] = children_of

            c_cur = ld["centers"]
            r_cur = ld["box_radii"]
            r_cur_lvl = float(ld["radius"])
            m2l_pairs: list[tuple[int, int]] = []
            next_coll: dict[int, set[int]] = {b: set() for b in range(n_cur)}
            for b in range(n_cur):
                pb = int(par_of[b])
                cb = c_cur[b]
                for pa in colleagues[pb]:
                    for a in children_of.get(pa, ()):
                        if a == b:
                            next_coll[b].add(a)
                        else:
                            dist = float(np.linalg.norm(cb - c_cur[a]))
                            if (
                                dist
                                >= self.sep_factor * (r_cur_lvl + float(r_cur[a]))
                                + 0.15 * r_cur_lvl
                            ):
                                m2l_pairs.append((b, a))
                            else:
                                next_coll[b].add(a)
            ld["m2l_pairs"] = m2l_pairs
            colleagues = next_coll

        # Leaf near/far panel lists derived strictly from leaf colleagues!
        leaf_colleagues = colleagues
        for i in range(n_p):
            bi = int(self.panel_to_leaf[i])
            near_set: list[int] = []
            for bj in sorted(leaf_colleagues[bi]):
                ps, pe = int(leaf_panel_ptr[bj]), int(leaf_panel_ptr[bj + 1])
                for p_id in order_p[ps:pe]:
                    pj = int(p_id)
                    if pj != i:
                        near_set.append(pj)
            near_set_sorted = sorted(near_set)
            near_lookup = set(near_set_sorted)
            near_lookup.add(i)
            self.near_panels.append(tuple(near_set_sorted))
            self.far_panels.append(
                tuple(j for j in range(n_p) if j not in near_lookup)
            )

        # Precompute projection matrices, M2M/L2L octant matrices, and
        # target-grouped M2L plans
        for lv in range(2, lev + 1):
            ld = level_dicts[lv]
            rad = ld["radius"]
            proj_r, proj_i, use_rob = self._build_check_projection_matrix(rad)
            ld["proj_r"] = proj_r
            ld["proj_i"] = proj_i
            ld["use_robin"] = use_rob
            self._pack_m2l_groups(ld)
            ld["t_mats_r"] = None
            ld["t_mats_i"] = None
            if self.cache_m2l and ld["n_groups"] > 0:
                self._precompute_m2l_mats(ld)
            if lv > 2:
                par_rad = level_dicts[lv - 1]["radius"]
                m2m_ops, l2l_ops = self._build_octant_transfer_matrices(
                    child_side=ld["side"],
                    child_rad=rad,
                    parent_rad=par_rad,
                )
                ld["m2m_ops"] = m2m_ops
                ld["l2l_ops"] = l2l_ops
                self.storage_floats += int(m2m_ops.size + l2l_ops.size) * (
                    2 if self.spec.is_complex else 1
                )
            self.storage_floats += int(proj_r.size) * (2 if use_rob else 1)
            self._levels_data.append(ld)

    def _build_check_projection_matrix(
        self, box_radius: float
    ) -> tuple[np.ndarray, np.ndarray, int]:
        """Build exact orthogonal check-sphere projection ``(N_modes, N_chk)``."""
        p = self.order_fmm
        u_wts = self._chk_wts
        y_t = self._y_chk_T  # (N_modes, N_chk), orthonormal on unit sphere

        if self.spec.family in ("laplace", "yukawa"):
            # On r = box_radius, reg_basis(box_radius * u) == Y_lm(u) identically!
            proj_r = np.ascontiguousarray(y_t * u_wts[None, :], dtype=np.float64)
            return proj_r, np.zeros_like(proj_r), 0

        # Helmholtz: exact Robin combination when k * box_radius >= 2.0
        kr = self.spec.param * box_radius
        use_rob = 1 if kr >= 2.0 else 0
        from scipy import special as sp

        inv_sc = np.empty(self.n_modes, dtype=np.complex128)
        df = 1.0
        pz = 1.0
        for ell in range(p + 1):
            if ell > 0:
                df *= 2 * ell + 1
                pz *= kr
            sc_l = max(pz / df, 1e-300)
            jl = float(sp.spherical_jn(ell, kr))
            if not use_rob:
                fac = complex(jl / sc_l, 0.0)
            else:
                jlp = float(sp.spherical_jn(ell, kr, derivative=True))
                fac = complex(jl / sc_l, jlp / sc_l)
            inv_sc[ell * ell : (ell + 1) * (ell + 1)] = 1.0 / fac
        proj_c = (inv_sc[:, None] * y_t) * u_wts[None, :]
        return (
            np.ascontiguousarray(proj_c.real, dtype=np.float64),
            np.ascontiguousarray(proj_c.imag, dtype=np.float64),
            use_rob,
        )

    def _eval_outgoing_basis_fast(
        self, pts: np.ndarray, radius: float
    ) -> np.ndarray:
        """Evaluate outgoing multipole basis at ``pts`` using compiled backend."""
        lib = _get_bbq_fast_lib() if self.use_compiled else None
        p = self.order_fmm
        n_pts = int(pts.shape[0])
        n_m = self.n_modes
        if lib is not None and not self.spec.is_complex:
            dx = np.ascontiguousarray(pts[:, 0], dtype=np.float64)
            dy = np.ascontiguousarray(pts[:, 1], dtype=np.float64)
            dz = np.ascontiguousarray(pts[:, 2], dtype=np.float64)
            out = np.empty((n_pts, n_m), dtype=np.float64)
            lib.bbq_eval_outgoing_pts_f64(
                n_pts,
                p,
                self.spec.kernel_code,
                float(self.spec.param),
                float(radius),
                _f64p(dx),
                _f64p(dy),
                _f64p(dz),
                _f64p(out),
            )
            return out
        if lib is not None and self.spec.family == "helmholtz":
            dx = np.ascontiguousarray(pts[:, 0], dtype=np.float64)
            dy = np.ascontiguousarray(pts[:, 1], dtype=np.float64)
            dz = np.ascontiguousarray(pts[:, 2], dtype=np.float64)
            out_r = np.empty((n_pts, n_m), dtype=np.float64)
            out_i = np.empty((n_pts, n_m), dtype=np.float64)
            lib.bbq_eval_outgoing_pts_c128(
                n_pts,
                p,
                float(self.spec.param),
                float(radius),
                _f64p(dx),
                _f64p(dy),
                _f64p(dz),
                _f64p(out_r),
                _f64p(out_i),
            )
            return out_r + 1j * out_i
        out_py, _ = eval_bbq_outgoing_and_grad(
            pts,
            radius,
            p,
            family=self.spec.family,
            param=self.spec.param,
        )
        return out_py

    def _eval_reg_basis_fast(self, pts: np.ndarray, radius: float) -> np.ndarray:
        """Evaluate regular local basis at ``pts`` using compiled backend."""
        lib = _get_bbq_fast_lib() if self.use_compiled else None
        p = self.order_fmm
        n_pts = int(pts.shape[0])
        n_m = self.n_modes
        if lib is not None:
            zero_c = np.zeros((1, 3), dtype=np.float64)
            rad_a = np.array([float(radius)], dtype=np.float64)
            px = np.ascontiguousarray(pts[:, 0], dtype=np.float64)
            py = np.ascontiguousarray(pts[:, 1], dtype=np.float64)
            pz = np.ascontiguousarray(pts[:, 2], dtype=np.float64)
            out = np.empty((1, n_pts, n_m), dtype=np.float64)
            lib.bbq_eval_reg_basis_balls_f64(
                1,
                n_pts,
                p,
                self.spec.kernel_code,
                float(self.spec.param),
                _f64p(zero_c),
                _f64p(rad_a),
                _f64p(px),
                _f64p(py),
                _f64p(pz),
                _f64p(out),
                1,
            )
            return out[0]
        reg_py, _ = eval_bbq_regular_basis(
            pts,
            radius,
            p,
            family=self.spec.family,
            param=self.spec.param,
        )
        return reg_py

    def _build_octant_transfer_matrices(
        self, *, child_side: float, child_rad: float, parent_rad: float
    ) -> tuple[np.ndarray, np.ndarray]:
        """Build the 8 exact octant M2M and L2L translation matrices."""
        n_m = self.n_modes
        u_pts = self._chk_dirs
        u_wts = self._chk_wts
        y_t = self._y_chk_T
        dt = np.complex128 if self.spec.is_complex else np.float64
        m2m = np.empty((8, n_m, n_m), dtype=dt)
        l2l = np.empty((8, n_m, n_m), dtype=dt)

        # M2M: evaluate child outgoing on parent outer check sphere r_out = 2.6 *
        # parent_rad
        r_out = 2.6 * parent_rad
        out_par = self._eval_outgoing_basis_fast(r_out * u_pts, parent_rad)
        # Diagonal norm on outer check sphere (never vanishes for
        # Laplace/Yukawa/Helmholtz!)
        out_par_diag = np.sum((y_t * u_wts[None, :]) * out_par.T, axis=1)
        m2m_proj = (y_t * u_wts[None, :]) / out_par_diag[:, None]

        # L2L: evaluate parent local on child check sphere r_in = child_rad
        proj_r, proj_i, use_rob = self._build_check_projection_matrix(child_rad)
        l2l_proj: Any = (proj_r + 1j * proj_i) if self.spec.is_complex else proj_r

        half_s = 0.5 * child_side
        for oct_id in range(8):
            sx = half_s if (oct_id & 4) else -half_s
            sy = half_s if (oct_id & 2) else -half_s
            sz = half_s if (oct_id & 1) else -half_s
            shift = np.array([sx, sy, sz], dtype=np.float64)

            # M2M: child center is at +shift relative to parent center
            chk_out = r_out * u_pts - shift[None, :]
            out_ch = self._eval_outgoing_basis_fast(chk_out, child_rad)
            m2m[oct_id] = (m2m_proj @ out_ch).astype(dt, copy=False)

            # L2L: child check point is at shift + child_rad * u relative to parent
            chk_in = shift[None, :] + child_rad * u_pts
            if self.spec.family == "helmholtz" and use_rob:
                eps = 1e-6 * child_rad
                rp = self._eval_reg_basis_fast(
                    shift[None, :] + (child_rad + eps) * u_pts, parent_rad
                )
                rm = self._eval_reg_basis_fast(
                    shift[None, :] + (child_rad - eps) * u_pts, parent_rad
                )
                rc = self._eval_reg_basis_fast(chk_in, parent_rad)
                reg_comb: Any = rc + (1j / self.spec.param) * (
                    (rp - rm) / (2.0 * eps)
                )
            else:
                reg_comb = self._eval_reg_basis_fast(chk_in, parent_rad)
            l2l[oct_id] = (l2l_proj @ reg_comb).astype(dt, copy=False)

        return m2m, l2l

    def _pack_m2l_groups(self, ld: dict[str, Any]) -> None:
        """Group level List-2 pairs by unique integer translation offset."""
        pairs: list[tuple[int, int]] = ld["m2l_pairs"]
        n_boxes = ld["n_boxes"]
        ijk = ld["ijk"]
        side = ld["side"]
        shift_map: dict[tuple[int, int, int], int] = {}
        shifts_list: list[tuple[float, float, float]] = []
        per_tgt: list[list[tuple[int, int]]] = [[] for _ in range(n_boxes)]
        for tgt_b, src_b in pairs:
            key = (
                int(ijk[tgt_b, 0] - ijk[src_b, 0]),
                int(ijk[tgt_b, 1] - ijk[src_b, 1]),
                int(ijk[tgt_b, 2] - ijk[src_b, 2]),
            )
            gid = shift_map.get(key)
            if gid is None:
                gid = len(shifts_list)
                shift_map[key] = gid
                shifts_list.append((key[0] * side, key[1] * side, key[2] * side))
            per_tgt[tgt_b].append((src_b, gid))

        tgt_ptr = np.zeros(n_boxes + 1, dtype=np.int32)
        pair_src: list[int] = []
        pair_grp: list[int] = []
        for b in range(n_boxes):
            for sb, g in per_tgt[b]:
                pair_src.append(sb)
                pair_grp.append(g)
            tgt_ptr[b + 1] = len(pair_src)

        ld["n_groups"] = len(shifts_list)
        ld["group_shifts"] = np.ascontiguousarray(
            shifts_list if shifts_list else np.zeros((0, 3), dtype=np.float64),
            dtype=np.float64,
        )
        ld["tgt_ptr"] = tgt_ptr
        ld["pair_src"] = np.ascontiguousarray(pair_src, dtype=np.int32)
        ld["pair_grp"] = np.ascontiguousarray(pair_grp, dtype=np.int32)

    def _precompute_m2l_mats(self, ld: dict[str, Any]) -> None:
        """Precompute compact ``(n_groups, n_modes, n_modes)`` M2L matrices."""
        lib = _get_bbq_fast_lib() if self.use_compiled else None
        if lib is None or ld["n_groups"] <= 0:
            return
        n_g = int(ld["n_groups"])
        n_m = self.n_modes
        if self.spec.family == "helmholtz":
            tr = np.empty((n_g, n_m, n_m), dtype=np.float64)
            ti = np.empty((n_g, n_m, n_m), dtype=np.float64)
            rc_m2l = lib.octree_m2l_build_mats_c128(
                n_g,
                self._n_chk,
                self.order_fmm,
                float(self.spec.param),
                float(ld["radius"]),
                int(ld["use_robin"]),
                _f64p(self._chk_dirs),
                _f64p(ld["group_shifts"]),
                _f64p(ld["proj_r"]),
                _f64p(ld["proj_i"]),
                _f64p(tr),
                _f64p(ti),
                self.n_threads,
            )
            if rc_m2l != 0:
                raise MemoryError("Native M2L matrix allocation failed")
            ld["t_mats_r"] = tr
            ld["t_mats_i"] = ti
            self.storage_floats += int(tr.size + ti.size)
        else:
            tr = np.empty((n_g, n_m, n_m), dtype=np.float64)
            rc_m2l = lib.octree_m2l_build_mats_f64(
                n_g,
                self._n_chk,
                self.order_fmm,
                self.spec.kernel_code,
                float(self.spec.param),
                float(ld["radius"]),
                _f64p(self._chk_dirs),
                _f64p(ld["group_shifts"]),
                _f64p(ld["proj_r"]),
                _f64p(tr),
                self.n_threads,
            )
            if rc_m2l != 0:
                raise MemoryError("Native M2L matrix allocation failed")
            ld["t_mats_r"] = tr
            ld["t_mats_i"] = None
            self.storage_floats += int(tr.size)

    def compute_leaf_locals(
        self,
        density: np.ndarray,
        *,
        n_threads: int = 0,
    ) -> tuple[np.ndarray, np.ndarray | None]:
        """Run compiled ``P2M -> M2M -> M2L -> L2L`` and return leaf locals.

        Returns ``(loc_re, loc_im)`` where ``loc_im`` is ``None`` for real
        Laplace/Yukawa operators with real density.
        """
        is_cplx = self.spec.is_complex or bool(np.iscomplexobj(density))
        if not self.enabled:
            zeros = np.zeros((1, self.n_modes), dtype=np.float64)
            return (zeros, np.zeros_like(zeros)) if is_cplx else (zeros, None)

        nt = self.n_threads if n_threads == 0 else int(n_threads)
        lib = _get_bbq_fast_lib() if self.use_compiled else None
        sw = density.reshape(self.surface.n_nodes) * self.surface.quad_weights
        leaf_ld = self._levels_data[-1]
        n_leaves = leaf_ld["n_boxes"]

        if not is_cplx:
            sw_r = np.ascontiguousarray(sw, dtype=np.float64)
            mult_by_lv: dict[int, np.ndarray] = {}
            mult_leaf = np.zeros((n_leaves, self.n_modes), dtype=np.float64)
            if lib is not None:
                lib.octree_p2m_sh_f64(
                    n_leaves,
                    self.surface.n_b,
                    self.order_fmm,
                    self.spec.kernel_code,
                    float(self.spec.param),
                    float(complex(self.spec.beta_dl).real),
                    float(complex(self.spec.gamma_sl).real),
                    _f64p(leaf_ld["centers"]),
                    float(leaf_ld["radius"]),
                    _i32p(self._leaf_panel_ptr),
                    _i32p(self._leaf_panels),
                    _f64p(self._sx),
                    _f64p(self._sy),
                    _f64p(self._sz),
                    _f64p(self._snx),
                    _f64p(self._sny),
                    _f64p(self._snz),
                    _f64p(sw_r),
                    _f64p(mult_leaf),
                    nt,
                )
            else:
                self._p2m_numpy_real(leaf_ld, sw_r, mult_leaf)
            mult_by_lv[self.level] = mult_leaf

            # Upward M2M pass
            for idx in range(len(self._levels_data) - 1, 0, -1):
                ld_c = self._levels_data[idx]
                ld_p = self._levels_data[idx - 1]
                mc = mult_by_lv[ld_c["level"]]
                mp = np.zeros((ld_p["n_boxes"], self.n_modes), dtype=np.float64)
                par_of = ld_c["parent_of"]
                oct_of = ld_c["octant_of"]
                m2m_ops = ld_c["m2m_ops"]
                for oct_id in range(8):
                    sel = np.flatnonzero(oct_of == oct_id)
                    if sel.size == 0:
                        continue
                    shifted = mc[sel] @ m2m_ops[oct_id].T
                    np.add.at(mp, par_of[sel], shifted)
                mult_by_lv[ld_p["level"]] = mp

            # M2L + downward L2L pass
            loc_cur = np.zeros(
                (self._levels_data[0]["n_boxes"], self.n_modes), dtype=np.float64
            )
            for idx, ld in enumerate(self._levels_data):
                if idx > 0:
                    loc_next = np.zeros(
                        (ld["n_boxes"], self.n_modes), dtype=np.float64
                    )
                    par_of = ld["parent_of"]
                    oct_of = ld["octant_of"]
                    l2l_ops = ld["l2l_ops"]
                    for oct_id in range(8):
                        sel = np.flatnonzero(oct_of == oct_id)
                        if sel.size == 0:
                            continue
                        loc_next[sel] = loc_cur[par_of[sel]] @ l2l_ops[oct_id].T
                    loc_cur = loc_next
                if ld["n_groups"] > 0:
                    mc = mult_by_lv[ld["level"]]
                    if lib is not None and ld.get("t_mats_r") is not None:
                        _loopty_octree_m2l_apply_mats_f64(
                            ld["n_boxes"],
                            self.n_modes,
                            _i32p(ld["tgt_ptr"]),
                            _i32p(ld["pair_src"]),
                            _i32p(ld["pair_grp"]),
                            _f64p(ld["t_mats_r"]),
                            _f64p(mc),
                            _f64p(loc_cur),
                            nt,
                        )
                    elif lib is not None:
                        rc_m2l = lib.octree_m2l_target_grouped_f64(
                            ld["n_boxes"],
                            ld["n_groups"],
                            self._n_chk,
                            self.order_fmm,
                            self.spec.kernel_code,
                            float(self.spec.param),
                            float(ld["radius"]),
                            _f64p(self._chk_dirs),
                            _f64p(ld["group_shifts"]),
                            _i32p(ld["tgt_ptr"]),
                            _i32p(ld["pair_src"]),
                            _i32p(ld["pair_grp"]),
                            _f64p(mc),
                            _f64p(ld["proj_r"]),
                            _f64p(loc_cur),
                            nt,
                        )
                        if rc_m2l != 0:
                            raise MemoryError("Native grouped M2L allocation failed")
                    else:
                        self._m2l_numpy(ld, mc, None, loc_cur, None)
            return loc_cur, None

        # Complex path (Helmholtz or complex CFIE / complex density)
        sw_c = np.ascontiguousarray(sw, dtype=np.complex128)
        sw_r = np.ascontiguousarray(sw_c.real, dtype=np.float64)
        sw_i = np.ascontiguousarray(sw_c.imag, dtype=np.float64)
        beta_c = complex(self.spec.beta_dl)
        gamma_c = complex(self.spec.gamma_sl)
        mult_r_lv: dict[int, np.ndarray] = {}
        mult_i_lv: dict[int, np.ndarray] = {}
        mr_leaf = np.zeros((n_leaves, self.n_modes), dtype=np.float64)
        mi_leaf = np.zeros((n_leaves, self.n_modes), dtype=np.float64)

        if lib is not None and self.spec.family == "helmholtz":
            lib.octree_p2m_sh_c128(
                n_leaves,
                self.surface.n_b,
                self.order_fmm,
                float(self.spec.param),
                float(beta_c.real),
                float(beta_c.imag),
                float(gamma_c.real),
                float(gamma_c.imag),
                _f64p(leaf_ld["centers"]),
                float(leaf_ld["radius"]),
                _i32p(self._leaf_panel_ptr),
                _i32p(self._leaf_panels),
                _f64p(self._sx),
                _f64p(self._sy),
                _f64p(self._sz),
                _f64p(self._snx),
                _f64p(self._sny),
                _f64p(self._snz),
                _f64p(sw_r),
                _f64p(sw_i),
                _f64p(mr_leaf),
                _f64p(mi_leaf),
                nt,
            )
        elif lib is not None:
            # Real kernel (Laplace/Yukawa) applied to complex density/coeffs
            # Split into real/imag P2M calls using real kernel
            b_r, b_i = float(beta_c.real), float(beta_c.imag)
            g_r, g_i = float(gamma_c.real), float(gamma_c.imag)
            # Re((b_r + i b_i)(w_r + i w_i)) = b_r w_r - b_i w_i, etc.
            if abs(b_r) > 0.0 or abs(g_r) > 0.0:
                tmp = np.zeros_like(mr_leaf)
                lib.octree_p2m_sh_f64(
                    n_leaves,
                    self.surface.n_b,
                    self.order_fmm,
                    self.spec.kernel_code,
                    float(self.spec.param),
                    b_r,
                    g_r,
                    _f64p(leaf_ld["centers"]),
                    float(leaf_ld["radius"]),
                    _i32p(self._leaf_panel_ptr),
                    _i32p(self._leaf_panels),
                    _f64p(self._sx),
                    _f64p(self._sy),
                    _f64p(self._sz),
                    _f64p(self._snx),
                    _f64p(self._sny),
                    _f64p(self._snz),
                    _f64p(sw_r),
                    _f64p(tmp),
                    nt,
                )
                mr_leaf += tmp
                lib.octree_p2m_sh_f64(
                    n_leaves,
                    self.surface.n_b,
                    self.order_fmm,
                    self.spec.kernel_code,
                    float(self.spec.param),
                    b_r,
                    g_r,
                    _f64p(leaf_ld["centers"]),
                    float(leaf_ld["radius"]),
                    _i32p(self._leaf_panel_ptr),
                    _i32p(self._leaf_panels),
                    _f64p(self._sx),
                    _f64p(self._sy),
                    _f64p(self._sz),
                    _f64p(self._snx),
                    _f64p(self._sny),
                    _f64p(self._snz),
                    _f64p(sw_i),
                    _f64p(tmp),
                    nt,
                )
                mi_leaf += tmp
            if abs(b_i) > 0.0 or abs(g_i) > 0.0:
                tmp = np.zeros_like(mr_leaf)
                lib.octree_p2m_sh_f64(
                    n_leaves,
                    self.surface.n_b,
                    self.order_fmm,
                    self.spec.kernel_code,
                    float(self.spec.param),
                    b_i,
                    g_i,
                    _f64p(leaf_ld["centers"]),
                    float(leaf_ld["radius"]),
                    _i32p(self._leaf_panel_ptr),
                    _i32p(self._leaf_panels),
                    _f64p(self._sx),
                    _f64p(self._sy),
                    _f64p(self._sz),
                    _f64p(self._snx),
                    _f64p(self._sny),
                    _f64p(self._snz),
                    _f64p(sw_i),
                    _f64p(tmp),
                    nt,
                )
                mr_leaf -= tmp
                lib.octree_p2m_sh_f64(
                    n_leaves,
                    self.surface.n_b,
                    self.order_fmm,
                    self.spec.kernel_code,
                    float(self.spec.param),
                    b_i,
                    g_i,
                    _f64p(leaf_ld["centers"]),
                    float(leaf_ld["radius"]),
                    _i32p(self._leaf_panel_ptr),
                    _i32p(self._leaf_panels),
                    _f64p(self._sx),
                    _f64p(self._sy),
                    _f64p(self._sz),
                    _f64p(self._snx),
                    _f64p(self._sny),
                    _f64p(self._snz),
                    _f64p(sw_r),
                    _f64p(tmp),
                    nt,
                )
                mi_leaf += tmp
        else:
            self._p2m_numpy_complex(leaf_ld, sw_c, mr_leaf, mi_leaf)

        mult_r_lv[self.level] = mr_leaf
        mult_i_lv[self.level] = mi_leaf

        # Upward M2M pass
        for idx in range(len(self._levels_data) - 1, 0, -1):
            ld_c = self._levels_data[idx]
            ld_p = self._levels_data[idx - 1]
            mc = mult_r_lv[ld_c["level"]] + 1j * mult_i_lv[ld_c["level"]]
            mp = np.zeros((ld_p["n_boxes"], self.n_modes), dtype=np.complex128)
            par_of = ld_c["parent_of"]
            oct_of = ld_c["octant_of"]
            m2m_ops = ld_c["m2m_ops"]
            for oct_id in range(8):
                sel = np.flatnonzero(oct_of == oct_id)
                if sel.size == 0:
                    continue
                shifted = mc[sel] @ m2m_ops[oct_id].T
                np.add.at(mp, par_of[sel], shifted)
            mult_r_lv[ld_p["level"]] = np.ascontiguousarray(
                mp.real, dtype=np.float64
            )
            mult_i_lv[ld_p["level"]] = np.ascontiguousarray(
                mp.imag, dtype=np.float64
            )

        # M2L + downward L2L pass
        loc_r = np.zeros(
            (self._levels_data[0]["n_boxes"], self.n_modes), dtype=np.float64
        )
        loc_i = np.zeros_like(loc_r)
        for idx, ld in enumerate(self._levels_data):
            if idx > 0:
                lc = loc_r + 1j * loc_i
                ln = np.zeros((ld["n_boxes"], self.n_modes), dtype=np.complex128)
                par_of = ld["parent_of"]
                oct_of = ld["octant_of"]
                l2l_ops = ld["l2l_ops"]
                for oct_id in range(8):
                    sel = np.flatnonzero(oct_of == oct_id)
                    if sel.size == 0:
                        continue
                    ln[sel] = lc[par_of[sel]] @ l2l_ops[oct_id].T
                loc_r = np.ascontiguousarray(ln.real, dtype=np.float64)
                loc_i = np.ascontiguousarray(ln.imag, dtype=np.float64)
            if ld["n_groups"] > 0:
                mr = mult_r_lv[ld["level"]]
                mi = mult_i_lv[ld["level"]]
                if (
                    lib is not None
                    and self.spec.family == "helmholtz"
                    and ld.get("t_mats_r") is not None
                    and ld.get("t_mats_i") is not None
                ):
                    _loopty_octree_m2l_apply_mats_c128(
                        ld["n_boxes"],
                        self.n_modes,
                        _i32p(ld["tgt_ptr"]),
                        _i32p(ld["pair_src"]),
                        _i32p(ld["pair_grp"]),
                        _f64p(ld["t_mats_r"]),
                        _f64p(ld["t_mats_i"]),
                        _f64p(mr),
                        _f64p(mi),
                        _f64p(loc_r),
                        _f64p(loc_i),
                        nt,
                    )
                elif lib is not None and self.spec.family == "helmholtz":
                    rc_m2l = lib.octree_m2l_target_grouped_c128(
                        ld["n_boxes"],
                        ld["n_groups"],
                        self._n_chk,
                        self.order_fmm,
                        float(self.spec.param),
                        float(ld["radius"]),
                        int(ld["use_robin"]),
                        _f64p(self._chk_dirs),
                        _f64p(ld["group_shifts"]),
                        _i32p(ld["tgt_ptr"]),
                        _i32p(ld["pair_src"]),
                        _i32p(ld["pair_grp"]),
                        _f64p(mr),
                        _f64p(mi),
                        _f64p(ld["proj_r"]),
                        _f64p(ld["proj_i"]),
                        _f64p(loc_r),
                        _f64p(loc_i),
                        nt,
                    )
                    if rc_m2l != 0:
                        raise MemoryError("Native complex M2L allocation failed")
                elif lib is not None:
                    rc_r = lib.octree_m2l_target_grouped_f64(
                        ld["n_boxes"],
                        ld["n_groups"],
                        self._n_chk,
                        self.order_fmm,
                        self.spec.kernel_code,
                        float(self.spec.param),
                        float(ld["radius"]),
                        _f64p(self._chk_dirs),
                        _f64p(ld["group_shifts"]),
                        _i32p(ld["tgt_ptr"]),
                        _i32p(ld["pair_src"]),
                        _i32p(ld["pair_grp"]),
                        _f64p(mr),
                        _f64p(ld["proj_r"]),
                        _f64p(loc_r),
                        nt,
                    )
                    rc_i = lib.octree_m2l_target_grouped_f64(
                        ld["n_boxes"],
                        ld["n_groups"],
                        self._n_chk,
                        self.order_fmm,
                        self.spec.kernel_code,
                        float(self.spec.param),
                        float(ld["radius"]),
                        _f64p(self._chk_dirs),
                        _f64p(ld["group_shifts"]),
                        _i32p(ld["tgt_ptr"]),
                        _i32p(ld["pair_src"]),
                        _i32p(ld["pair_grp"]),
                        _f64p(mi),
                        _f64p(ld["proj_r"]),
                        _f64p(loc_i),
                        nt,
                    )
                    if rc_r != 0 or rc_i != 0:
                        raise MemoryError("Native grouped M2L allocation failed")
                else:
                    self._m2l_numpy(ld, mr, mi, loc_r, loc_i)
        return loc_r, loc_i

    def _p2m_numpy_real(
        self, leaf_ld: dict[str, Any], sw: np.ndarray, out: np.ndarray
    ) -> None:
        """Pure-NumPy fallback for real octree P2M."""
        b_dl = float(complex(self.spec.beta_dl).real)
        g_sl = float(complex(self.spec.gamma_sl).real)
        rad = float(leaf_ld["radius"])
        sw_p = sw.reshape(self.surface.n_panels, self.surface.n_b)
        for b in range(leaf_ld["n_boxes"]):
            ps, pe = int(self._leaf_panel_ptr[b]), int(self._leaf_panel_ptr[b + 1])
            if ps >= pe:
                continue
            pids = self._leaf_panels[ps:pe]
            pts = (
                self.surface.panel_nodes[pids].reshape(-1, 3) - leaf_ld["centers"][b]
            )
            nrm = self.surface.panel_normals[pids].reshape(-1, 3)
            w = sw_p[pids].reshape(-1)
            val, grad = eval_bbq_regular_basis(
                pts,
                rad,
                self.order_fmm,
                family=self.spec.family,
                param=self.spec.param,
            )
            acc = np.zeros(self.n_modes, dtype=np.float64)
            if abs(g_sl) > 0.0:
                acc += g_sl * (val.T @ w)
            if abs(b_dl) > 0.0:
                if grad is None:
                    eps = 1e-6 * rad
                    dn = np.zeros_like(val)
                    for ax in range(3):
                        sh = np.zeros_like(pts)
                        sh[:, ax] = eps
                        vp, _ = eval_bbq_regular_basis(
                            pts + sh,
                            rad,
                            self.order_fmm,
                            family=self.spec.family,
                            param=self.spec.param,
                        )
                        vm, _ = eval_bbq_regular_basis(
                            pts - sh,
                            rad,
                            self.order_fmm,
                            family=self.spec.family,
                            param=self.spec.param,
                        )
                        dn += nrm[:, ax : ax + 1] * ((vp - vm) / (2.0 * eps))
                else:
                    dn = np.sum(grad * nrm[:, None, :], axis=-1)
                acc += b_dl * (dn.T @ w)
            out[b] = acc

    def _p2m_numpy_complex(
        self,
        leaf_ld: dict[str, Any],
        sw_c: np.ndarray,
        out_r: np.ndarray,
        out_i: np.ndarray,
    ) -> None:
        """Pure-NumPy fallback for complex octree P2M."""
        b_dl = complex(self.spec.beta_dl)
        g_sl = complex(self.spec.gamma_sl)
        rad = float(leaf_ld["radius"])
        sw_p = sw_c.reshape(self.surface.n_panels, self.surface.n_b)
        for b in range(leaf_ld["n_boxes"]):
            ps, pe = int(self._leaf_panel_ptr[b]), int(self._leaf_panel_ptr[b + 1])
            if ps >= pe:
                continue
            pids = self._leaf_panels[ps:pe]
            pts = (
                self.surface.panel_nodes[pids].reshape(-1, 3) - leaf_ld["centers"][b]
            )
            nrm = self.surface.panel_normals[pids].reshape(-1, 3)
            w = sw_p[pids].reshape(-1)
            val, grad = eval_bbq_regular_basis(
                pts,
                rad,
                self.order_fmm,
                family=self.spec.family,
                param=self.spec.param,
            )
            acc = np.zeros(self.n_modes, dtype=np.complex128)
            if abs(g_sl) > 0.0:
                acc += g_sl * (val.T @ w)
            if abs(b_dl) > 0.0:
                if grad is None:
                    eps = 1e-6 * rad
                    dn = np.zeros_like(val)
                    for ax in range(3):
                        sh = np.zeros_like(pts)
                        sh[:, ax] = eps
                        vp, _ = eval_bbq_regular_basis(
                            pts + sh,
                            rad,
                            self.order_fmm,
                            family=self.spec.family,
                            param=self.spec.param,
                        )
                        vm, _ = eval_bbq_regular_basis(
                            pts - sh,
                            rad,
                            self.order_fmm,
                            family=self.spec.family,
                            param=self.spec.param,
                        )
                        dn += nrm[:, ax : ax + 1] * ((vp - vm) / (2.0 * eps))
                else:
                    dn = np.sum(grad * nrm[:, None, :], axis=-1)
                acc += b_dl * (dn.T @ w)
            out_r[b] = acc.real
            out_i[b] = acc.imag

    def _m2l_numpy(
        self,
        ld: dict[str, Any],
        mr: np.ndarray,
        mi: np.ndarray | None,
        loc_r: np.ndarray,
        loc_i: np.ndarray | None,
    ) -> None:
        """Pure-NumPy fallback for grouped spherical-harmonic M2L."""
        rad = float(ld["radius"])
        use_rob = bool(ld["use_robin"])
        is_c = mi is not None and loc_i is not None
        mc: Any = (mr + 1j * mi) if (mi is not None and loc_i is not None) else mr
        proj: Any = (ld["proj_r"] + 1j * ld["proj_i"]) if is_c else ld["proj_r"]
        phi_list: list[np.ndarray] = []
        for g in range(ld["n_groups"]):
            pts = ld["group_shifts"][g][None, :] + rad * self._chk_dirs
            ov, og = eval_bbq_outgoing_and_grad(
                pts,
                rad,
                self.order_fmm,
                family=self.spec.family,
                param=self.spec.param,
            )
            if use_rob:
                dn = np.sum(og * self._chk_dirs[:, None, :], axis=-1)
                phi_list.append(ov + (1j / self.spec.param) * dn)
            else:
                phi_list.append(ov)
        for b in range(ld["n_boxes"]):
            ps, pe = int(ld["tgt_ptr"][b]), int(ld["tgt_ptr"][b + 1])
            if ps >= pe:
                continue
            v_chk = np.zeros(
                self._n_chk, dtype=np.complex128 if is_c else np.float64
            )
            for k in range(ps, pe):
                v_chk += (
                    phi_list[int(ld["pair_grp"][k])] @ mc[int(ld["pair_src"][k])]
                )
            res = proj @ v_chk
            if is_c and loc_i is not None:
                loc_r[b] += res.real
                loc_i[b] += res.imag
            else:
                loc_r[b] += np.real(res)

    def translate_leaf_locals_to_balls(
        self,
        leaf_loc_r: np.ndarray,
        leaf_loc_i: np.ndarray | None,
        *,
        ball_to_box: np.ndarray,
        ball_centers: np.ndarray,
        ball_radii: np.ndarray,
        order_ball: int,
        ball_loc_r: np.ndarray,
        ball_loc_i: np.ndarray | None,
        n_threads: int = 0,
    ) -> None:
        """Translate leaf-box local expansions directly into BBQ ball locals."""
        if not self.enabled:
            return
        nt = self.n_threads if n_threads == 0 else int(n_threads)
        lib = _get_bbq_fast_lib() if self.use_compiled else None
        n_balls = int(ball_centers.shape[0])
        y_ball_t = self._y_chk_T[: (order_ball + 1) * (order_ball + 1)]
        y_ball_t = np.ascontiguousarray(y_ball_t, dtype=np.float64)

        if leaf_loc_i is None or ball_loc_i is None:
            if lib is not None:
                lib.octree_l2l_to_ball_f64(
                    n_balls,
                    self._n_chk,
                    self.order_fmm,
                    order_ball,
                    self.spec.kernel_code,
                    float(self.spec.param),
                    float(self.leaf_radius),
                    _i32p(ball_to_box),
                    _f64p(self.leaf_centers),
                    _f64p(ball_centers),
                    _f64p(ball_radii),
                    _f64p(self._chk_dirs),
                    _f64p(self._chk_wts),
                    _f64p(y_ball_t),
                    _f64p(leaf_loc_r),
                    _f64p(ball_loc_r),
                    nt,
                )
            else:
                for b in range(n_balls):
                    box = int(ball_to_box[b])
                    pts = (
                        ball_centers[b][None, :]
                        + ball_radii[b] * self._chk_dirs
                        - self.leaf_centers[box][None, :]
                    )
                    rv, _ = eval_bbq_regular_basis(
                        pts,
                        self.leaf_radius,
                        self.order_fmm,
                        family=self.spec.family,
                        param=self.spec.param,
                    )
                    v_chk = rv @ leaf_loc_r[box]
                    ball_loc_r[b] += y_ball_t @ (self._chk_wts * v_chk)
            return

        if lib is not None and self.spec.family == "helmholtz":
            lib.octree_l2l_to_ball_c128(
                n_balls,
                self._n_chk,
                self.order_fmm,
                order_ball,
                float(self.spec.param),
                float(self.leaf_radius),
                _i32p(ball_to_box),
                _f64p(self.leaf_centers),
                _f64p(ball_centers),
                _f64p(ball_radii),
                _f64p(self._chk_dirs),
                _f64p(self._chk_wts),
                _f64p(y_ball_t),
                _f64p(leaf_loc_r),
                _f64p(leaf_loc_i),
                _f64p(ball_loc_r),
                _f64p(ball_loc_i),
                nt,
            )
        elif lib is not None:
            lib.octree_l2l_to_ball_f64(
                n_balls,
                self._n_chk,
                self.order_fmm,
                order_ball,
                self.spec.kernel_code,
                float(self.spec.param),
                float(self.leaf_radius),
                _i32p(ball_to_box),
                _f64p(self.leaf_centers),
                _f64p(ball_centers),
                _f64p(ball_radii),
                _f64p(self._chk_dirs),
                _f64p(self._chk_wts),
                _f64p(y_ball_t),
                _f64p(leaf_loc_r),
                _f64p(ball_loc_r),
                nt,
            )
            lib.octree_l2l_to_ball_f64(
                n_balls,
                self._n_chk,
                self.order_fmm,
                order_ball,
                self.spec.kernel_code,
                float(self.spec.param),
                float(self.leaf_radius),
                _i32p(ball_to_box),
                _f64p(self.leaf_centers),
                _f64p(ball_centers),
                _f64p(ball_radii),
                _f64p(self._chk_dirs),
                _f64p(self._chk_wts),
                _f64p(y_ball_t),
                _f64p(leaf_loc_i),
                _f64p(ball_loc_i),
                nt,
            )
        else:
            from scipy import special as sp

            for b in range(n_balls):
                box = int(ball_to_box[b])
                pts = (
                    ball_centers[b][None, :]
                    + ball_radii[b] * self._chk_dirs
                    - self.leaf_centers[box][None, :]
                )
                rv, _ = eval_bbq_regular_basis(
                    pts,
                    self.leaf_radius,
                    self.order_fmm,
                    family=self.spec.family,
                    param=self.spec.param,
                )
                v_chk = rv @ (leaf_loc_r[box] + 1j * leaf_loc_i[box])
                proj_v = y_ball_t @ (self._chk_wts * v_chk)
                if self.spec.family == "helmholtz":
                    kr = self.spec.param * ball_radii[b]
                    df, pz = 1.0, 1.0
                    for ell in range(order_ball + 1):
                        if ell > 0:
                            df *= 2 * ell + 1
                            pz *= kr
                        sc_b = max(pz / df, 1e-300)
                        jl = float(sp.spherical_jn(ell, kr))
                        proj_v[ell * ell : (ell + 1) * (ell + 1)] /= jl / sc_b
                ball_loc_r[b] += proj_v.real
                ball_loc_i[b] += proj_v.imag

    def evaluate_leaf_locals_at_nodes(
        self,
        leaf_loc_r: np.ndarray,
        leaf_loc_i: np.ndarray | None,
        out_r: np.ndarray,
        out_i: np.ndarray | None,
        *,
        n_threads: int = 0,
    ) -> None:
        """Evaluate leaf-box local expansions directly at all surface nodes."""
        if not self.enabled:
            return
        nt = self.n_threads if n_threads == 0 else int(n_threads)
        lib = _get_bbq_fast_lib() if self.use_compiled else None
        n_pts = self.surface.n_nodes
        if leaf_loc_i is None or out_i is None:
            if lib is not None:
                lib.octree_leaf_l2p_pts_f64(
                    n_pts,
                    self.order_fmm,
                    self.spec.kernel_code,
                    float(self.spec.param),
                    float(self.leaf_radius),
                    _i32p(self.pt_to_leaf),
                    _f64p(self.leaf_centers),
                    _f64p(self._sx),
                    _f64p(self._sy),
                    _f64p(self._sz),
                    _f64p(leaf_loc_r),
                    _f64p(out_r),
                    nt,
                )
            else:
                for b in range(self.n_leaves):
                    sel = np.flatnonzero(self.pt_to_leaf == b)
                    if sel.size == 0:
                        continue
                    pts = self.surface.nodes[sel] - self.leaf_centers[b][None, :]
                    rv, _ = eval_bbq_regular_basis(
                        pts,
                        self.leaf_radius,
                        self.order_fmm,
                        family=self.spec.family,
                        param=self.spec.param,
                    )
                    out_r[sel] += rv @ leaf_loc_r[b]
            return

        if lib is not None and self.spec.family == "helmholtz":
            lib.octree_leaf_l2p_pts_c128(
                n_pts,
                self.order_fmm,
                float(self.spec.param),
                float(self.leaf_radius),
                _i32p(self.pt_to_leaf),
                _f64p(self.leaf_centers),
                _f64p(self._sx),
                _f64p(self._sy),
                _f64p(self._sz),
                _f64p(leaf_loc_r),
                _f64p(leaf_loc_i),
                _f64p(out_r),
                _f64p(out_i),
                nt,
            )
        elif lib is not None:
            lib.octree_leaf_l2p_pts_f64(
                n_pts,
                self.order_fmm,
                self.spec.kernel_code,
                float(self.spec.param),
                float(self.leaf_radius),
                _i32p(self.pt_to_leaf),
                _f64p(self.leaf_centers),
                _f64p(self._sx),
                _f64p(self._sy),
                _f64p(self._sz),
                _f64p(leaf_loc_r),
                _f64p(out_r),
                nt,
            )
            lib.octree_leaf_l2p_pts_f64(
                n_pts,
                self.order_fmm,
                self.spec.kernel_code,
                float(self.spec.param),
                float(self.leaf_radius),
                _i32p(self.pt_to_leaf),
                _f64p(self.leaf_centers),
                _f64p(self._sx),
                _f64p(self._sy),
                _f64p(self._sz),
                _f64p(leaf_loc_i),
                _f64p(out_i),
                nt,
            )
        else:
            for b in range(self.n_leaves):
                sel = np.flatnonzero(self.pt_to_leaf == b)
                if sel.size == 0:
                    continue
                pts = self.surface.nodes[sel] - self.leaf_centers[b][None, :]
                rv, _ = eval_bbq_regular_basis(
                    pts,
                    self.leaf_radius,
                    self.order_fmm,
                    family=self.spec.family,
                    param=self.spec.param,
                )
                res = rv @ (leaf_loc_r[b] + 1j * leaf_loc_i[b])
                out_r[sel] += res.real
                out_i[sel] += res.imag


# ---------------------------------------------------------------------------
# 4. Optimization 1: GIGAQBX-Style Ball-Expansion-to-Local BBQ (Ball + RKE)
# ---------------------------------------------------------------------------


class BallLocalExpansionBBQ:
    """GIGAQBX-style Ball-Expansion-to-Local BBQ (Ball + RKE) evaluator.

    Single-evaluation accelerator that replaces the ``O(M_b * N_near_src)``
    per-target smooth kernel summation with a compact spherical-harmonic /
    spherical-Bessel local PDE expansion inside each surface patch ball:

    1. **Far-field octree M2L/L2L into BBQ balls**: Translates well-separated
       octree boxes directly into each ball's local expansion ``L_b``.
    2. **Near smooth P2L into BBQ balls**: Accumulates all well-separated
       List-1 non-self panels directly into ``L_b`` once per ball center.
    3. **Fused compiled L2P**: Evaluates all ``M_b`` targets in each ball via
       one small real-basis matrix-vector product ``E_b @ L_b``.
    4. **Matrix-free compiled BBQ (Ball + RKE) singular quadrature**: Applies
       self-patch polar-sinh RKE and close touching-panel sinh-graded RKE
       directly to the density vector without assembling dense blocks.
    """

    def __init__(
        self,
        surface: IntrinsicPatchSurface,
        spec: FastBBQOperatorSpec,
        *,
        tol: float = 1e-9,
        ball_order: int | None = None,
        p2l_ratio_cutoff: float | None = None,
        n_threads: int = 0,
        use_compiled: bool = True,
    ) -> None:
        t_setup0 = time.perf_counter()
        self.surface = surface
        self.spec = spec
        self.tol = float(tol)
        self.n_threads = int(n_threads)
        self.ball_order = (
            _select_ball_order(tol) if ball_order is None else int(ball_order)
        )
        self.use_compiled = _can_use_compiled(
            surface, self.ball_order, bool(use_compiled)
        )
        self.n_modes = (self.ball_order + 1) * (self.ball_order + 1)
        self.p2l_ratio_cutoff = (
            (0.35 if tol <= 5e-9 else 0.42)
            if p2l_ratio_cutoff is None
            else float(p2l_ratio_cutoff)
        )

        n_p = surface.n_panels
        q = surface.quad_order
        n_b = surface.n_b
        self.n_balls = n_p

        # 1. Compiled 3D Octree FMM far-field engine
        self._octree = _CompiledOctreeFarField(
            surface,
            spec,
            tol=tol,
            order_fmm=self.ball_order,
            n_threads=self.n_threads,
            use_compiled=self.use_compiled,
        )

        # 2. Quadrature parameters & cached geometry-independent self polar-sinh
        # table
        (
            self._n_rad,
            self._n_ang,
            self._psi_pw,
            self._n_sinh,
            self._sinh_pw,
            self._d_sinh_cut,
            self._d_mid_cut,
        ) = _select_quadrature_params(surface, tol)
        self._self_table = _build_self_polar_sinh_table(
            q, self._n_rad, self._n_ang, self._psi_pw
        )
        self._bary_w = _barycentric_weights_1d(surface.gl_x)
        gl_n, gw_n = leggauss(self._n_sinh)
        self._gl_n = np.ascontiguousarray(gl_n, dtype=np.float64)
        self._gw_n = np.ascontiguousarray(gw_n, dtype=np.float64)

        # 3. Moderate upsampling table for intermediate close rows
        self._q_mid = q + (6 if tol <= 5e-8 else 4)
        self._m_mid = self._q_mid * self._q_mid
        (
            self._mid_l1d,
            mid_nodes,
            mid_nrms,
            mid_wts,
        ) = _build_panel_upsampling_geometry(surface, self._q_mid)
        self._mid_x = np.ascontiguousarray(
            mid_nodes[:, :, 0].ravel(), dtype=np.float64
        )
        self._mid_y = np.ascontiguousarray(
            mid_nodes[:, :, 1].ravel(), dtype=np.float64
        )
        self._mid_z = np.ascontiguousarray(
            mid_nodes[:, :, 2].ravel(), dtype=np.float64
        )
        self._mid_nx = np.ascontiguousarray(
            mid_nrms[:, :, 0].ravel(), dtype=np.float64
        )
        self._mid_ny = np.ascontiguousarray(
            mid_nrms[:, :, 1].ravel(), dtype=np.float64
        )
        self._mid_nz = np.ascontiguousarray(
            mid_nrms[:, :, 2].ravel(), dtype=np.float64
        )
        self._mid_weights = np.ascontiguousarray(mid_wts, dtype=np.float64)

        # 4. Precompute real L2P regular basis matrices E_b (n_p, n_b, n_modes)
        #    and leaf-box L2P matrices E_leaf (n_p, n_b, n_modes) for O(1) far L2P!
        self._ball_centers = np.ascontiguousarray(
            surface.panel_centers, dtype=np.float64
        )
        self._ball_radii = np.ascontiguousarray(
            np.maximum(surface.panel_radii, 1e-12), dtype=np.float64
        )
        self._reg_mats = np.empty((n_p, n_b, self.n_modes), dtype=np.float64)
        self._leaf_reg_mats = np.empty((n_p, n_b, self.n_modes), dtype=np.float64)
        leaf_c_per_panel = np.ascontiguousarray(
            self._octree.leaf_centers[self._octree.panel_to_leaf], dtype=np.float64
        )
        leaf_r_per_panel = np.full(
            n_p, float(self._octree.leaf_radius), dtype=np.float64
        )
        lib = _get_bbq_fast_lib() if self.use_compiled else None
        if lib is not None:
            lib.bbq_eval_reg_basis_balls_f64(
                n_p,
                n_b,
                self.ball_order,
                spec.kernel_code,
                float(spec.param),
                _f64p(self._ball_centers),
                _f64p(self._ball_radii),
                _f64p(self._octree._sx),
                _f64p(self._octree._sy),
                _f64p(self._octree._sz),
                _f64p(self._reg_mats),
                self.n_threads,
            )
            if self._octree.enabled:
                lib.bbq_eval_reg_basis_balls_f64(
                    n_p,
                    n_b,
                    self.ball_order,
                    spec.kernel_code,
                    float(spec.param),
                    _f64p(leaf_c_per_panel),
                    _f64p(leaf_r_per_panel),
                    _f64p(self._octree._sx),
                    _f64p(self._octree._sy),
                    _f64p(self._octree._sz),
                    _f64p(self._leaf_reg_mats),
                    self.n_threads,
                )
        else:
            for b in range(n_p):
                rv, _ = eval_bbq_regular_basis(
                    surface.panel_nodes[b] - self._ball_centers[b][None, :],
                    float(self._ball_radii[b]),
                    self.ball_order,
                    family=spec.family,
                    param=spec.param,
                )
                self._reg_mats[b] = rv
                if self._octree.enabled:
                    lrv, _ = eval_bbq_regular_basis(
                        surface.panel_nodes[b] - leaf_c_per_panel[b][None, :],
                        float(leaf_r_per_panel[b]),
                        self.ball_order,
                        family=spec.family,
                        param=spec.param,
                    )
                    self._leaf_reg_mats[b] = lrv

        # 5. Partition List-1 near panels using compiled C99+OpenMP closest-point!
        p2l_ptr = np.zeros(n_p + 1, dtype=np.int32)
        p2l_src: list[int] = []
        close_pairs_tgt: list[int] = []
        close_pairs_src: list[int] = []
        sm_direct_pairs: list[tuple[int, int]] = []

        p_radii = surface.panel_radii
        p_widths = surface.panel_widths
        p_centers = surface.panel_centers
        aniso_scale = max(1.0, min(surface.metric_anisotropy, 3.5))
        near_filter_mult = 0.65 * self._d_mid_cut * aniso_scale

        for i in range(n_p):
            ci = self._ball_centers[i]
            ri = float(self._ball_radii[i])
            touch_i = set(surface.touching_neighbors[i])
            near_i = self._octree.near_panels[i]
            if near_i:
                near_arr = np.asarray(near_i, dtype=np.int32)
                c_dists = np.linalg.norm(
                    p_centers[near_arr] - p_centers[i][None, :], axis=-1
                )
            else:
                c_dists = np.empty(0, dtype=np.float64)
            for idx_n, j in enumerate(near_i):
                c_dist = float(c_dists[idx_n])
                lb_min = c_dist - float(p_radii[j])
                if lb_min > 0.0 and (ri / lb_min) <= self.p2l_ratio_cutoff:
                    p2l_src.append(j)
                    continue
                pts_j = surface.panel_nodes[j]
                d_min = float(np.min(np.linalg.norm(pts_j - ci[None, :], axis=-1)))
                if d_min > 0.0 and (ri / d_min) <= self.p2l_ratio_cutoff:
                    p2l_src.append(j)
                    continue

                hj = float(p_widths[j])
                gap_lb = c_dist - ri - float(p_radii[j])
                if (j not in touch_i) and gap_lb > near_filter_mult * hj:
                    sm_direct_pairs.append((i, j))
                else:
                    close_pairs_tgt.append(i)
                    close_pairs_src.append(j)
            p2l_ptr[i + 1] = len(p2l_src)

        n_cp = len(close_pairs_tgt)
        cp_tgt_arr = np.ascontiguousarray(close_pairs_tgt, dtype=np.int32)
        cp_src_arr = np.ascontiguousarray(close_pairs_src, dtype=np.int32)
        cp_u0 = np.empty((n_cp, n_b), dtype=np.float64)
        cp_v0 = np.empty((n_cp, n_b), dtype=np.float64)
        cp_dist = np.empty((n_cp, n_b), dtype=np.float64)
        cp_del = np.empty((n_cp, n_b), dtype=np.float64)
        if n_cp > 0:
            if lib is not None:
                lib.bbq_closest_point_pairs_c(
                    n_cp,
                    q,
                    8,
                    _f64p(surface.gl_x),
                    _f64p(self._bary_w),
                    _i32p(cp_tgt_arr),
                    _i32p(cp_src_arr),
                    _f64p(surface.panel_nodes),
                    _f64p(cp_u0),
                    _f64p(cp_v0),
                    _f64p(cp_dist),
                    _f64p(cp_del),
                    self.n_threads,
                )
            else:
                for idx_p in range(n_cp):
                    u_s, v_s, ds, dl = closest_point_on_patch_batch(
                        surface.panel_nodes[close_pairs_tgt[idx_p]],
                        surface.panel_nodes[close_pairs_src[idx_p]],
                        surface.gl_x,
                        n_iter=8,
                    )
                    cp_u0[idx_p] = u_s
                    cp_v0[idx_p] = v_s
                    cp_dist[idx_p] = ds
                    cp_del[idx_p] = dl

        # Vectorized CSR packing of sinh / mid / smooth row tasks (zero Python row
        # loops)
        if sm_direct_pairs:
            sm_d_arr = np.asarray(sm_direct_pairs, dtype=np.int32)
            sm_d_i = np.repeat(sm_d_arr[:, 0], n_b)
            sm_d_j = np.repeat(sm_d_arr[:, 1], n_b)
            sm_d_a = np.tile(np.arange(n_b, dtype=np.int32), len(sm_direct_pairs))
        else:
            sm_d_i = np.empty(0, dtype=np.int32)
            sm_d_j = np.empty(0, dtype=np.int32)
            sm_d_a = np.empty(0, dtype=np.int32)

        if n_cp > 0:
            pair_i_grid = np.broadcast_to(cp_tgt_arr[:, None], (n_cp, n_b))
            pair_j_grid = np.broadcast_to(cp_src_arr[:, None], (n_cp, n_b))
            node_a_grid = np.broadcast_to(
                np.arange(n_b, dtype=np.int32)[None, :], (n_cp, n_b)
            )
            mask_sm = cp_del >= self._d_mid_cut
            mask_mid = (~mask_sm) & (cp_del >= self._d_sinh_cut)
            mask_sh = cp_del < self._d_sinh_cut

            sm_all_i = np.concatenate([sm_d_i, pair_i_grid[mask_sm]])
            sm_all_j = np.concatenate([sm_d_j, pair_j_grid[mask_sm]])
            sm_all_a = np.concatenate([sm_d_a, node_a_grid[mask_sm]])

            mid_all_i = pair_i_grid[mask_mid]
            mid_all_j = pair_j_grid[mask_mid]
            mid_all_a = node_a_grid[mask_mid]

            sh_all_i = pair_i_grid[mask_sh]
            sh_all_j = pair_j_grid[mask_sh]
            sh_all_a = node_a_grid[mask_sh]
            sh_all_u = cp_u0[mask_sh]
            sh_all_v = cp_v0[mask_sh]
            sh_all_d = np.maximum(cp_del[mask_sh], 1e-6)
        else:
            sm_all_i, sm_all_j, sm_all_a = sm_d_i, sm_d_j, sm_d_a
            mid_all_i = mid_all_j = mid_all_a = np.empty(0, dtype=np.int32)
            sh_all_i = sh_all_j = sh_all_a = np.empty(0, dtype=np.int32)
            sh_all_u = sh_all_v = sh_all_d = np.empty(0, dtype=np.float64)

        def _pack_csr_rows(
            i_arr: np.ndarray, *payloads: np.ndarray
        ) -> tuple[np.ndarray, list[np.ndarray]]:
            ptr = np.zeros(n_p + 1, dtype=np.int32)
            if i_arr.size == 0:
                return ptr, [np.ascontiguousarray(p) for p in payloads]
            ord_idx = np.argsort(i_arr, kind="stable")
            cnts = np.bincount(i_arr, minlength=n_p).astype(np.int32)
            np.cumsum(cnts, out=ptr[1:])
            return ptr, [np.ascontiguousarray(p[ord_idx]) for p in payloads]

        self._p2l_ptr = p2l_ptr
        self._p2l_src = np.ascontiguousarray(p2l_src, dtype=np.int32)
        self._sinh_ptr, sh_packed = _pack_csr_rows(
            sh_all_i, sh_all_a, sh_all_j, sh_all_u, sh_all_v, sh_all_d
        )
        (
            self._sinh_tgt_loc,
            self._sinh_src_pan,
            self._sinh_u0,
            self._sinh_v0,
            self._sinh_del,
        ) = sh_packed
        self._mid_ptr, mid_packed = _pack_csr_rows(mid_all_i, mid_all_a, mid_all_j)
        self._mid_tgt_loc, self._mid_src_pan = mid_packed
        self._sm_ptr, sm_packed = _pack_csr_rows(sm_all_i, sm_all_a, sm_all_j)
        self._sm_tgt_loc, self._sm_src_pan = sm_packed

        self.storage_floats = int(
            self._reg_mats.size
            + (self._leaf_reg_mats.size if self._octree.enabled else 0)
            + self._octree.storage_floats
            + self._mid_weights.size * 7
        )
        self.setup_ms = (time.perf_counter() - t_setup0) * 1e3
        self.last_stats: FastBBQApplyStats | None = None

    def _upsample_density_mid(self, dens_pan: np.ndarray) -> np.ndarray:
        """Separably upsample patch density to ``q_mid x q_mid`` via BLAS."""
        n_p = self.surface.n_panels
        q = self.surface.quad_order
        grid = dens_pan.reshape(n_p, q, q)
        tmp = np.matmul(self._mid_l1d[None, :, :], grid)
        out = np.matmul(tmp, self._mid_l1d.T[None, :, :])
        return out.reshape(n_p, self._m_mid) * self._mid_weights

    def apply(
        self,
        density: np.ndarray,
        *,
        n_threads: int | None = None,
    ) -> np.ndarray:
        """Apply ``alpha*I + beta*D + gamma*S`` via Ball-Expansion-to-Local BBQ."""
        t_all0 = time.perf_counter()
        nt = self.n_threads if n_threads is None else int(n_threads)
        surf = self.surface
        n_p, n_b, n_tot = surf.n_panels, surf.n_b, surf.n_nodes
        dens = np.asarray(density).reshape(n_tot)
        is_cplx = self.spec.is_complex or bool(np.iscomplexobj(dens))
        lib = _get_bbq_fast_lib() if self.use_compiled else None

        # Allocate ball local expansions and output vector
        ball_loc_r = np.zeros((n_p, self.n_modes), dtype=np.float64)
        ball_loc_i = np.zeros_like(ball_loc_r) if is_cplx else None
        out_r = np.zeros(n_tot, dtype=np.float64)
        out_i = np.zeros(n_tot, dtype=np.float64) if is_cplx else None

        # Identity term alpha * I
        alpha_c = complex(self.spec.alpha)
        if abs(alpha_c) > 0.0:
            if is_cplx and out_i is not None:
                v_c = dens.astype(np.complex128, copy=False) * alpha_c
                out_r[:] = v_c.real
                out_i[:] = v_c.imag
            else:
                out_r[:] = dens.astype(np.float64, copy=False) * float(alpha_c.real)

        # 1. Far field: Octree FMM M2L/L2L + fast fused real-basis L2P
        t_far0 = time.perf_counter()
        leaf_lr, leaf_li = self._octree.compute_leaf_locals(dens, n_threads=nt)
        if self._octree.enabled:
            panel_leaf_lr = np.ascontiguousarray(
                leaf_lr[self._octree.panel_to_leaf], dtype=np.float64
            )
            if not is_cplx:
                if lib is not None:
                    _loopty_bbq_l2p_add_f64(
                        n_p,
                        n_b,
                        self.n_modes,
                        _f64p(self._leaf_reg_mats),
                        _f64p(panel_leaf_lr),
                        _f64p(out_r),
                        nt,
                    )
                else:
                    out_r += np.einsum(
                        "bam,bm->ba", self._leaf_reg_mats, panel_leaf_lr
                    ).ravel()
            else:
                assert leaf_li is not None and out_i is not None
                panel_leaf_li = np.ascontiguousarray(
                    leaf_li[self._octree.panel_to_leaf], dtype=np.float64
                )
                if lib is not None:
                    _loopty_bbq_l2p_add_c128(
                        n_p,
                        n_b,
                        self.n_modes,
                        _f64p(self._leaf_reg_mats),
                        _f64p(panel_leaf_lr),
                        _f64p(panel_leaf_li),
                        _f64p(out_r),
                        _f64p(out_i),
                        nt,
                    )
                else:
                    out_r += np.einsum(
                        "bam,bm->ba", self._leaf_reg_mats, panel_leaf_lr
                    ).ravel()
                    out_i += np.einsum(
                        "bam,bm->ba", self._leaf_reg_mats, panel_leaf_li
                    ).ravel()
        far_ms = (time.perf_counter() - t_far0) * 1e3

        # 2. Near smooth non-self panels: P2L directly into BBQ ball locals
        t_p2l0 = time.perf_counter()
        sw = dens * surf.quad_weights
        p2l_kevals = int(self._p2l_src.size * n_b)
        if self._p2l_src.size > 0:
            if not is_cplx:
                sw_r = np.ascontiguousarray(sw, dtype=np.float64)
                if lib is not None:
                    lib.bbq_p2l_surface_f64(
                        n_p,
                        n_b,
                        self.ball_order,
                        self.spec.kernel_code,
                        float(self.spec.param),
                        float(complex(self.spec.beta_dl).real),
                        float(complex(self.spec.gamma_sl).real),
                        _f64p(self._ball_centers),
                        _f64p(self._ball_radii),
                        _i32p(self._p2l_ptr),
                        _i32p(self._p2l_src),
                        _f64p(self._octree._sx),
                        _f64p(self._octree._sy),
                        _f64p(self._octree._sz),
                        _f64p(self._octree._snx),
                        _f64p(self._octree._sny),
                        _f64p(self._octree._snz),
                        _f64p(sw_r),
                        _f64p(ball_loc_r),
                        nt,
                    )
                else:
                    self._p2l_numpy(sw_r, ball_loc_r, None)
            else:
                assert ball_loc_i is not None
                sw_c = np.ascontiguousarray(sw, dtype=np.complex128)
                sw_r = np.ascontiguousarray(sw_c.real, dtype=np.float64)
                sw_i = np.ascontiguousarray(sw_c.imag, dtype=np.float64)
                bc = complex(self.spec.beta_dl)
                gc = complex(self.spec.gamma_sl)
                if lib is not None and self.spec.family == "helmholtz":
                    lib.bbq_p2l_surface_c128(
                        n_p,
                        n_b,
                        self.ball_order,
                        float(self.spec.param),
                        float(bc.real),
                        float(bc.imag),
                        float(gc.real),
                        float(gc.imag),
                        _f64p(self._ball_centers),
                        _f64p(self._ball_radii),
                        _i32p(self._p2l_ptr),
                        _i32p(self._p2l_src),
                        _f64p(self._octree._sx),
                        _f64p(self._octree._sy),
                        _f64p(self._octree._sz),
                        _f64p(self._octree._snx),
                        _f64p(self._octree._sny),
                        _f64p(self._octree._snz),
                        _f64p(sw_r),
                        _f64p(sw_i),
                        _f64p(ball_loc_r),
                        _f64p(ball_loc_i),
                        nt,
                    )
                else:
                    self._p2l_numpy(sw_c, ball_loc_r, ball_loc_i)
        p2l_ms = (time.perf_counter() - t_p2l0) * 1e3

        # 3. Fused L2P evaluation across all balls
        t_l2p0 = time.perf_counter()
        if not is_cplx:
            if lib is not None:
                _loopty_bbq_l2p_add_f64(
                    n_p,
                    n_b,
                    self.n_modes,
                    _f64p(self._reg_mats),
                    _f64p(ball_loc_r),
                    _f64p(out_r),
                    nt,
                )
            else:
                out_r += np.einsum("bam,bm->ba", self._reg_mats, ball_loc_r).ravel()
        else:
            assert ball_loc_i is not None and out_i is not None
            if lib is not None:
                _loopty_bbq_l2p_add_c128(
                    n_p,
                    n_b,
                    self.n_modes,
                    _f64p(self._reg_mats),
                    _f64p(ball_loc_r),
                    _f64p(ball_loc_i),
                    _f64p(out_r),
                    _f64p(out_i),
                    nt,
                )
            else:
                out_r += np.einsum("bam,bm->ba", self._reg_mats, ball_loc_r).ravel()
                out_i += np.einsum("bam,bm->ba", self._reg_mats, ball_loc_i).ravel()
        l2p_ms = (time.perf_counter() - t_l2p0) * 1e3

        # 4. Self + close touching BBQ (Ball + RKE) matrix-free singular rules
        t_sing0 = time.perf_counter()
        st = self._self_table
        near_kevals = int(n_p * st.total_quad_pts_per_panel) + p2l_kevals
        ke_sinh = np.zeros(1, dtype=np.int64)
        ke_mid = np.zeros(1, dtype=np.int64)
        ke_sm = np.zeros(1, dtype=np.int64)

        if not is_cplx:
            d_r = np.ascontiguousarray(dens, dtype=np.float64)
            sw_r = np.ascontiguousarray(sw, dtype=np.float64)
            b_dl = float(complex(self.spec.beta_dl).real)
            g_sl = float(complex(self.spec.gamma_sl).real)
            if lib is not None:
                lib.bbq_self_apply_f64(
                    n_p,
                    surf.quad_order,
                    st.n_tris,
                    self.spec.kernel_code,
                    float(self.spec.param),
                    b_dl,
                    g_sl,
                    _i32p(st.tri_tgt_node),
                    _i32p(st.tri_is_u_perp),
                    _i32p(st.tri_n_rad),
                    _i32p(st.tri_n_psi),
                    _i64p(st.tri_lp_off),
                    _i64p(st.tri_lpar_off),
                    _i64p(st.tri_w_off),
                    _f64p(st.all_l_perp),
                    _f64p(st.all_d_perp),
                    _f64p(st.all_l_par),
                    _f64p(st.all_d_par),
                    _f64p(st.all_w_tri),
                    _f64p(surf.panel_nodes),
                    _f64p(d_r),
                    _f64p(out_r),
                    nt,
                )
                if self._sinh_tgt_loc.size > 0:
                    lib.bbq_touching_sinh_apply_f64(
                        n_p,
                        surf.quad_order,
                        self._n_sinh,
                        self._sinh_pw,
                        self.spec.kernel_code,
                        float(self.spec.param),
                        b_dl,
                        g_sl,
                        _f64p(surf.gl_x),
                        _f64p(self._bary_w),
                        _f64p(self._gl_n),
                        _f64p(self._gw_n),
                        _i32p(self._sinh_ptr),
                        _i32p(self._sinh_tgt_loc),
                        _i32p(self._sinh_src_pan),
                        _f64p(self._sinh_u0),
                        _f64p(self._sinh_v0),
                        _f64p(self._sinh_del),
                        _f64p(surf.panel_nodes),
                        _f64p(d_r),
                        _f64p(out_r),
                        _i64p(ke_sinh),
                        nt,
                    )
                if self._mid_tgt_loc.size > 0:
                    mid_sw = np.ascontiguousarray(
                        self._upsample_density_mid(d_r).ravel(), dtype=np.float64
                    )
                    _loopty_bbq_smooth_rows_apply_f64(
                        n_p,
                        n_b,
                        self._m_mid,
                        self.spec.kernel_code,
                        float(self.spec.param),
                        b_dl,
                        g_sl,
                        _i32p(self._mid_ptr),
                        _i32p(self._mid_tgt_loc),
                        _i32p(self._mid_src_pan),
                        _f64p(self._octree._sx),
                        _f64p(self._octree._sy),
                        _f64p(self._octree._sz),
                        _f64p(self._mid_x),
                        _f64p(self._mid_y),
                        _f64p(self._mid_z),
                        _f64p(self._mid_nx),
                        _f64p(self._mid_ny),
                        _f64p(self._mid_nz),
                        _f64p(mid_sw),
                        _f64p(out_r),
                        _i64p(ke_mid),
                        nt,
                    )
                if self._sm_tgt_loc.size > 0:
                    _loopty_bbq_smooth_rows_apply_f64(
                        n_p,
                        n_b,
                        n_b,
                        self.spec.kernel_code,
                        float(self.spec.param),
                        b_dl,
                        g_sl,
                        _i32p(self._sm_ptr),
                        _i32p(self._sm_tgt_loc),
                        _i32p(self._sm_src_pan),
                        _f64p(self._octree._sx),
                        _f64p(self._octree._sy),
                        _f64p(self._octree._sz),
                        _f64p(self._octree._sx),
                        _f64p(self._octree._sy),
                        _f64p(self._octree._sz),
                        _f64p(self._octree._snx),
                        _f64p(self._octree._sny),
                        _f64p(self._octree._snz),
                        _f64p(sw_r),
                        _f64p(out_r),
                        _i64p(ke_sm),
                        nt,
                    )
            else:
                self._singular_numpy(d_r, out_r, None)
        else:
            assert out_i is not None
            d_c = np.ascontiguousarray(dens, dtype=np.complex128)
            d_r = np.ascontiguousarray(d_c.real, dtype=np.float64)
            d_i = np.ascontiguousarray(d_c.imag, dtype=np.float64)
            sw_c = np.ascontiguousarray(sw, dtype=np.complex128)
            sw_r = np.ascontiguousarray(sw_c.real, dtype=np.float64)
            sw_i = np.ascontiguousarray(sw_c.imag, dtype=np.float64)
            bc = complex(self.spec.beta_dl)
            gc = complex(self.spec.gamma_sl)
            if lib is not None and self.spec.family == "helmholtz":
                lib.bbq_self_apply_c128(
                    n_p,
                    surf.quad_order,
                    st.n_tris,
                    float(self.spec.param),
                    float(bc.real),
                    float(bc.imag),
                    float(gc.real),
                    float(gc.imag),
                    _i32p(st.tri_tgt_node),
                    _i32p(st.tri_is_u_perp),
                    _i32p(st.tri_n_rad),
                    _i32p(st.tri_n_psi),
                    _i64p(st.tri_lp_off),
                    _i64p(st.tri_lpar_off),
                    _i64p(st.tri_w_off),
                    _f64p(st.all_l_perp),
                    _f64p(st.all_d_perp),
                    _f64p(st.all_l_par),
                    _f64p(st.all_d_par),
                    _f64p(st.all_w_tri),
                    _f64p(surf.panel_nodes),
                    _f64p(d_r),
                    _f64p(d_i),
                    _f64p(out_r),
                    _f64p(out_i),
                    nt,
                )
                if self._sinh_tgt_loc.size > 0:
                    lib.bbq_touching_sinh_apply_c128(
                        n_p,
                        surf.quad_order,
                        self._n_sinh,
                        self._sinh_pw,
                        float(self.spec.param),
                        float(bc.real),
                        float(bc.imag),
                        float(gc.real),
                        float(gc.imag),
                        _f64p(surf.gl_x),
                        _f64p(self._bary_w),
                        _f64p(self._gl_n),
                        _f64p(self._gw_n),
                        _i32p(self._sinh_ptr),
                        _i32p(self._sinh_tgt_loc),
                        _i32p(self._sinh_src_pan),
                        _f64p(self._sinh_u0),
                        _f64p(self._sinh_v0),
                        _f64p(self._sinh_del),
                        _f64p(surf.panel_nodes),
                        _f64p(d_r),
                        _f64p(d_i),
                        _f64p(out_r),
                        _f64p(out_i),
                        _i64p(ke_sinh),
                        nt,
                    )
                if self._mid_tgt_loc.size > 0:
                    mid_sw_c = self._upsample_density_mid(d_c).ravel()
                    msw_r = np.ascontiguousarray(np.real(mid_sw_c), dtype=np.float64)
                    msw_i = np.ascontiguousarray(np.imag(mid_sw_c), dtype=np.float64)
                    _loopty_bbq_smooth_rows_apply_c128(
                        n_p,
                        n_b,
                        self._m_mid,
                        float(self.spec.param),
                        float(bc.real),
                        float(bc.imag),
                        float(gc.real),
                        float(gc.imag),
                        _i32p(self._mid_ptr),
                        _i32p(self._mid_tgt_loc),
                        _i32p(self._mid_src_pan),
                        _f64p(self._octree._sx),
                        _f64p(self._octree._sy),
                        _f64p(self._octree._sz),
                        _f64p(self._mid_x),
                        _f64p(self._mid_y),
                        _f64p(self._mid_z),
                        _f64p(self._mid_nx),
                        _f64p(self._mid_ny),
                        _f64p(self._mid_nz),
                        _f64p(msw_r),
                        _f64p(msw_i),
                        _f64p(out_r),
                        _f64p(out_i),
                        _i64p(ke_mid),
                        nt,
                    )
                if self._sm_tgt_loc.size > 0:
                    _loopty_bbq_smooth_rows_apply_c128(
                        n_p,
                        n_b,
                        n_b,
                        float(self.spec.param),
                        float(bc.real),
                        float(bc.imag),
                        float(gc.real),
                        float(gc.imag),
                        _i32p(self._sm_ptr),
                        _i32p(self._sm_tgt_loc),
                        _i32p(self._sm_src_pan),
                        _f64p(self._octree._sx),
                        _f64p(self._octree._sy),
                        _f64p(self._octree._sz),
                        _f64p(self._octree._sx),
                        _f64p(self._octree._sy),
                        _f64p(self._octree._sz),
                        _f64p(self._octree._snx),
                        _f64p(self._octree._sny),
                        _f64p(self._octree._snz),
                        _f64p(sw_r),
                        _f64p(sw_i),
                        _f64p(out_r),
                        _f64p(out_i),
                        _i64p(ke_sm),
                        nt,
                    )
            else:
                self._singular_numpy(d_c, out_r, out_i)

        near_kevals += int(ke_sinh[0] + ke_mid[0] + ke_sm[0])
        sing_ms = (time.perf_counter() - t_sing0) * 1e3
        tot_ms = (time.perf_counter() - t_all0) * 1e3

        self.last_stats = FastBBQApplyStats(
            method="ball_local_expansion_bbq",
            setup_ms=float(self.setup_ms),
            apply_ms=float(tot_ms),
            far_apply_ms=float(far_ms),
            p2l_apply_ms=float(p2l_ms),
            l2p_apply_ms=float(l2p_ms),
            singular_apply_ms=float(sing_ms),
            near_apply_ms=float(p2l_ms + l2p_ms + sing_ms),
            runtime_near_kernel_evals=int(near_kevals),
            runtime_far_kernel_evals=0,
            n_balls=int(self.n_balls),
            ball_order=int(self.ball_order),
            n_modes=int(self.n_modes),
            storage_floats=int(self.storage_floats),
            storage_mb=float(self.storage_floats * 8 / (1024.0 * 1024.0)),
        )
        if is_cplx and out_i is not None:
            return out_r + 1j * out_i
        return out_r

    def _p2l_numpy(
        self,
        sw: np.ndarray,
        loc_r: np.ndarray,
        loc_i: np.ndarray | None,
    ) -> None:
        """Pure-NumPy fallback for near-smooth P2L into BBQ balls."""
        n_p, n_b = self.surface.n_panels, self.surface.n_b
        sw_p = sw.reshape(n_p, n_b)
        bc = complex(self.spec.beta_dl)
        gc = complex(self.spec.gamma_sl)
        for i in range(n_p):
            ps, pe = int(self._p2l_ptr[i]), int(self._p2l_ptr[i + 1])
            if ps >= pe:
                continue
            pids = self._p2l_src[ps:pe]
            pts = (
                self.surface.panel_nodes[pids].reshape(-1, 3) - self._ball_centers[i]
            )
            nrm = self.surface.panel_normals[pids].reshape(-1, 3)
            w = sw_p[pids].reshape(-1)
            ov, og = eval_bbq_outgoing_and_grad(
                pts,
                float(self._ball_radii[i]),
                self.ball_order,
                family=self.spec.family,
                param=self.spec.param,
            )
            acc = np.zeros(
                self.n_modes,
                dtype=np.complex128 if loc_i is not None else np.float64,
            )
            if abs(gc) > 0.0:
                acc += (gc if loc_i is not None else float(gc.real)) * (ov.T @ w)
            if abs(bc) > 0.0:
                dn = np.sum(og * nrm[:, None, :], axis=-1)
                acc += (bc if loc_i is not None else float(bc.real)) * (dn.T @ w)
            if loc_i is not None:
                loc_r[i] += np.real(acc)
                loc_i[i] += np.imag(acc)
            else:
                loc_r[i] += np.real(acc)

    def _singular_numpy(
        self,
        dens: np.ndarray,
        out_r: np.ndarray,
        out_i: np.ndarray | None,
    ) -> None:
        """Pure-NumPy fallback for self + touching singular rules."""
        from volumential.fmm.compressed_bbq import (
            _build_self_patch_blocks,
            _eval_separable_sinh_row,
        )

        surf = self.surface
        n_p, n_b, q = surf.n_panels, surf.n_b, surf.quad_order
        is_c = out_i is not None
        d_pan = dens.reshape(n_p, n_b)
        acc = np.zeros((n_p, n_b), dtype=np.complex128 if is_c else np.float64)
        bc: Any = (
            complex(self.spec.beta_dl)
            if is_c
            else float(complex(self.spec.beta_dl).real)
        )
        gc: Any = (
            complex(self.spec.gamma_sl)
            if is_c
            else float(complex(self.spec.gamma_sl).real)
        )

        for coeff, lk in ((bc, "double"), (gc, "single")):
            if abs(coeff) == 0.0:
                continue
            lk_t: Literal["single", "double"] = (
                "double" if lk == "double" else "single"
            )
            ks = BBQKernelSpec(self.spec.family, lk_t, self.spec.param)
            sb, _, _ = _build_self_patch_blocks(
                surf,
                ks,
                part="full",
                n_rad=self._n_rad,
                n_ang=self._n_ang,
                psi_panel_width=self._psi_pw,
            )
            acc += coeff * np.einsum("pab,pb->pa", sb, d_pan)
            for i in range(n_p):
                for k in range(int(self._sinh_ptr[i]), int(self._sinh_ptr[i + 1])):
                    a = int(self._sinh_tgt_loc[k])
                    j = int(self._sinh_src_pan[k])
                    y_mat = np.ascontiguousarray(
                        surf.panel_nodes[j].reshape(q, q * 3)
                    )
                    rv, _, _ = _eval_separable_sinh_row(
                        surf.panel_nodes[i, a],
                        y_mat,
                        surf.gl_x,
                        float(self._sinh_u0[k]),
                        float(self._sinh_v0[k]),
                        float(self._sinh_del[k]),
                        ks,
                        part="full",
                        n_pts=self._n_sinh,
                        panel_width=self._sinh_pw,
                    )
                    acc[i, a] += coeff * np.dot(rv, d_pan[j])
            mid_sw = self._upsample_density_mid(d_pan)
            mid_pts = np.stack(
                [self._mid_x, self._mid_y, self._mid_z], axis=-1
            ).reshape(n_p, self._m_mid, 3)
            mid_nrm = np.stack(
                [self._mid_nx, self._mid_ny, self._mid_nz], axis=-1
            ).reshape(n_p, self._m_mid, 3)
            for i in range(n_p):
                for k in range(int(self._mid_ptr[i]), int(self._mid_ptr[i + 1])):
                    a = int(self._mid_tgt_loc[k])
                    j = int(self._mid_src_pan[k])
                    kv = eval_windowed_kernel(
                        surf.panel_nodes[i, a : a + 1] - mid_pts[j],
                        mid_nrm[j] if lk == "double" else None,
                        ks,
                        part="full",
                    )
                    acc[i, a] += coeff * np.dot(kv, mid_sw[j])
            sw_p = d_pan * surf.panel_weights
            for i in range(n_p):
                for k in range(int(self._sm_ptr[i]), int(self._sm_ptr[i + 1])):
                    a = int(self._sm_tgt_loc[k])
                    j = int(self._sm_src_pan[k])
                    kv = eval_windowed_kernel(
                        surf.panel_nodes[i, a : a + 1] - surf.panel_nodes[j],
                        surf.panel_normals[j] if lk == "double" else None,
                        ks,
                        part="full",
                    )
                    acc[i, a] += coeff * np.dot(kv, sw_p[j])

        if is_c and out_i is not None:
            out_r += acc.real.ravel()
            out_i += acc.imag.ravel()
        else:
            out_r += np.real(acc).ravel()


# ---------------------------------------------------------------------------
# 5. Optimization 2: Hybrid Precompute BBQ (Ball + RKE) for Repeated Applies
# ---------------------------------------------------------------------------


def _randomized_or_exact_svd_compress(
    block: np.ndarray,
    *,
    tol: float,
    ref_norm: float,
    dense_breakeven: float = 0.85,
) -> tuple[np.ndarray, np.ndarray | None, int, bool]:
    """Compress an ``(m, n)`` block via rank-checked randomized ID/SVD.

    Enforces the strict dense-fallback guard
    ``if k * (m + n) >= dense_breakeven * m * n: store dense``, guaranteeing
    compressed storage is strictly ``<=`` dense storage on every pair.

    Returns ``(u_factor, v_factor, rank, is_dense)``.
    """
    m, n = block.shape
    frob_norm = float(np.linalg.norm(block, "fro"))
    thresh = float(tol) * max(
        float(ref_norm), frob_norm / math.sqrt(max(min(m, n), 1)), 1e-15
    )
    max_k = math.floor((float(dense_breakeven) * float(m * n)) / float(m + n))
    if max_k <= 0:
        return np.ascontiguousarray(block), None, min(m, n), True

    # Fast rank-checked randomized range finder for moderate/large blocks
    k_probe = min(max_k + 8, m, n)
    if k_probe < int(0.65 * min(m, n)) and min(m, n) >= 48:
        rng = np.random.default_rng(17)
        omega = rng.standard_normal((n, k_probe))
        y_mat = block @ omega
        q_mat, _ = np.linalg.qr(y_mat, mode="reduced")
        b_small = q_mat.conj().T @ block
        res_est = float(np.linalg.norm(block - q_mat @ b_small, "fro"))
        if res_est <= 0.5 * thresh:
            ub, sv, vh = sla.svd(b_small, full_matrices=False, check_finite=False)
            k = int(np.sum(sv > thresh))
            if k == 0:
                dt = block.dtype
                return (
                    np.empty((m, 0), dtype=dt),
                    np.empty((0, n), dtype=dt),
                    0,
                    False,
                )
            if k * (m + n) < float(dense_breakeven) * float(m * n):
                u_k = np.ascontiguousarray((q_mat @ ub[:, :k]) * sv[None, :k])
                v_k = np.ascontiguousarray(vh[:k, :])
                return u_k, v_k, k, False
            return np.ascontiguousarray(block), None, min(m, n), True

    # Exact thin SVD fallback when numerical rank approaches break-even
    u_full, sv, vh = sla.svd(block, full_matrices=False, check_finite=False)
    k = int(np.sum(sv > thresh))
    if k == 0:
        dt = block.dtype
        return np.empty((m, 0), dtype=dt), np.empty((0, n), dtype=dt), 0, False
    if k * (m + n) < float(dense_breakeven) * float(m * n):
        u_k = np.ascontiguousarray(u_full[:, :k] * sv[None, :k])
        v_k = np.ascontiguousarray(vh[:k, :])
        return u_k, v_k, k, False
    return np.ascontiguousarray(block), None, min(m, n), True


def _select_analytic_ball_order_for_pair(
    rho: float, tol: float, max_order: int
) -> int | None:
    """Return analytic ball order ``p_ij`` for separation ``rho = R_i / d_min``.

    Returns ``None`` if the pair is too close for an accurate ball transfer
    within ``max_order``.
    """
    if rho <= 0.0 or rho >= 0.40:
        return None
    # Calibrated so summed per-pair solid-harmonic/Bessel double-layer errors
    # stay safely below ``tol`` across all contributing near patches.
    est = math.ceil(0.80 * (math.log(max(0.10 * tol, 1e-16)) / math.log(rho)))
    p_ord = max(3, int(est))
    if p_ord > max_order:
        return None
    return p_ord


def _eval_addthm_numpy_pair(
    targets: np.ndarray,
    centers: np.ndarray,
    sources: np.ndarray,
    src_normals: np.ndarray,
    src_weights: np.ndarray,
    spec: FastBBQOperatorSpec,
    order: int,
) -> np.ndarray:
    """Pure-NumPy ``O(p)`` Legendre addition-theorem fallback evaluator."""
    return eval_addition_theorem_layer_3d(
        targets,
        centers,
        sources,
        src_normals,
        src_weights,
        family=spec.family,
        param=float(spec.param),
        beta_dl=spec.beta_dl,
        gamma_sl=spec.gamma_sl,
        order=order,
        is_complex=spec.is_complex,
    )


def eval_reducible_pde_addition_theorem(
    targets: np.ndarray,
    centers: np.ndarray,
    sources: np.ndarray,
    weights: np.ndarray,
    *,
    pde: ReduciblePDEKind,
    order: int = 14,
    param: float = 2.0,
    aniso_matrix: np.ndarray | None = None,
    drift_vec: np.ndarray | None = None,
) -> np.ndarray:
    """Evaluate ``O(p)`` Legendre addition-theorem sums for reducible 3D PDEs.

    Demonstrates that the same ``O(p)`` spherical-harmonic addition-theorem
    reduction (collapsing ``(p + 1)^2`` orthonormal sphere harmonics into a 1D
    ``p + 1`` Legendre recurrence ``P_l(a_hat . b_hat)``) extends directly
    beyond Laplace, Yukawa, and Helmholtz to other isotropic and reducible
    orthonormal sphere bases:

    - ``"biharmonic"`` (``Delta^2 G = delta``, ``G(x, y) = -|x - y| / (8*pi)``):
      ``G = -(r_y / (8*pi)) * sum_l [rho^(l+2)/(2l+3) - rho^l/(2l-1)] P_l(mu)``.
    - ``"modified_biharmonic"`` (``(Delta - kappa^2) Delta G = delta``):
      ``G = (G_Laplace - G_Yukawa(kappa)) / kappa^2``.
    - ``"anisotropic_diffusion"`` (``-div(A grad G) = delta``, SPD ``A``):
      Coordinate whitening ``x~ = A^{-1/2} x``, ``y~ = A^{-1/2} y``,
      ``c~ = A^{-1/2} c`` reduces identically to ``O(p)`` Laplace divided by
      ``sqrt(det A)``.
    - ``"advection_diffusion"`` (``-Delta G + 2 b . grad G + c0 G = delta``):
      Diagonal exponential gauge ``exp(b . (x - y)) * G_Yukawa(kappa)`` with
      ``kappa = sqrt(|b|^2 + c0)`` reduces identically to ``O(p)`` Yukawa.
    """
    from scipy.special import spherical_in, spherical_kn

    x = np.asarray(targets, dtype=np.float64)
    c = np.asarray(centers, dtype=np.float64)
    y = np.asarray(sources, dtype=np.float64)
    w = np.asarray(weights, dtype=np.float64).reshape(-1)
    if c.ndim == 1:
        c = np.broadcast_to(c[None, :], x.shape)

    if pde == "anisotropic_diffusion":
        if aniso_matrix is None:
            raise ValueError("aniso_matrix is required for anisotropic_diffusion")
        a_mat = np.asarray(aniso_matrix, dtype=np.float64)
        eigvals, eigvecs = np.linalg.eigh(a_mat)
        if np.any(eigvals <= 0.0):
            raise ValueError("aniso_matrix must be symmetric positive definite")
        a_inv_half = (eigvecs * (1.0 / np.sqrt(eigvals))[None, :]) @ eigvecs.T
        det_inv_half = float(1.0 / np.sqrt(np.prod(eigvals)))
        xw = x @ a_inv_half.T
        cw = c @ a_inv_half.T
        yw = y @ a_inv_half.T
        spec_lap = FastBBQOperatorSpec(
            "laplace", 0.0, alpha=0.0, beta_dl=0.0, gamma_sl=1.0
        )
        return det_inv_half * _eval_addthm_numpy_pair(
            xw, cw, yw, np.zeros_like(yw), w, spec_lap, order
        )

    if pde == "advection_diffusion":
        if drift_vec is None:
            raise ValueError("drift_vec is required for advection_diffusion")
        b_vec = np.asarray(drift_vec, dtype=np.float64).reshape(3)
        kap = math.sqrt(float(np.dot(b_vec, b_vec)) + float(param))
        spec_yuk = FastBBQOperatorSpec(
            "yukawa", kap, alpha=0.0, beta_dl=0.0, gamma_sl=1.0
        )
        w_scaled = w * np.exp(-(y @ b_vec))
        pot = _eval_addthm_numpy_pair(
            x, c, y, np.zeros_like(y), w_scaled, spec_yuk, order
        )
        return np.exp(x @ b_vec) * pot

    a = x - c
    rx = np.linalg.norm(a, axis=-1)
    safe_rx = np.where(rx > 1e-15, rx, 1.0)
    a_hat = np.where(rx[:, None] > 1e-15, a / safe_rx[:, None], 0.0)
    b = y[None, :, :] - c[:, None, :]
    ry = np.linalg.norm(b, axis=-1)
    inv_ry = 1.0 / np.maximum(ry, 1e-30)
    b_hat = b * inv_ry[:, :, None]
    mu = np.clip(np.sum(a_hat[:, None, :] * b_hat, axis=-1), -1.0, 1.0)
    rho = rx[:, None] * inv_ry

    if pde == "biharmonic":
        acc = np.zeros_like(ry)
        rhol = np.ones_like(rho)
        rho2 = rho * rho
        pl_m2 = np.zeros_like(mu)
        pl_m1 = np.ones_like(mu)
        for ell in range(order + 1):
            if ell == 0:
                pl = np.ones_like(mu)
            elif ell == 1:
                pl = mu
            else:
                pl = ((2 * ell - 1) * mu * pl_m1 - (ell - 1) * pl_m2) / float(ell)
            acc += rhol * (rho2 / float(2 * ell + 3) - 1.0 / float(2 * ell - 1)) * pl
            rhol = rhol * rho
            pl_m2, pl_m1 = pl_m1, pl
        return (-(ry / (8.0 * math.pi)) * acc) @ w

    if pde == "modified_biharmonic":
        kap = float(param)
        if kap <= 0.0:
            raise ValueError("param (kappa) must be > 0 for modified_biharmonic")
        lap_acc = np.zeros_like(ry)
        yuk_acc = np.zeros_like(ry)
        rhol = np.ones_like(rho)
        pl_m2 = np.zeros_like(mu)
        pl_m1 = np.ones_like(mu)
        pref_y = kap / (2.0 * math.pi * math.pi)
        for ell in range(order + 1):
            if ell == 0:
                pl = np.ones_like(mu)
            elif ell == 1:
                pl = mu
            else:
                pl = ((2 * ell - 1) * mu * pl_m1 - (ell - 1) * pl_m2) / float(ell)
            lap_acc += rhol * pl
            rg = pref_y * (2 * ell + 1) * spherical_in(ell, kap * rx)[:, None]
            yuk_acc += rg * spherical_kn(ell, kap * ry) * pl
            rhol = rhol * rho
            pl_m2, pl_m1 = pl_m1, pl
        g_lap = (1.0 / (4.0 * math.pi)) * inv_ry * lap_acc
        return ((g_lap - yuk_acc) / (kap * kap)) @ w

    raise ValueError(f"Unsupported reducible PDE kind: {pde!r}")


class TargetSpecificBBQ:
    """Per-node ``O(p)`` Target-Specific Addition-Theorem BBQ (Ball + RKE) evaluator.

    Collapses the ``(p + 1)^2`` spherical-harmonic local expansion into a 1D
    ``p + 1`` Legendre recurrence ``P_l(a_hat . b_hat)`` whenever each target
    node ``x_i`` uses its own ball center ``c_i`` (either curvature-safe
    one-sided off-surface centers ``c_i = x_i + r_i n_i`` or patch centers
    ``c_i = c_{b(i)}``), while retaining native-panel compiled C99+OpenMP BBQ
    (Ball + RKE) polar-sinh / sinh-graded quadrature on self and singular
    touching panels (zero surface upsampling of touching panels!) and the
    matched compiled Octree FMM far field.

    Notes
    -----
    **Complexity comparison against shared-ball expansion**:
    For a ball containing ``M`` target nodes and ``N_s`` exterior smooth source
    nodes at expansion order ``p``:

    - :class:`BallLocalExpansionBBQ` (shared ball) costs ``O((N_s + M) p^2)``.
    - :class:`TargetSpecificBBQ` (per-node addition theorem) costs ``O(N_s M p)``.
    - :class:`CompiledQBXBaseline` (``O(p)`` TSQBX) costs ``O(N_{up} M p)`` over
      high-order upsampled touching panels (``N_{up} >> N_{touch}``).

    **Extension to other isotropic and reducible orthonormal sphere bases**:
    Because the Legendre addition theorem holds for every SO(3)-invariant
    orthonormal spherical-harmonic basis, the identical ``O(p)`` 1D summation
    applies directly to biharmonic (``Delta^2 G = delta``), modified biharmonic
    (``(Delta - kappa^2) Delta G = delta``), rotated anisotropic diffusion
    (whitened via ``A^{-1/2}`` to Laplace), and constant-velocity
    advection-diffusion (exponentially rescaled via ``exp(b . (x - y))`` to
    Yukawa); see :func:`eval_reducible_pde_addition_theorem`.
    """

    def __init__(
        self,
        surface: IntrinsicPatchSurface,
        spec: FastBBQOperatorSpec,
        *,
        tol: float = 1e-9,
        ball_order: int | None = None,
        ball_center_mode: BallCenterMode = "off_surface",
        radius_factor: float = 0.16,
        p2l_ratio_cutoff: float | None = None,
        target_ball_centers: np.ndarray | None = None,
        n_threads: int = 0,
        use_compiled: bool = True,
    ) -> None:
        if ball_center_mode not in ("off_surface", "patch_center"):
            raise ValueError(f"Unsupported ball_center_mode: {ball_center_mode!r}")

        t_setup0 = time.perf_counter()
        self.surface = surface
        self.spec = spec
        self.tol = float(tol)
        self.ball_center_mode: BallCenterMode = ball_center_mode
        self.n_threads = int(n_threads)
        self.ball_order = (
            _select_ball_order(tol) if ball_order is None else int(ball_order)
        )
        self.use_compiled = _can_use_compiled(
            surface, self.ball_order, bool(use_compiled)
        )
        self.p2l_ratio_cutoff = (
            (0.35 if tol <= 5e-9 else 0.42)
            if p2l_ratio_cutoff is None
            else float(p2l_ratio_cutoff)
        )

        n_p = surface.n_panels
        q = surface.quad_order
        n_b = surface.n_b
        n_tot = surface.n_nodes
        self.n_balls = n_tot if ball_center_mode == "off_surface" else n_p

        # 1. Matched compiled 3D Octree FMM far-field engine
        self._octree = _CompiledOctreeFarField(
            surface,
            spec,
            tol=tol,
            order_fmm=self.ball_order,
            n_threads=self.n_threads,
            use_compiled=self.use_compiled,
        )

        # 2. Quadrature parameters + cached self polar-sinh table
        (
            self._n_rad,
            self._n_ang,
            self._psi_pw,
            self._n_sinh,
            self._sinh_pw,
            self._d_sinh_cut,
            self._d_mid_cut,
        ) = _select_quadrature_params(surface, tol)
        self._self_table = _build_self_polar_sinh_table(
            q, self._n_rad, self._n_ang, self._psi_pw
        )
        self._bary_w = _barycentric_weights_1d(surface.gl_x)
        gl_n, gw_n = leggauss(self._n_sinh)
        self._gl_n = np.ascontiguousarray(gl_n, dtype=np.float64)
        self._gw_n = np.ascontiguousarray(gw_n, dtype=np.float64)

        # 3. Moderate upsampling table for intermediate close rows
        self._q_mid = q + (6 if tol <= 5e-8 else 4)
        self._m_mid = self._q_mid * self._q_mid
        (
            self._mid_l1d,
            mid_nodes,
            mid_nrms,
            mid_wts,
        ) = _build_panel_upsampling_geometry(surface, self._q_mid)
        self._mid_x = np.ascontiguousarray(
            mid_nodes[:, :, 0].ravel(), dtype=np.float64
        )
        self._mid_y = np.ascontiguousarray(
            mid_nodes[:, :, 1].ravel(), dtype=np.float64
        )
        self._mid_z = np.ascontiguousarray(
            mid_nodes[:, :, 2].ravel(), dtype=np.float64
        )
        self._mid_nx = np.ascontiguousarray(
            mid_nrms[:, :, 0].ravel(), dtype=np.float64
        )
        self._mid_ny = np.ascontiguousarray(
            mid_nrms[:, :, 1].ravel(), dtype=np.float64
        )
        self._mid_nz = np.ascontiguousarray(
            mid_nrms[:, :, 2].ravel(), dtype=np.float64
        )
        self._mid_weights = np.ascontiguousarray(mid_wts, dtype=np.float64)

        # 4. Leaf-box L2P matrices for fast far-field evaluation
        self._leaf_reg_mats = np.empty(
            (n_p, n_b, (self.ball_order + 1) ** 2), dtype=np.float64
        )
        lib = _get_bbq_fast_lib() if self.use_compiled else None
        if self._octree.enabled:
            leaf_c_p = np.ascontiguousarray(
                self._octree.leaf_centers[self._octree.panel_to_leaf],
                dtype=np.float64,
            )
            leaf_r_p = np.full(
                n_p, float(self._octree.leaf_radius), dtype=np.float64
            )
            if lib is not None:
                lib.bbq_eval_reg_basis_balls_f64(
                    n_p,
                    n_b,
                    self.ball_order,
                    spec.kernel_code,
                    float(spec.param),
                    _f64p(leaf_c_p),
                    _f64p(leaf_r_p),
                    _f64p(self._octree._sx),
                    _f64p(self._octree._sy),
                    _f64p(self._octree._sz),
                    _f64p(self._leaf_reg_mats),
                    self.n_threads,
                )
            else:
                for b in range(n_p):
                    lrv, _ = eval_bbq_regular_basis(
                        surface.panel_nodes[b] - leaf_c_p[b][None, :],
                        float(leaf_r_p[b]),
                        self.ball_order,
                        family=spec.family,
                        param=spec.param,
                    )
                    self._leaf_reg_mats[b] = lrv

        # 5. Construct per-target ball centers c_t and radii r_t = ||x_t - c_t||
        nodes = surface.nodes
        if target_ball_centers is not None:
            centers = np.ascontiguousarray(target_ball_centers, dtype=np.float64)
            if centers.shape != (n_tot, 3):
                raise ValueError(
                    f"target_ball_centers must have shape ({n_tot}, 3), "
                    f"got {centers.shape}"
                )
            t_rad = np.linalg.norm(nodes - centers, axis=-1)
        elif ball_center_mode == "patch_center":
            centers = np.repeat(surface.panel_centers, n_b, axis=0)
            t_rad = np.repeat(
                np.maximum(surface.panel_radii, 1e-12), n_b, axis=0
            )
        else:
            # Per-node one-sided off-surface ball centers c_t = x_t + r_t n_t
            r_panel = float(radius_factor) * np.maximum(surface.panel_widths, 1e-12)
            t_rad = np.repeat(r_panel, n_b)
            centers = nodes + t_rad[:, None] * surface.normals

        self._tx = np.ascontiguousarray(nodes[:, 0], dtype=np.float64)
        self._ty = np.ascontiguousarray(nodes[:, 1], dtype=np.float64)
        self._tz = np.ascontiguousarray(nodes[:, 2], dtype=np.float64)
        self._cx = np.ascontiguousarray(centers[:, 0], dtype=np.float64)
        self._cy = np.ascontiguousarray(centers[:, 1], dtype=np.float64)
        self._cz = np.ascontiguousarray(centers[:, 2], dtype=np.float64)
        self._t_rad = np.ascontiguousarray(t_rad, dtype=np.float64)

        # 6. Partition List-1 near panels into O(p) addition-theorem panels vs
        #    close singular/near-singular BBQ (Ball + RKE) panels
        p_radii = surface.panel_radii
        p_widths = surface.panel_widths
        p_centers = surface.panel_centers
        aniso_scale = max(1.0, min(surface.metric_anisotropy, 3.5))
        near_filter_mult = 0.65 * self._d_mid_cut * aniso_scale

        ts_pan_by_i: list[list[int]] = [[] for _ in range(n_p)]
        close_pairs_tgt: list[int] = []
        close_pairs_src: list[int] = []
        sm_direct_pairs: list[tuple[int, int]] = []

        for i in range(n_p):
            touch_i = set(surface.touching_neighbors[i])
            c_i_nodes = centers[i * n_b : (i + 1) * n_b]
            r_i_max = float(np.max(t_rad[i * n_b : (i + 1) * n_b]))
            ri_pan = float(p_radii[i])
            near_i = self._octree.near_panels[i]
            if near_i:
                near_arr = np.asarray(near_i, dtype=np.int32)
                c_dists = np.linalg.norm(
                    p_centers[near_arr] - p_centers[i][None, :], axis=-1
                )
            else:
                c_dists = np.empty(0, dtype=np.float64)
            for idx_n, j in enumerate(near_i):
                c_dist = float(c_dists[idx_n])
                if j not in touch_i:
                    if ball_center_mode == "patch_center":
                        lb_min = c_dist - float(p_radii[j])
                        if (
                            lb_min > 0.0
                            and (ri_pan / lb_min) <= self.p2l_ratio_cutoff
                        ):
                            ts_pan_by_i[i].append(j)
                            continue
                        d_min = float(
                            np.min(
                                np.linalg.norm(
                                    surface.panel_nodes[j] - p_centers[i][None, :],
                                    axis=-1,
                                )
                            )
                        )
                        if d_min > 0.0 and (ri_pan / d_min) <= self.p2l_ratio_cutoff:
                            ts_pan_by_i[i].append(j)
                            continue
                    else:
                        # Worst-case lower bound on ||y - c_t|| for t in patch i,
                        # y in patch j: c_dist - (ri_pan + r_i_max) - r_j
                        lb_min = c_dist - (ri_pan + r_i_max) - float(p_radii[j])
                        if (
                            lb_min > 0.0
                            and (r_i_max / lb_min) <= self.p2l_ratio_cutoff
                        ):
                            ts_pan_by_i[i].append(j)
                            continue
                        # Exact min distance between c_t (n_b) and panel_nodes[j]
                        nodes_j = surface.panel_nodes[j]
                        diff_cj = c_i_nodes[:, None, :] - nodes_j[None, :, :]
                        d_min = float(np.min(np.linalg.norm(diff_cj, axis=-1)))
                        if (
                            d_min > 0.0
                            and (r_i_max / d_min) <= self.p2l_ratio_cutoff
                        ):
                            ts_pan_by_i[i].append(j)
                            continue

                hj = float(p_widths[j])
                gap_lb = c_dist - ri_pan - float(p_radii[j])
                if (j not in touch_i) and gap_lb > near_filter_mult * hj:
                    sm_direct_pairs.append((i, j))
                else:
                    close_pairs_tgt.append(i)
                    close_pairs_src.append(j)

        # Expand per-patch addition-theorem panel lists into per-target CSR
        ts_ptr = np.zeros(n_tot + 1, dtype=np.int32)
        ts_src_list: list[int] = []
        for i in range(n_p):
            lst = ts_pan_by_i[i]
            for a in range(n_b):
                t_idx = i * n_b + a
                ts_src_list.extend(lst)
                ts_ptr[t_idx + 1] = len(ts_src_list)
        self._ts_ptr = ts_ptr
        self._ts_src = np.ascontiguousarray(ts_src_list, dtype=np.int32)
        self._n_ts_panel_pairs = sum(len(lst) for lst in ts_pan_by_i)

        # Closest-point classification on close touching/near-singular pairs
        n_cp = len(close_pairs_tgt)
        cp_tgt_arr = np.ascontiguousarray(close_pairs_tgt, dtype=np.int32)
        cp_src_arr = np.ascontiguousarray(close_pairs_src, dtype=np.int32)
        cp_u0 = np.empty((n_cp, n_b), dtype=np.float64)
        cp_v0 = np.empty((n_cp, n_b), dtype=np.float64)
        cp_dist = np.empty((n_cp, n_b), dtype=np.float64)
        cp_del = np.empty((n_cp, n_b), dtype=np.float64)
        if n_cp > 0:
            if lib is not None:
                lib.bbq_closest_point_pairs_c(
                    n_cp,
                    q,
                    8,
                    _f64p(surface.gl_x),
                    _f64p(self._bary_w),
                    _i32p(cp_tgt_arr),
                    _i32p(cp_src_arr),
                    _f64p(surface.panel_nodes),
                    _f64p(cp_u0),
                    _f64p(cp_v0),
                    _f64p(cp_dist),
                    _f64p(cp_del),
                    self.n_threads,
                )
            else:
                for idx_p in range(n_cp):
                    u_s, v_s, ds, dl = closest_point_on_patch_batch(
                        surface.panel_nodes[close_pairs_tgt[idx_p]],
                        surface.panel_nodes[close_pairs_src[idx_p]],
                        surface.gl_x,
                        n_iter=8,
                    )
                    cp_u0[idx_p] = u_s
                    cp_v0[idx_p] = v_s
                    cp_dist[idx_p] = ds
                    cp_del[idx_p] = dl

        if sm_direct_pairs:
            sm_d_arr = np.asarray(sm_direct_pairs, dtype=np.int32)
            sm_d_i = np.repeat(sm_d_arr[:, 0], n_b)
            sm_d_j = np.repeat(sm_d_arr[:, 1], n_b)
            sm_d_a = np.tile(np.arange(n_b, dtype=np.int32), len(sm_direct_pairs))
        else:
            sm_d_i = np.empty(0, dtype=np.int32)
            sm_d_j = np.empty(0, dtype=np.int32)
            sm_d_a = np.empty(0, dtype=np.int32)

        if n_cp > 0:
            pair_i_grid = np.broadcast_to(cp_tgt_arr[:, None], (n_cp, n_b))
            pair_j_grid = np.broadcast_to(cp_src_arr[:, None], (n_cp, n_b))
            node_a_grid = np.broadcast_to(
                np.arange(n_b, dtype=np.int32)[None, :], (n_cp, n_b)
            )
            mask_sm = cp_del >= self._d_mid_cut
            mask_mid = (~mask_sm) & (cp_del >= self._d_sinh_cut)
            mask_sh = cp_del < self._d_sinh_cut

            sm_all_i = np.concatenate([sm_d_i, pair_i_grid[mask_sm]])
            sm_all_j = np.concatenate([sm_d_j, pair_j_grid[mask_sm]])
            sm_all_a = np.concatenate([sm_d_a, node_a_grid[mask_sm]])

            mid_all_i = pair_i_grid[mask_mid]
            mid_all_j = pair_j_grid[mask_mid]
            mid_all_a = node_a_grid[mask_mid]

            sh_all_i = pair_i_grid[mask_sh]
            sh_all_j = pair_j_grid[mask_sh]
            sh_all_a = node_a_grid[mask_sh]
            sh_all_u = cp_u0[mask_sh]
            sh_all_v = cp_v0[mask_sh]
            sh_all_d = np.maximum(cp_del[mask_sh], 1e-6)
        else:
            sm_all_i, sm_all_j, sm_all_a = sm_d_i, sm_d_j, sm_d_a
            mid_all_i = mid_all_j = mid_all_a = np.empty(0, dtype=np.int32)
            sh_all_i = sh_all_j = sh_all_a = np.empty(0, dtype=np.int32)
            sh_all_u = sh_all_v = sh_all_d = np.empty(0, dtype=np.float64)

        def _pack_csr_rows(
            i_arr: np.ndarray, *payloads: np.ndarray
        ) -> tuple[np.ndarray, list[np.ndarray]]:
            ptr = np.zeros(n_p + 1, dtype=np.int32)
            if i_arr.size == 0:
                return ptr, [np.ascontiguousarray(p) for p in payloads]
            ord_idx = np.argsort(i_arr, kind="stable")
            cnts = np.bincount(i_arr, minlength=n_p).astype(np.int32)
            np.cumsum(cnts, out=ptr[1:])
            return ptr, [np.ascontiguousarray(p[ord_idx]) for p in payloads]

        self._sinh_ptr, sh_packed = _pack_csr_rows(
            sh_all_i, sh_all_a, sh_all_j, sh_all_u, sh_all_v, sh_all_d
        )
        (
            self._sinh_tgt_loc,
            self._sinh_src_pan,
            self._sinh_u0,
            self._sinh_v0,
            self._sinh_del,
        ) = sh_packed
        self._mid_ptr, mid_packed = _pack_csr_rows(mid_all_i, mid_all_a, mid_all_j)
        self._mid_tgt_loc, self._mid_src_pan = mid_packed
        self._sm_ptr, sm_packed = _pack_csr_rows(sm_all_i, sm_all_a, sm_all_j)
        self._sm_tgt_loc, self._sm_src_pan = sm_packed

        self.storage_floats = int(
            (self._leaf_reg_mats.size if self._octree.enabled else 0)
            + self._octree.storage_floats
            + self._mid_weights.size * 7
            + n_tot * 4
        )
        self.setup_ms = (time.perf_counter() - t_setup0) * 1e3
        self.last_stats: FastBBQApplyStats | None = None
        self.total_runtime_near_kernel_evals: int = 0

    def _upsample_density_mid(self, dens_pan: np.ndarray) -> np.ndarray:
        """Separably upsample patch density to ``q_mid x q_mid`` via BLAS."""
        n_p = self.surface.n_panels
        q = self.surface.quad_order
        grid = dens_pan.reshape(n_p, q, q)
        tmp = np.matmul(self._mid_l1d[None, :, :], grid)
        out = np.matmul(tmp, self._mid_l1d.T[None, :, :])
        return out.reshape(n_p, self._m_mid) * self._mid_weights

    def apply(
        self,
        density: np.ndarray,
        *,
        n_threads: int | None = None,
    ) -> np.ndarray:
        """Apply ``alpha*I + beta*D + gamma*S`` via ``O(p)`` Target-Specific BBQ."""
        t_all0 = time.perf_counter()
        nt = self.n_threads if n_threads is None else int(n_threads)
        surf = self.surface
        n_p, n_b, n_tot = surf.n_panels, surf.n_b, surf.n_nodes
        dens = np.asarray(density).reshape(n_tot)
        is_cplx = self.spec.is_complex or bool(np.iscomplexobj(dens))
        lib = _get_bbq_fast_lib() if self.use_compiled else None

        bc = complex(self.spec.beta_dl)
        gc = complex(self.spec.gamma_sl)
        sw = dens * surf.quad_weights
        dens_pan = dens.reshape(n_p, n_b)
        mid_sw = self._upsample_density_mid(dens_pan).ravel()

        out_r = np.zeros(n_tot, dtype=np.float64)
        out_i = np.zeros(n_tot, dtype=np.float64) if is_cplx else None
        ke_counter = np.zeros(1, dtype=np.int64)

        # 1. Far-field octree FMM + leaf L2P
        t_far0 = time.perf_counter()
        if self._octree.enabled:
            leaf_lr, leaf_li = self._octree.compute_leaf_locals(dens, n_threads=nt)
            if not is_cplx:
                l_pan = np.ascontiguousarray(
                    leaf_lr[self._octree.panel_to_leaf], dtype=np.float64
                )
                if lib is not None:
                    _loopty_bbq_l2p_add_f64(
                        n_p,
                        n_b,
                        self._octree.n_modes,
                        _f64p(self._leaf_reg_mats),
                        _f64p(l_pan),
                        _f64p(out_r),
                        nt,
                    )
                else:
                    out_r += np.einsum(
                        "pbm,pm->pb", self._leaf_reg_mats, l_pan
                    ).ravel()
            else:
                assert leaf_li is not None and out_i is not None
                lr_p = np.ascontiguousarray(
                    leaf_lr[self._octree.panel_to_leaf], dtype=np.float64
                )
                li_p = np.ascontiguousarray(
                    leaf_li[self._octree.panel_to_leaf], dtype=np.float64
                )
                if lib is not None:
                    _loopty_bbq_l2p_add_c128(
                        n_p,
                        n_b,
                        self._octree.n_modes,
                        _f64p(self._leaf_reg_mats),
                        _f64p(lr_p),
                        _f64p(li_p),
                        _f64p(out_r),
                        _f64p(out_i),
                        nt,
                    )
                else:
                    out_r += np.einsum(
                        "pbm,pm->pb", self._leaf_reg_mats, lr_p
                    ).ravel()
                    out_i += np.einsum(
                        "pbm,pm->pb", self._leaf_reg_mats, li_p
                    ).ravel()
        far_ms = (time.perf_counter() - t_far0) * 1e3

        # 2. O(p) Target-Specific Addition-Theorem summation on near exterior panels
        t_ts0 = time.perf_counter()
        if self._ts_src.size > 0:
            if not is_cplx:
                sw_r = np.ascontiguousarray(sw, dtype=np.float64)
                if lib is not None:
                    lib.bbq_target_specific_addthm_f64(
                        n_tot,
                        n_b,
                        self.ball_order,
                        self.spec.kernel_code,
                        float(self.spec.param),
                        float(bc.real),
                        float(gc.real),
                        _f64p(self._tx),
                        _f64p(self._ty),
                        _f64p(self._tz),
                        _f64p(self._cx),
                        _f64p(self._cy),
                        _f64p(self._cz),
                        _i32p(self._ts_ptr),
                        _i32p(self._ts_src),
                        _f64p(self._octree._sx),
                        _f64p(self._octree._sy),
                        _f64p(self._octree._sz),
                        _f64p(self._octree._snx),
                        _f64p(self._octree._sny),
                        _f64p(self._octree._snz),
                        _f64p(sw_r),
                        _f64p(out_r),
                        _i64p(ke_counter),
                        nt,
                    )
                else:
                    centers_all = np.column_stack([self._cx, self._cy, self._cz])
                    for i in range(n_p):
                        ps = int(self._ts_ptr[i * n_b])
                        pe = int(self._ts_ptr[i * n_b + 1])
                        if ps >= pe:
                            continue
                        src_pans = self._ts_src[ps:pe]
                        s_pts = surf.panel_nodes[src_pans].reshape(-1, 3)
                        s_nrm = surf.panel_normals[src_pans].reshape(-1, 3)
                        s_w = sw_r.reshape(n_p, n_b)[src_pans].ravel()
                        val_i = _eval_addthm_numpy_pair(
                            surf.panel_nodes[i],
                            centers_all[i * n_b : (i + 1) * n_b],
                            s_pts,
                            s_nrm,
                            s_w,
                            self.spec,
                            self.ball_order,
                        )
                        out_r[i * n_b : (i + 1) * n_b] += np.real(val_i)
                        ke_counter[0] += n_b * len(s_w)
            else:
                assert out_i is not None
                sw_c = np.ascontiguousarray(sw, dtype=np.complex128)
                sw_r = np.ascontiguousarray(sw_c.real, dtype=np.float64)
                sw_im = np.ascontiguousarray(sw_c.imag, dtype=np.float64)
                if lib is not None and self.spec.family == "helmholtz":
                    lib.bbq_target_specific_addthm_c128(
                        n_tot,
                        n_b,
                        self.ball_order,
                        float(self.spec.param),
                        float(bc.real),
                        float(bc.imag),
                        float(gc.real),
                        float(gc.imag),
                        _f64p(self._tx),
                        _f64p(self._ty),
                        _f64p(self._tz),
                        _f64p(self._cx),
                        _f64p(self._cy),
                        _f64p(self._cz),
                        _i32p(self._ts_ptr),
                        _i32p(self._ts_src),
                        _f64p(self._octree._sx),
                        _f64p(self._octree._sy),
                        _f64p(self._octree._sz),
                        _f64p(self._octree._snx),
                        _f64p(self._octree._sny),
                        _f64p(self._octree._snz),
                        _f64p(sw_r),
                        _f64p(sw_im),
                        _f64p(out_r),
                        _f64p(out_i),
                        _i64p(ke_counter),
                        nt,
                    )
                else:
                    centers_all = np.column_stack([self._cx, self._cy, self._cz])
                    for i in range(n_p):
                        ps = int(self._ts_ptr[i * n_b])
                        pe = int(self._ts_ptr[i * n_b + 1])
                        if ps >= pe:
                            continue
                        src_pans = self._ts_src[ps:pe]
                        s_pts = surf.panel_nodes[src_pans].reshape(-1, 3)
                        s_nrm = surf.panel_normals[src_pans].reshape(-1, 3)
                        s_w = sw_c.reshape(n_p, n_b)[src_pans].ravel()
                        val_i = _eval_addthm_numpy_pair(
                            surf.panel_nodes[i],
                            centers_all[i * n_b : (i + 1) * n_b],
                            s_pts,
                            s_nrm,
                            s_w,
                            self.spec,
                            self.ball_order,
                        )
                        out_r[i * n_b : (i + 1) * n_b] += np.real(val_i)
                        out_i[i * n_b : (i + 1) * n_b] += np.imag(val_i)
                        ke_counter[0] += n_b * len(s_w)
        ts_ms = (time.perf_counter() - t_ts0) * 1e3

        # 3. Matrix-free compiled BBQ (Ball + RKE) self + touching singular rules
        t_sing0 = time.perf_counter()
        st = self._self_table
        if not is_cplx:
            d_r = np.ascontiguousarray(dens, dtype=np.float64)
            sw_r = np.ascontiguousarray(sw, dtype=np.float64)
            msw_r = np.ascontiguousarray(mid_sw, dtype=np.float64)
            if lib is not None:
                lib.bbq_self_apply_f64(
                    n_p,
                    surf.quad_order,
                    st.n_tris,
                    self.spec.kernel_code,
                    float(self.spec.param),
                    float(bc.real),
                    float(gc.real),
                    _i32p(st.tri_tgt_node),
                    _i32p(st.tri_is_u_perp),
                    _i32p(st.tri_n_rad),
                    _i32p(st.tri_n_psi),
                    _i64p(st.tri_lp_off),
                    _i64p(st.tri_lpar_off),
                    _i64p(st.tri_w_off),
                    _f64p(st.all_l_perp),
                    _f64p(st.all_d_perp),
                    _f64p(st.all_l_par),
                    _f64p(st.all_d_par),
                    _f64p(st.all_w_tri),
                    _f64p(surf.panel_nodes),
                    _f64p(d_r),
                    _f64p(out_r),
                    nt,
                )
                ke_counter[0] += int(n_p * st.all_w_tri.size)
                if self._sinh_tgt_loc.size > 0:
                    lib.bbq_touching_sinh_apply_f64(
                        n_p,
                        surf.quad_order,
                        self._n_sinh,
                        self._sinh_pw,
                        self.spec.kernel_code,
                        float(self.spec.param),
                        float(bc.real),
                        float(gc.real),
                        _f64p(surf.gl_x),
                        _f64p(self._bary_w),
                        _f64p(self._gl_n),
                        _f64p(self._gw_n),
                        _i32p(self._sinh_ptr),
                        _i32p(self._sinh_tgt_loc),
                        _i32p(self._sinh_src_pan),
                        _f64p(self._sinh_u0),
                        _f64p(self._sinh_v0),
                        _f64p(self._sinh_del),
                        _f64p(surf.panel_nodes),
                        _f64p(d_r),
                        _f64p(out_r),
                        _i64p(ke_counter),
                        nt,
                    )
                if self._mid_tgt_loc.size > 0:
                    _loopty_bbq_smooth_rows_apply_f64(
                        n_p,
                        n_b,
                        self._m_mid,
                        self.spec.kernel_code,
                        float(self.spec.param),
                        float(bc.real),
                        float(gc.real),
                        _i32p(self._mid_ptr),
                        _i32p(self._mid_tgt_loc),
                        _i32p(self._mid_src_pan),
                        _f64p(self._octree._sx),
                        _f64p(self._octree._sy),
                        _f64p(self._octree._sz),
                        _f64p(self._mid_x),
                        _f64p(self._mid_y),
                        _f64p(self._mid_z),
                        _f64p(self._mid_nx),
                        _f64p(self._mid_ny),
                        _f64p(self._mid_nz),
                        _f64p(msw_r),
                        _f64p(out_r),
                        _i64p(ke_counter),
                        nt,
                    )
                if self._sm_tgt_loc.size > 0:
                    _loopty_bbq_smooth_rows_apply_f64(
                        n_p,
                        n_b,
                        n_b,
                        self.spec.kernel_code,
                        float(self.spec.param),
                        float(bc.real),
                        float(gc.real),
                        _i32p(self._sm_ptr),
                        _i32p(self._sm_tgt_loc),
                        _i32p(self._sm_src_pan),
                        _f64p(self._octree._sx),
                        _f64p(self._octree._sy),
                        _f64p(self._octree._sz),
                        _f64p(self._octree._sx),
                        _f64p(self._octree._sy),
                        _f64p(self._octree._sz),
                        _f64p(self._octree._snx),
                        _f64p(self._octree._sny),
                        _f64p(self._octree._snz),
                        _f64p(sw_r),
                        _f64p(out_r),
                        _i64p(ke_counter),
                        nt,
                    )
            else:
                BallLocalExpansionBBQ._singular_numpy(
                    self, d_r, out_r, None  # type: ignore[arg-type]
                )
                ke_counter[0] += int(n_p * st.all_w_tri.size)
            alpha_r = float(complex(self.spec.alpha).real)
            if alpha_r != 0.0:
                out_r += alpha_r * d_r
            res: np.ndarray = out_r
        else:
            assert out_i is not None
            d_c = np.ascontiguousarray(dens, dtype=np.complex128)
            d_r = np.ascontiguousarray(d_c.real, dtype=np.float64)
            d_im = np.ascontiguousarray(d_c.imag, dtype=np.float64)
            sw_c = np.ascontiguousarray(sw, dtype=np.complex128)
            sw_r = np.ascontiguousarray(sw_c.real, dtype=np.float64)
            sw_im = np.ascontiguousarray(sw_c.imag, dtype=np.float64)
            msw_c = np.ascontiguousarray(mid_sw, dtype=np.complex128)
            msw_r = np.ascontiguousarray(msw_c.real, dtype=np.float64)
            msw_im = np.ascontiguousarray(msw_c.imag, dtype=np.float64)
            if lib is not None and self.spec.family == "helmholtz":
                lib.bbq_self_apply_c128(
                    n_p,
                    surf.quad_order,
                    st.n_tris,
                    float(self.spec.param),
                    float(bc.real),
                    float(bc.imag),
                    float(gc.real),
                    float(gc.imag),
                    _i32p(st.tri_tgt_node),
                    _i32p(st.tri_is_u_perp),
                    _i32p(st.tri_n_rad),
                    _i32p(st.tri_n_psi),
                    _i64p(st.tri_lp_off),
                    _i64p(st.tri_lpar_off),
                    _i64p(st.tri_w_off),
                    _f64p(st.all_l_perp),
                    _f64p(st.all_d_perp),
                    _f64p(st.all_l_par),
                    _f64p(st.all_d_par),
                    _f64p(st.all_w_tri),
                    _f64p(surf.panel_nodes),
                    _f64p(d_r),
                    _f64p(d_im),
                    _f64p(out_r),
                    _f64p(out_i),
                    nt,
                )
                ke_counter[0] += int(n_p * st.all_w_tri.size)
                if self._sinh_tgt_loc.size > 0:
                    lib.bbq_touching_sinh_apply_c128(
                        n_p,
                        surf.quad_order,
                        self._n_sinh,
                        self._sinh_pw,
                        float(self.spec.param),
                        float(bc.real),
                        float(bc.imag),
                        float(gc.real),
                        float(gc.imag),
                        _f64p(surf.gl_x),
                        _f64p(self._bary_w),
                        _f64p(self._gl_n),
                        _f64p(self._gw_n),
                        _i32p(self._sinh_ptr),
                        _i32p(self._sinh_tgt_loc),
                        _i32p(self._sinh_src_pan),
                        _f64p(self._sinh_u0),
                        _f64p(self._sinh_v0),
                        _f64p(self._sinh_del),
                        _f64p(surf.panel_nodes),
                        _f64p(d_r),
                        _f64p(d_im),
                        _f64p(out_r),
                        _f64p(out_i),
                        _i64p(ke_counter),
                        nt,
                    )
                if self._mid_tgt_loc.size > 0:
                    _loopty_bbq_smooth_rows_apply_c128(
                        n_p,
                        n_b,
                        self._m_mid,
                        float(self.spec.param),
                        float(bc.real),
                        float(bc.imag),
                        float(gc.real),
                        float(gc.imag),
                        _i32p(self._mid_ptr),
                        _i32p(self._mid_tgt_loc),
                        _i32p(self._mid_src_pan),
                        _f64p(self._octree._sx),
                        _f64p(self._octree._sy),
                        _f64p(self._octree._sz),
                        _f64p(self._mid_x),
                        _f64p(self._mid_y),
                        _f64p(self._mid_z),
                        _f64p(self._mid_nx),
                        _f64p(self._mid_ny),
                        _f64p(self._mid_nz),
                        _f64p(msw_r),
                        _f64p(msw_im),
                        _f64p(out_r),
                        _f64p(out_i),
                        _i64p(ke_counter),
                        nt,
                    )
                if self._sm_tgt_loc.size > 0:
                    _loopty_bbq_smooth_rows_apply_c128(
                        n_p,
                        n_b,
                        n_b,
                        float(self.spec.param),
                        float(bc.real),
                        float(bc.imag),
                        float(gc.real),
                        float(gc.imag),
                        _i32p(self._sm_ptr),
                        _i32p(self._sm_tgt_loc),
                        _i32p(self._sm_src_pan),
                        _f64p(self._octree._sx),
                        _f64p(self._octree._sy),
                        _f64p(self._octree._sz),
                        _f64p(self._octree._sx),
                        _f64p(self._octree._sy),
                        _f64p(self._octree._sz),
                        _f64p(self._octree._snx),
                        _f64p(self._octree._sny),
                        _f64p(self._octree._snz),
                        _f64p(sw_r),
                        _f64p(sw_im),
                        _f64p(out_r),
                        _f64p(out_i),
                        _i64p(ke_counter),
                        nt,
                    )
            else:
                BallLocalExpansionBBQ._singular_numpy(
                    self, d_c, out_r, out_i  # type: ignore[arg-type]
                )
                ke_counter[0] += int(n_p * st.all_w_tri.size)
            res = out_r + 1j * out_i
            alpha_c = complex(self.spec.alpha)
            if alpha_c != 0.0:
                res = res + alpha_c * d_c

        sing_ms = (time.perf_counter() - t_sing0) * 1e3
        total_ms = (time.perf_counter() - t_all0) * 1e3
        ke_val = int(ke_counter[0])
        self.total_runtime_near_kernel_evals += ke_val
        self.last_stats = FastBBQApplyStats(
            method=f"target_specific_{self.ball_center_mode}",
            setup_ms=self.setup_ms,
            apply_ms=total_ms,
            far_apply_ms=far_ms,
            p2l_apply_ms=ts_ms,
            l2p_apply_ms=0.0,
            singular_apply_ms=sing_ms,
            near_apply_ms=ts_ms + sing_ms,
            runtime_near_kernel_evals=ke_val,
            runtime_far_kernel_evals=0,
            n_balls=self.n_balls,
            ball_order=self.ball_order,
            n_modes=self.ball_order + 1,
            storage_floats=self.storage_floats,
            storage_mb=self.storage_floats * 8.0 / (1024.0 * 1024.0),
        )
        return res


def default_bbq_memory_budget_bytes() -> int:
    """Return the default RAM budget in bytes for precomputed BBQ tables.

    Honors ``VOLUMENTIAL_BBQ_MAX_MEMORY_MB`` when set; otherwise caps stored
    near-field tables at ``min(2 GiB, 25% of host RAM)`` with a 256 MiB floor.
    """
    env_mb = os.environ.get("VOLUMENTIAL_BBQ_MAX_MEMORY_MB")
    if env_mb is not None and env_mb.strip():
        mb = float(env_mb.strip())
        if mb <= 0.0:
            return 0
        return int(mb * 1024.0 * 1024.0)
    default_cap = 2 * 1024 * 1024 * 1024
    floor_cap = 256 * 1024 * 1024
    try:
        pages = int(os.sysconf("SC_PHYS_PAGES"))
        page_sz = int(os.sysconf("SC_PAGE_SIZE"))
        if pages > 0 and page_sz > 0:
            return max(floor_cap, min(default_cap, (pages * page_sz) // 4))
    except (AttributeError, OSError, ValueError):
        pass
    return default_cap


def _estimate_hybrid_near_bytes(
    surface: IntrinsicPatchSurface,
    spec: FastBBQOperatorSpec,
    *,
    compression: HybridCompressionMode = "adaptive_svd",
) -> int:
    """Fast upper-bound estimate of stored near-field table bytes."""
    n_p = int(surface.n_panels)
    n_b = int(surface.n_b)
    c_stor = 2 if spec.is_complex else 1
    blk_bytes = c_stor * n_b * n_b * 8
    # Approximate near neighbors per panel: ~27-80 for typical 3D surfaces
    est_near_per_panel = min(max(n_p - 1, 0), 64 if n_p > 64 else max(n_p - 1, 0))
    if compression == "dense":
        ratio = 1.0
    elif compression == "ball_p2l_l2p":
        ratio = 0.65
    else:
        ratio = 0.45
    return int(n_p * blk_bytes + n_p * est_near_per_panel * blk_bytes * ratio)


def _pack_csr_row_tasks(
    n_panels: int, i_arr: np.ndarray, *payloads: np.ndarray
) -> tuple[np.ndarray, list[np.ndarray]]:
    """Pack per-panel row tasks into contiguous CSR arrays."""
    ptr = np.zeros(n_panels + 1, dtype=np.int32)
    if i_arr.size == 0:
        return ptr, [np.ascontiguousarray(p) for p in payloads]
    ord_idx = np.argsort(i_arr, kind="stable")
    cnts = np.bincount(i_arr, minlength=n_panels).astype(np.int32)
    np.cumsum(cnts, out=ptr[1:])
    return ptr, [np.ascontiguousarray(p[ord_idx]) for p in payloads]


class HybridPrecomputeBBQ:
    """Pair-class-aware precomputed hybrid BBQ (Ball + RKE) evaluator.

    Eliminates all runtime near-field kernel evaluations during repeated
    applies and GMRES iterations (``runtime_near_kernel_evals == 0``) while
    beating dense near-field storage and maintaining compiled C99+OpenMP
    GEMV throughput:

    - **Self + edge-sharing pairs**: Always stored as contiguous dense
      ``(n_b, n_b)`` blocks (assembled in compiled C99+OpenMP with zero wasted
      SVD).
    - **Vertex-sharing + near-but-not-touching pairs**: Supports
      ``compression="ball_p2l_l2p"`` (analytic shared-ball factored transfer
      ``E_i @ T_ij`` with zero per-pair SVD and strict dense fallback),
      ``compression="adaptive_svd"`` (rank-checked randomized ID/SVD with
      strict ``k * (m + n) < dense_breakeven * m * n`` fallback), and
      ``compression="dense"`` (full dense near-field reference).
    """

    def __init__(
        self,
        surface: IntrinsicPatchSurface,
        spec: FastBBQOperatorSpec,
        *,
        tol: float = 1e-9,
        compression: HybridCompressionMode = "adaptive_svd",
        dense_breakeven: float = 0.85,
        ball_order: int | None = None,
        far_mode: FarFieldMode = "fmm",
        cache_m2l: bool = False,
        max_memory_bytes: int | None = None,
        n_threads: int = 0,
        use_compiled: bool = True,
    ) -> None:
        if compression not in ("ball_p2l_l2p", "adaptive_svd", "dense"):
            raise ValueError(f"Unsupported compression mode: {compression!r}")
        if far_mode not in ("fmm", "direct"):
            raise ValueError(f"Unsupported far_mode: {far_mode!r}")
        if max_memory_bytes is not None and int(max_memory_bytes) < 0:
            raise ValueError("max_memory_bytes must be >= 0 or None")

        t_setup0 = time.perf_counter()
        self.surface = surface
        self.spec = spec
        self.tol = float(tol)
        self.compression: HybridCompressionMode = compression
        self.dense_breakeven = float(dense_breakeven)
        self.far_mode: FarFieldMode = far_mode
        self.memory_budget_bytes: int = (
            default_bbq_memory_budget_bytes()
            if max_memory_bytes is None
            else int(max_memory_bytes)
        )
        self.memory_capped: bool = False
        self.n_streaming_near_pairs: int = 0
        self.n_threads = int(n_threads)
        self.ball_order = (
            _select_ball_order(tol) if ball_order is None else int(ball_order)
        )
        self.use_compiled = _can_use_compiled(
            surface, self.ball_order, bool(use_compiled)
        )
        self.n_modes = (self.ball_order + 1) * (self.ball_order + 1)

        n_p = surface.n_panels
        q = surface.quad_order
        n_b = surface.n_b
        is_cplx = spec.is_complex
        dt = np.dtype(np.complex128 if is_cplx else np.float64)
        c_stor = 2 if is_cplx else 1
        lib = _get_bbq_fast_lib() if self.use_compiled else None

        # 1. Far-field engine (compiled FMM; on-the-fly grouped M2L avoids O(n_m^2)
        #    setup while keeping GMRES far-field apply at a few milliseconds)
        self._octree = _CompiledOctreeFarField(
            surface,
            spec,
            tol=tol,
            order_fmm=self.ball_order,
            cache_m2l=bool(cache_m2l and far_mode == "fmm"),
            n_threads=self.n_threads,
            use_compiled=self.use_compiled,
        )
        self._leaf_reg_mats = np.empty((n_p, n_b, self.n_modes), dtype=np.float64)
        if far_mode == "fmm" and self._octree.enabled:
            leaf_c_p = np.ascontiguousarray(
                self._octree.leaf_centers[self._octree.panel_to_leaf],
                dtype=np.float64,
            )
            leaf_r_p = np.full(
                n_p, float(self._octree.leaf_radius), dtype=np.float64
            )
            if lib is not None:
                lib.bbq_eval_reg_basis_balls_f64(
                    n_p,
                    n_b,
                    self.ball_order,
                    spec.kernel_code,
                    float(spec.param),
                    _f64p(leaf_c_p),
                    _f64p(leaf_r_p),
                    _f64p(self._octree._sx),
                    _f64p(self._octree._sy),
                    _f64p(self._octree._sz),
                    _f64p(self._leaf_reg_mats),
                    self.n_threads,
                )
            else:
                for b in range(n_p):
                    rv, _ = eval_bbq_regular_basis(
                        surface.panel_nodes[b] - leaf_c_p[b][None, :],
                        float(leaf_r_p[b]),
                        self.ball_order,
                        family=spec.family,
                        param=spec.param,
                    )
                    self._leaf_reg_mats[b] = rv

        # 2. Quadrature parameters + compiled self-patch dense blocks
        (
            n_rad,
            n_ang,
            psi_pw,
            n_sinh,
            sinh_pw,
            d_sinh_cut,
            d_mid_cut,
        ) = _select_quadrature_params(surface, tol)
        st = _build_self_polar_sinh_table(q, n_rad, n_ang, psi_pw)
        bary_w = _barycentric_weights_1d(surface.gl_x)
        gl_n, gw_n = leggauss(n_sinh)
        gl_n = np.ascontiguousarray(gl_n, dtype=np.float64)
        gw_n = np.ascontiguousarray(gw_n, dtype=np.float64)

        self_blocks_re = np.zeros((n_p, n_b, n_b), dtype=np.float64)
        self_blocks_im = (
            np.zeros((n_p, n_b, n_b), dtype=np.float64)
            if is_cplx
            else np.empty(0, dtype=np.float64)
        )
        bc = complex(spec.beta_dl)
        gc = complex(spec.gamma_sl)
        if lib is not None and not is_cplx:
            lib.bbq_build_self_blocks_f64(
                n_p,
                q,
                st.n_tris,
                spec.kernel_code,
                float(spec.param),
                float(bc.real),
                float(gc.real),
                _i32p(st.tri_tgt_node),
                _i32p(st.tri_is_u_perp),
                _i32p(st.tri_n_rad),
                _i32p(st.tri_n_psi),
                _i64p(st.tri_lp_off),
                _i64p(st.tri_lpar_off),
                _i64p(st.tri_w_off),
                _f64p(st.all_l_perp),
                _f64p(st.all_d_perp),
                _f64p(st.all_l_par),
                _f64p(st.all_d_par),
                _f64p(st.all_w_tri),
                _f64p(surface.panel_nodes),
                _f64p(self_blocks_re),
                self.n_threads,
            )
        elif lib is not None and spec.family == "helmholtz":
            lib.bbq_build_self_blocks_c128(
                n_p,
                q,
                st.n_tris,
                float(spec.param),
                float(bc.real),
                float(bc.imag),
                float(gc.real),
                float(gc.imag),
                _i32p(st.tri_tgt_node),
                _i32p(st.tri_is_u_perp),
                _i32p(st.tri_n_rad),
                _i32p(st.tri_n_psi),
                _i64p(st.tri_lp_off),
                _i64p(st.tri_lpar_off),
                _i64p(st.tri_w_off),
                _f64p(st.all_l_perp),
                _f64p(st.all_d_perp),
                _f64p(st.all_l_par),
                _f64p(st.all_d_par),
                _f64p(st.all_w_tri),
                _f64p(surface.panel_nodes),
                _f64p(self_blocks_re),
                _f64p(self_blocks_im),
                self.n_threads,
            )
        else:
            from volumential.fmm.compressed_bbq import _build_self_patch_blocks

            sb_tot = np.zeros((n_p, n_b, n_b), dtype=dt)
            for coeff, lk in ((bc, "double"), (gc, "single")):
                if abs(coeff) == 0.0:
                    continue
                lk_t: Literal["single", "double"] = (
                    "double" if lk == "double" else "single"
                )
                ks = BBQKernelSpec(spec.family, lk_t, spec.param)
                sb_part, _, _ = _build_self_patch_blocks(
                    surface,
                    ks,
                    part="full",
                    n_rad=n_rad,
                    n_ang=n_ang,
                    psi_panel_width=psi_pw,
                )
                sb_tot += (coeff if is_cplx else float(coeff.real)) * sb_part
            self_blocks_re = np.ascontiguousarray(sb_tot.real, dtype=np.float64)
            if is_cplx:
                self_blocks_im = np.ascontiguousarray(sb_tot.imag, dtype=np.float64)

        self._self_blocks = (
            self_blocks_re + 1j * self_blocks_im if is_cplx else self_blocks_re
        )
        op_scale_floor = (
            0.5 * abs(bc) if spec.has_dl else 0.25 * abs(gc) * surface.mean_panel_h
        )
        # Fast power-iteration spectral norm estimate (avoids O(n_p) full SVDs!)
        patch_norms = np.empty(n_p, dtype=np.float64)
        v_init = np.ones(n_b, dtype=dt) / math.sqrt(float(n_b))
        for i in range(n_p):
            sb_i = self._self_blocks[i]
            vec = v_init
            est = 0.0
            for _ in range(4):
                w_v = sb_i @ vec
                nrm = float(np.linalg.norm(w_v))
                if nrm <= 1e-30:
                    est = 0.0
                    break
                vec = sb_i.conj().T @ (w_v / nrm)
                vn = float(np.linalg.norm(vec))
                if vn <= 1e-30:
                    est = nrm
                    break
                vec = vec / vn
                est = nrm
            patch_norms[i] = max(est, op_scale_floor, 1e-15)

        # 3. Classify all List-1 near pairs by geometry class
        panel_corners = _compute_panel_corners(surface)
        all_near_pairs: list[tuple[int, int, PairClassKind]] = []
        for i in range(n_p):
            for j in self._octree.near_panels[i]:
                pk = classify_panel_pair(surface, i, j, panel_corners=panel_corners)
                all_near_pairs.append((i, j, pk))

        # 4. Separate analytic ball_p2l_l2p pairs (ZERO SVD!) vs
        # quadrature-assembled pairs
        ball_centers = np.ascontiguousarray(surface.panel_centers, dtype=np.float64)
        ball_radii = np.ascontiguousarray(
            np.maximum(surface.panel_radii, 1e-12), dtype=np.float64
        )
        max_ball_order_for_storage = int(
            math.floor(math.sqrt(max(1.0, self.dense_breakeven * float(n_b)))) - 1
        )
        max_ball_order_for_storage = min(max_ball_order_for_storage, self.ball_order)

        bp_candidates_by_i: list[list[tuple[int, int, PairClassKind]]] = [
            [] for _ in range(n_p)
        ]
        quad_pairs: list[tuple[int, int, PairClassKind]] = []

        if compression == "ball_p2l_l2p" and max_ball_order_for_storage >= 3:
            for i, j, pk in all_near_pairs:
                if pk == "edge_sharing":
                    quad_pairs.append((i, j, pk))
                    continue
                ci = ball_centers[i]
                ri = float(ball_radii[i])
                d_min = float(
                    np.min(
                        np.linalg.norm(surface.panel_nodes[j] - ci[None, :], axis=-1)
                    )
                )
                rho = ri / max(d_min, 1e-15)
                p_ij = _select_analytic_ball_order_for_pair(
                    rho, tol, max_ball_order_for_storage
                )
                if p_ij is not None:
                    bp_candidates_by_i[i].append((j, p_ij, pk))
                else:
                    quad_pairs.append((i, j, pk))

            # Enforce strict per-target-patch storage guard including shared E_i!
            # Real E_i costs (n_b * max_modes_i) floats; each T_ij costs c_stor *
            # m_ij * n_b.
            bp_accepted: list[tuple[int, int, int, PairClassKind]] = []
            for i in range(n_p):
                cands = bp_candidates_by_i[i]
                if not cands:
                    continue
                max_p_i = max(p_ij for _, p_ij, _ in cands)
                mm_i = (max_p_i + 1) * (max_p_i + 1)
                tot_bp_floats = n_b * mm_i + sum(
                    c_stor * ((p_ij + 1) * (p_ij + 1)) * n_b for _, p_ij, _ in cands
                )
                tot_dense_floats = len(cands) * c_stor * n_b * n_b
                if tot_bp_floats < self.dense_breakeven * tot_dense_floats:
                    for j, p_ij, pk in cands:
                        bp_accepted.append((i, j, p_ij, pk))
                else:
                    for j, _, pk in cands:
                        quad_pairs.append((i, j, pk))
        else:
            bp_accepted = []
            quad_pairs = list(all_near_pairs)

        # 5. Chunked assembly & compression of quadrature-built near blocks
        #    with strict peak-temporary and stored-table memory budgets.
        q_mid = q + (6 if tol <= 5e-8 else 4)
        self._q_mid = q_mid
        self._m_mid = q_mid * q_mid
        self._n_sinh = n_sinh
        self._sinh_pw = sinh_pw
        self._d_sinh_cut = d_sinh_cut
        self._d_mid_cut = d_mid_cut
        self._bary_w = bary_w
        self._gl_n = gl_n
        self._gw_n = gw_n
        mid_l1d, mid_nodes, mid_nrms, mid_wts = _build_panel_upsampling_geometry(
            surface, q_mid
        )
        self._mid_l1d = mid_l1d
        self._mid_nodes = mid_nodes
        self._mid_nrms = mid_nrms
        self._mid_weights = np.ascontiguousarray(mid_wts, dtype=np.float64)

        # 6. Pack target-grouped CSR: Dense (self + edge + dense-fallback) + UV +
        # Shared-Ball + optional on-the-fly streaming overflow pairs
        dense_by_i: list[list[tuple[int, np.ndarray]]] = [
            [(i, self._self_blocks[i])] for i in range(n_p)
        ]
        uv_by_i: list[list[tuple[int, np.ndarray, np.ndarray]]] = [
            [] for _ in range(n_p)
        ]
        bp_by_i: list[list[tuple[int, int, PairClassKind]]] = [
            [] for _ in range(n_p)
        ]

        # Per-pair-class diagnostic accumulators
        cls_records: dict[PairClassKind, list[tuple[int, int, bool]]] = {
            "self": [(n_b, c_stor * n_b * n_b, True) for _ in range(n_p)],
            "edge_sharing": [],
            "vertex_sharing": [],
            "near_non_touching": [],
        }

        budget = self.memory_budget_bytes
        pair_dense_bytes = c_stor * n_b * n_b * 8
        bp_est_bytes = sum(
            c_stor * ((p_ij + 1) * (p_ij + 1)) * n_b * 8
            for _, _, p_ij, _ in bp_accepted
        )
        stored_bytes = int(
            self._self_blocks.nbytes
            + self._leaf_reg_mats.nbytes
            + self._octree.storage_floats * 8
            + bp_est_bytes
        )

        # Bound temporary chunk allocation to <= 128 MiB (or 25% of budget)
        tmp_cap = 128 * 1024 * 1024
        if budget > 0:
            tmp_cap = min(tmp_cap, max(16 * 1024 * 1024, budget // 4))
        n_qp = len(quad_pairs)
        chunk_pairs = (
            max(1, min(n_qp, tmp_cap // max(pair_dense_bytes, 1)))
            if n_qp > 0
            else 0
        )

        stream_sm_i: list[np.ndarray] = []
        stream_sm_j: list[np.ndarray] = []
        stream_sm_a: list[np.ndarray] = []
        stream_mid_i: list[np.ndarray] = []
        stream_mid_j: list[np.ndarray] = []
        stream_mid_a: list[np.ndarray] = []
        stream_sh_i: list[np.ndarray] = []
        stream_sh_j: list[np.ndarray] = []
        stream_sh_a: list[np.ndarray] = []
        stream_sh_u: list[np.ndarray] = []
        stream_sh_v: list[np.ndarray] = []
        stream_sh_d: list[np.ndarray] = []

        max_k_c = math.floor(self.dense_breakeven * float(n_b) / 2.0)
        uv_stride = max(1, n_b * max_k_c)
        dense_thresh = self.dense_breakeven * (n_b * n_b)
        node_idx_1d = np.arange(n_b, dtype=np.int32)

        for c_start in range(0, n_qp, max(1, chunk_pairs)):
            c_stop = min(n_qp, c_start + chunk_pairs)
            c_pairs = quad_pairs[c_start:c_stop]
            nc = len(c_pairs)
            c_tgt = np.ascontiguousarray([p[0] for p in c_pairs], dtype=np.int32)
            c_src = np.ascontiguousarray([p[1] for p in c_pairs], dtype=np.int32)
            c_u0 = np.empty((nc, n_b), dtype=np.float64)
            c_v0 = np.empty((nc, n_b), dtype=np.float64)
            c_dist = np.empty((nc, n_b), dtype=np.float64)
            c_del = np.empty((nc, n_b), dtype=np.float64)

            if lib is not None:
                lib.bbq_closest_point_pairs_c(
                    nc,
                    q,
                    8,
                    _f64p(surface.gl_x),
                    _f64p(bary_w),
                    _i32p(c_tgt),
                    _i32p(c_src),
                    _f64p(surface.panel_nodes),
                    _f64p(c_u0),
                    _f64p(c_v0),
                    _f64p(c_dist),
                    _f64p(c_del),
                    self.n_threads,
                )
            else:
                for p_idx, (i, j, _) in enumerate(c_pairs):
                    us, vs, ds, dl = closest_point_on_patch_batch(
                        surface.panel_nodes[i],
                        surface.panel_nodes[j],
                        surface.gl_x,
                        n_iter=8,
                    )
                    c_u0[p_idx], c_v0[p_idx], c_dist[p_idx], c_del[p_idx] = (
                        us,
                        vs,
                        ds,
                        dl,
                    )

            # If already over memory budget, route entire chunk to matrix-free
            # streaming without allocating dense (nc, n_b, n_b) block buffers!
            if budget > 0 and stored_bytes >= budget:
                self.memory_capped = True
                self.n_streaming_near_pairs += nc
                pi_g = np.broadcast_to(c_tgt[:, None], (nc, n_b))
                pj_g = np.broadcast_to(c_src[:, None], (nc, n_b))
                na_g = np.broadcast_to(node_idx_1d[None, :], (nc, n_b))
                m_sm = c_del >= d_mid_cut
                m_mid = (~m_sm) & (c_del >= d_sinh_cut)
                m_sh = c_del < d_sinh_cut
                stream_sm_i.append(pi_g[m_sm])
                stream_sm_j.append(pj_g[m_sm])
                stream_sm_a.append(na_g[m_sm])
                stream_mid_i.append(pi_g[m_mid])
                stream_mid_j.append(pj_g[m_mid])
                stream_mid_a.append(na_g[m_mid])
                stream_sh_i.append(pi_g[m_sh])
                stream_sh_j.append(pj_g[m_sh])
                stream_sh_a.append(na_g[m_sh])
                stream_sh_u.append(c_u0[m_sh])
                stream_sh_v.append(c_v0[m_sh])
                stream_sh_d.append(np.maximum(c_del[m_sh], 1e-6))
                for _, _, pk in c_pairs:
                    cls_records[pk].append((0, 0, False))
                continue

            c_re = np.empty((nc, n_b, n_b), dtype=np.float64)
            c_im = (
                np.empty((nc, n_b, n_b), dtype=np.float64)
                if is_cplx
                else np.empty(0, dtype=np.float64)
            )
            if lib is not None:
                if not is_cplx:
                    lib.bbq_build_pair_blocks_f64(
                        nc,
                        q,
                        q_mid,
                        n_sinh,
                        sinh_pw,
                        d_sinh_cut,
                        d_mid_cut,
                        spec.kernel_code,
                        float(spec.param),
                        float(bc.real),
                        float(gc.real),
                        _f64p(surface.gl_x),
                        _f64p(bary_w),
                        _f64p(gl_n),
                        _f64p(gw_n),
                        _i32p(c_tgt),
                        _i32p(c_src),
                        _f64p(c_u0),
                        _f64p(c_v0),
                        _f64p(c_del),
                        _f64p(surface.panel_nodes),
                        _f64p(surface.panel_normals),
                        _f64p(surface.panel_weights),
                        _f64p(mid_nodes),
                        _f64p(mid_nrms),
                        _f64p(mid_wts),
                        _f64p(mid_l1d),
                        _f64p(c_re),
                        self.n_threads,
                    )
                elif spec.family == "helmholtz":
                    lib.bbq_build_pair_blocks_c128(
                        nc,
                        q,
                        q_mid,
                        n_sinh,
                        sinh_pw,
                        d_sinh_cut,
                        d_mid_cut,
                        float(spec.param),
                        float(bc.real),
                        float(bc.imag),
                        float(gc.real),
                        float(gc.imag),
                        _f64p(surface.gl_x),
                        _f64p(bary_w),
                        _f64p(gl_n),
                        _f64p(gw_n),
                        _i32p(c_tgt),
                        _i32p(c_src),
                        _f64p(c_u0),
                        _f64p(c_v0),
                        _f64p(c_del),
                        _f64p(surface.panel_nodes),
                        _f64p(surface.panel_normals),
                        _f64p(surface.panel_weights),
                        _f64p(mid_nodes),
                        _f64p(mid_nrms),
                        _f64p(mid_wts),
                        _f64p(mid_l1d),
                        _f64p(c_re),
                        _f64p(c_im),
                        self.n_threads,
                    )
                else:
                    self._build_pair_blocks_numpy(
                        c_pairs,
                        n_sinh,
                        sinh_pw,
                        d_sinh_cut,
                        d_mid_cut,
                        mid_l1d,
                        mid_nodes,
                        mid_nrms,
                        mid_wts,
                        c_u0,
                        c_v0,
                        c_del,
                        c_re,
                        c_im,
                    )
            else:
                self._build_pair_blocks_numpy(
                    c_pairs,
                    n_sinh,
                    sinh_pw,
                    d_sinh_cut,
                    d_mid_cut,
                    mid_l1d,
                    mid_nodes,
                    mid_nrms,
                    mid_wts,
                    c_u0,
                    c_v0,
                    c_del,
                    c_re,
                    c_im,
                )

            def _route_pair_to_stream(
                p_idx_loc: int,
                i_loc: int,
                j_loc: int,
                del_arr: np.ndarray = c_del,
                u0_arr: np.ndarray = c_u0,
                v0_arr: np.ndarray = c_v0,
            ) -> None:
                self.memory_capped = True
                self.n_streaming_near_pairs += 1
                del_row = del_arr[p_idx_loc]
                m_sm_r = del_row >= d_mid_cut
                m_mid_r = (~m_sm_r) & (del_row >= d_sinh_cut)
                m_sh_r = del_row < d_sinh_cut
                if np.any(m_sm_r):
                    k_n = int(np.sum(m_sm_r))
                    stream_sm_i.append(np.full(k_n, i_loc, dtype=np.int32))
                    stream_sm_j.append(np.full(k_n, j_loc, dtype=np.int32))
                    stream_sm_a.append(node_idx_1d[m_sm_r])
                if np.any(m_mid_r):
                    k_n = int(np.sum(m_mid_r))
                    stream_mid_i.append(np.full(k_n, i_loc, dtype=np.int32))
                    stream_mid_j.append(np.full(k_n, j_loc, dtype=np.int32))
                    stream_mid_a.append(node_idx_1d[m_mid_r])
                if np.any(m_sh_r):
                    k_n = int(np.sum(m_sh_r))
                    stream_sh_i.append(np.full(k_n, i_loc, dtype=np.int32))
                    stream_sh_j.append(np.full(k_n, j_loc, dtype=np.int32))
                    stream_sh_a.append(node_idx_1d[m_sh_r])
                    stream_sh_u.append(u0_arr[p_idx_loc, m_sh_r])
                    stream_sh_v.append(v0_arr[p_idx_loc, m_sh_r])
                    stream_sh_d.append(np.maximum(del_row[m_sh_r], 1e-6))

            if compression in ("adaptive_svd", "ball_p2l_l2p") and lib is not None:
                do_comp = np.ascontiguousarray(
                    [0 if pk == "edge_sharing" else 1 for _, _, pk in c_pairs],
                    dtype=np.int32,
                )
                ref_nrms = np.ascontiguousarray(
                    [float(patch_norms[i]) for i, _, _ in c_pairs],
                    dtype=np.float64,
                )
                out_ranks = np.full(nc, -1, dtype=np.int32)
                if not is_cplx:
                    out_ur = np.empty(nc * uv_stride, dtype=np.float64)
                    out_vr = np.empty(nc * uv_stride, dtype=np.float64)
                    lib.bbq_rrqr_compress_blocks_f64(
                        nc,
                        n_b,
                        max_k_c,
                        float(0.25 * tol),
                        _i32p(do_comp),
                        _f64p(ref_nrms),
                        _f64p(c_re),
                        _i32p(out_ranks),
                        _f64p(out_ur),
                        _f64p(out_vr),
                        self.n_threads,
                    )
                    for p_idx, (i, j, pk) in enumerate(c_pairs):
                        kr = int(out_ranks[p_idx])
                        if kr < 0 or kr * (2 * n_b) >= dense_thresh:
                            add_b = pair_dense_bytes
                            if budget > 0 and stored_bytes + add_b > budget:
                                _route_pair_to_stream(p_idx, i, j)
                                cls_records[pk].append((0, 0, False))
                            else:
                                dense_by_i[i].append((j, c_re[p_idx].copy()))
                                stored_bytes += add_b
                                cls_records[pk].append(
                                    (n_b, c_stor * n_b * n_b, True)
                                )
                        elif kr == 0:
                            cls_records[pk].append((0, 0, False))
                        else:
                            add_b = c_stor * kr * (2 * n_b) * 8
                            if budget > 0 and stored_bytes + add_b > budget:
                                _route_pair_to_stream(p_idx, i, j)
                                cls_records[pk].append((0, 0, False))
                            else:
                                off = p_idx * uv_stride
                                u_f = (
                                    out_ur[off : off + n_b * kr]
                                    .reshape(n_b, kr)
                                    .copy()
                                )
                                v_f = (
                                    out_vr[off : off + kr * n_b]
                                    .reshape(kr, n_b)
                                    .copy()
                                )
                                uv_by_i[i].append((j, u_f, v_f))
                                stored_bytes += add_b
                                cls_records[pk].append(
                                    (kr, c_stor * kr * (2 * n_b), False)
                                )
                else:
                    out_ur = np.empty(nc * uv_stride, dtype=np.float64)
                    out_ui = np.empty(nc * uv_stride, dtype=np.float64)
                    out_vr = np.empty(nc * uv_stride, dtype=np.float64)
                    out_vi = np.empty(nc * uv_stride, dtype=np.float64)
                    lib.bbq_rrqr_compress_blocks_c128(
                        nc,
                        n_b,
                        max_k_c,
                        float(0.25 * tol),
                        _i32p(do_comp),
                        _f64p(ref_nrms),
                        _f64p(c_re),
                        _f64p(c_im),
                        _i32p(out_ranks),
                        _f64p(out_ur),
                        _f64p(out_ui),
                        _f64p(out_vr),
                        _f64p(out_vi),
                        self.n_threads,
                    )
                    for p_idx, (i, j, pk) in enumerate(c_pairs):
                        kr = int(out_ranks[p_idx])
                        if kr < 0 or kr * (2 * n_b) >= dense_thresh:
                            add_b = pair_dense_bytes
                            if budget > 0 and stored_bytes + add_b > budget:
                                _route_pair_to_stream(p_idx, i, j)
                                cls_records[pk].append((0, 0, False))
                            else:
                                blk = c_re[p_idx] + 1j * c_im[p_idx]
                                dense_by_i[i].append((j, blk))
                                stored_bytes += add_b
                                cls_records[pk].append(
                                    (n_b, c_stor * n_b * n_b, True)
                                )
                        elif kr == 0:
                            cls_records[pk].append((0, 0, False))
                        else:
                            add_b = c_stor * kr * (2 * n_b) * 8
                            if budget > 0 and stored_bytes + add_b > budget:
                                _route_pair_to_stream(p_idx, i, j)
                                cls_records[pk].append((0, 0, False))
                            else:
                                off = p_idx * uv_stride
                                u_f = (
                                    out_ur[off : off + n_b * kr]
                                    + 1j * out_ui[off : off + n_b * kr]
                                ).reshape(n_b, kr)
                                v_f = (
                                    out_vr[off : off + kr * n_b]
                                    + 1j * out_vi[off : off + kr * n_b]
                                ).reshape(kr, n_b)
                                uv_by_i[i].append((j, u_f, v_f))
                                stored_bytes += add_b
                                cls_records[pk].append(
                                    (kr, c_stor * kr * (2 * n_b), False)
                                )
            else:
                for p_idx, (i, j, pk) in enumerate(c_pairs):
                    blk = (
                        (c_re[p_idx] + 1j * c_im[p_idx])
                        if is_cplx
                        else c_re[p_idx].copy()
                    )
                    if compression == "dense" or pk == "edge_sharing":
                        add_b = pair_dense_bytes
                        if budget > 0 and stored_bytes + add_b > budget:
                            _route_pair_to_stream(p_idx, i, j)
                            cls_records[pk].append((0, 0, False))
                        else:
                            dense_by_i[i].append((j, blk))
                            stored_bytes += add_b
                            cls_records[pk].append((n_b, c_stor * n_b * n_b, True))
                    else:
                        u_f, v_f, k_r, is_d = _randomized_or_exact_svd_compress(
                            blk,
                            tol=0.25 * tol,
                            ref_norm=float(patch_norms[i]),
                            dense_breakeven=self.dense_breakeven,
                        )
                        if is_d or v_f is None:
                            add_b = pair_dense_bytes
                            if budget > 0 and stored_bytes + add_b > budget:
                                _route_pair_to_stream(p_idx, i, j)
                                cls_records[pk].append((0, 0, False))
                            else:
                                dense_by_i[i].append((j, blk))
                                stored_bytes += add_b
                                cls_records[pk].append(
                                    (n_b, c_stor * n_b * n_b, True)
                                )
                        elif k_r == 0:
                            cls_records[pk].append((0, 0, False))
                        else:
                            add_b = c_stor * k_r * (2 * n_b) * 8
                            if budget > 0 and stored_bytes + add_b > budget:
                                _route_pair_to_stream(p_idx, i, j)
                                cls_records[pk].append((0, 0, False))
                            else:
                                uv_by_i[i].append((j, u_f, v_f))
                                stored_bytes += add_b
                                fl_uv = c_stor * k_r * (2 * n_b)
                                cls_records[pk].append((k_r, fl_uv, False))

        # Pack optional streaming overflow pairs into compact CSR task lists
        if self.n_streaming_near_pairs > 0:
            s_sh_i = (
                np.concatenate(stream_sh_i)
                if stream_sh_i
                else np.empty(0, dtype=np.int32)
            )
            s_sh_a = (
                np.concatenate(stream_sh_a)
                if stream_sh_a
                else np.empty(0, dtype=np.int32)
            )
            s_sh_j = (
                np.concatenate(stream_sh_j)
                if stream_sh_j
                else np.empty(0, dtype=np.int32)
            )
            s_sh_u = (
                np.concatenate(stream_sh_u)
                if stream_sh_u
                else np.empty(0, dtype=np.float64)
            )
            s_sh_v = (
                np.concatenate(stream_sh_v)
                if stream_sh_v
                else np.empty(0, dtype=np.float64)
            )
            s_sh_d = (
                np.concatenate(stream_sh_d)
                if stream_sh_d
                else np.empty(0, dtype=np.float64)
            )
            s_mid_i = (
                np.concatenate(stream_mid_i)
                if stream_mid_i
                else np.empty(0, dtype=np.int32)
            )
            s_mid_a = (
                np.concatenate(stream_mid_a)
                if stream_mid_a
                else np.empty(0, dtype=np.int32)
            )
            s_mid_j = (
                np.concatenate(stream_mid_j)
                if stream_mid_j
                else np.empty(0, dtype=np.int32)
            )
            s_sm_i = (
                np.concatenate(stream_sm_i)
                if stream_sm_i
                else np.empty(0, dtype=np.int32)
            )
            s_sm_a = (
                np.concatenate(stream_sm_a)
                if stream_sm_a
                else np.empty(0, dtype=np.int32)
            )
            s_sm_j = (
                np.concatenate(stream_sm_j)
                if stream_sm_j
                else np.empty(0, dtype=np.int32)
            )
            self._stream_sinh_ptr, sh_p = _pack_csr_row_tasks(
                n_p, s_sh_i, s_sh_a, s_sh_j, s_sh_u, s_sh_v, s_sh_d
            )
            (
                self._stream_sinh_tgt_loc,
                self._stream_sinh_src_pan,
                self._stream_sinh_u0,
                self._stream_sinh_v0,
                self._stream_sinh_del,
            ) = sh_p
            self._stream_mid_ptr, mid_p = _pack_csr_row_tasks(
                n_p, s_mid_i, s_mid_a, s_mid_j
            )
            self._stream_mid_tgt_loc, self._stream_mid_src_pan = mid_p
            self._stream_sm_ptr, sm_p = _pack_csr_row_tasks(
                n_p, s_sm_i, s_sm_a, s_sm_j
            )
            self._stream_sm_tgt_loc, self._stream_sm_src_pan = sm_p
            self._mid_x = np.ascontiguousarray(
                mid_nodes[:, :, 0].ravel(), dtype=np.float64
            )
            self._mid_y = np.ascontiguousarray(
                mid_nodes[:, :, 1].ravel(), dtype=np.float64
            )
            self._mid_z = np.ascontiguousarray(
                mid_nodes[:, :, 2].ravel(), dtype=np.float64
            )
            self._mid_nx = np.ascontiguousarray(
                mid_nrms[:, :, 0].ravel(), dtype=np.float64
            )
            self._mid_ny = np.ascontiguousarray(
                mid_nrms[:, :, 1].ravel(), dtype=np.float64
            )
            self._mid_nz = np.ascontiguousarray(
                mid_nrms[:, :, 2].ravel(), dtype=np.float64
            )
        else:
            empty_i32 = np.empty(0, dtype=np.int32)
            empty_f64 = np.empty(0, dtype=np.float64)
            z_ptr = np.zeros(n_p + 1, dtype=np.int32)
            self._stream_sinh_ptr = z_ptr
            self._stream_sinh_tgt_loc = empty_i32
            self._stream_sinh_src_pan = empty_i32
            self._stream_sinh_u0 = empty_f64
            self._stream_sinh_v0 = empty_f64
            self._stream_sinh_del = empty_f64
            self._stream_mid_ptr = z_ptr
            self._stream_mid_tgt_loc = empty_i32
            self._stream_mid_src_pan = empty_i32
            self._stream_sm_ptr = z_ptr
            self._stream_sm_tgt_loc = empty_i32
            self._stream_sm_src_pan = empty_i32
            self._mid_x = empty_f64
            self._mid_y = empty_f64
            self._mid_z = empty_f64
            self._mid_nx = empty_f64
            self._mid_ny = empty_f64
            self._mid_nz = empty_f64

        # Pack accepted analytic ball_p2l_l2p pairs (ZERO SVD!)
        for i, j, p_ij, pk in bp_accepted:
            bp_by_i[i].append((j, p_ij, pk))

        # Build shared real E_i matrices ONLY for patches that have ball_p2l_l2p
        # pairs
        ball_max_modes = np.zeros(n_p, dtype=np.int32)
        ball_e_off = np.zeros(n_p, dtype=np.int64)
        ball_e_chunks: list[np.ndarray] = []
        e_pos = 0
        bp_ptr = np.zeros(n_p + 1, dtype=np.int32)
        bp_tgt_flat: list[int] = []
        bp_src_flat: list[int] = []
        bp_ord_flat: list[int] = []
        bp_nmodes_flat: list[int] = []
        bp_t_off_flat: list[int] = []
        t_pos = 0

        for i in range(n_p):
            lst = bp_by_i[i]
            if lst:
                max_p_i = max(p_ij for _, p_ij, _ in lst)
                mm_i = (max_p_i + 1) * (max_p_i + 1)
                ball_max_modes[i] = mm_i
                ball_e_off[i] = e_pos
                e_i, _ = eval_bbq_regular_basis(
                    surface.panel_nodes[i] - ball_centers[i][None, :],
                    float(ball_radii[i]),
                    max_p_i,
                    family=spec.family,
                    param=spec.param,
                )
                e_flat = np.ascontiguousarray(e_i.ravel(), dtype=np.float64)
                ball_e_chunks.append(e_flat)
                e_pos += e_flat.size
                # Amortize shared E_i storage fairly across the pairs targeting
                # patch i
                share_e = math.ceil(float(e_flat.size) / float(len(lst)))
                for j, p_ij, pk in lst:
                    nm = (p_ij + 1) * (p_ij + 1)
                    bp_tgt_flat.append(i)
                    bp_src_flat.append(j)
                    bp_ord_flat.append(p_ij)
                    bp_nmodes_flat.append(nm)
                    bp_t_off_flat.append(t_pos)
                    t_pos += nm * n_b
                    cls_records[pk].append((nm, c_stor * nm * n_b + share_e, False))
            bp_ptr[i + 1] = len(bp_src_flat)

        self._ball_max_modes = ball_max_modes
        self._ball_e_off = ball_e_off
        self._ball_e = (
            np.ascontiguousarray(np.concatenate(ball_e_chunks), dtype=np.float64)
            if ball_e_chunks
            else np.empty(0, dtype=np.float64)
        )
        self._bp_ptr = bp_ptr
        self._bp_src = np.ascontiguousarray(bp_src_flat, dtype=np.int32)
        self._bp_nmodes = np.ascontiguousarray(bp_nmodes_flat, dtype=np.int32)
        self._bp_t_off = np.ascontiguousarray(bp_t_off_flat, dtype=np.int64)
        self._bp_tr = np.empty(t_pos, dtype=np.float64)
        self._bp_ti = np.empty(t_pos if is_cplx else 0, dtype=np.float64)

        if len(bp_src_flat) > 0:
            bp_tgt_arr = np.ascontiguousarray(bp_tgt_flat, dtype=np.int32)
            bp_ord_arr = np.ascontiguousarray(bp_ord_flat, dtype=np.int32)
            if lib is not None and not is_cplx:
                lib.bbq_build_p2l_transfers_f64(
                    len(bp_src_flat),
                    n_b,
                    spec.kernel_code,
                    float(spec.param),
                    float(bc.real),
                    float(gc.real),
                    _i32p(bp_tgt_arr),
                    _i32p(self._bp_src),
                    _i32p(bp_ord_arr),
                    _i64p(self._bp_t_off),
                    _f64p(ball_centers),
                    _f64p(ball_radii),
                    _f64p(self._octree._sx),
                    _f64p(self._octree._sy),
                    _f64p(self._octree._sz),
                    _f64p(self._octree._snx),
                    _f64p(self._octree._sny),
                    _f64p(self._octree._snz),
                    _f64p(surface.quad_weights),
                    _f64p(self._bp_tr),
                    self.n_threads,
                )
            elif lib is not None and spec.family == "helmholtz":
                lib.bbq_build_p2l_transfers_c128(
                    len(bp_src_flat),
                    n_b,
                    float(spec.param),
                    float(bc.real),
                    float(bc.imag),
                    float(gc.real),
                    float(gc.imag),
                    _i32p(bp_tgt_arr),
                    _i32p(self._bp_src),
                    _i32p(bp_ord_arr),
                    _i64p(self._bp_t_off),
                    _f64p(ball_centers),
                    _f64p(ball_radii),
                    _f64p(self._octree._sx),
                    _f64p(self._octree._sy),
                    _f64p(self._octree._sz),
                    _f64p(self._octree._snx),
                    _f64p(self._octree._sny),
                    _f64p(self._octree._snz),
                    _f64p(surface.quad_weights),
                    _f64p(self._bp_tr),
                    _f64p(self._bp_ti),
                    self.n_threads,
                )
            else:
                for p_idx in range(len(bp_src_flat)):
                    i = bp_tgt_flat[p_idx]
                    j = bp_src_flat[p_idx]
                    ord_p = bp_ord_flat[p_idx]
                    nm = bp_nmodes_flat[p_idx]
                    off = bp_t_off_flat[p_idx]
                    ov, og = eval_bbq_outgoing_and_grad(
                        surface.panel_nodes[j] - ball_centers[i][None, :],
                        float(ball_radii[i]),
                        ord_p,
                        family=spec.family,
                        param=spec.param,
                    )
                    t_mat = np.zeros((nm, n_b), dtype=dt)
                    if spec.has_sl:
                        t_mat += (gc if is_cplx else float(gc.real)) * (
                            ov.T * surface.panel_weights[j][None, :]
                        )
                    if spec.has_dl:
                        dn = np.sum(
                            og * surface.panel_normals[j][:, None, :], axis=-1
                        )
                        t_mat += (bc if is_cplx else float(bc.real)) * (
                            dn.T * surface.panel_weights[j][None, :]
                        )
                    self._bp_tr[off : off + nm * n_b] = t_mat.real.ravel()
                    if is_cplx:
                        self._bp_ti[off : off + nm * n_b] = t_mat.imag.ravel()

        # Pack Dense CSR arrays directly into contiguous real/imag buffers
        d_ptr = np.zeros(n_p + 1, dtype=np.int32)
        d_src_list: list[int] = []
        n_dense_tot = sum(len(lst) for lst in dense_by_i)
        d_re = np.empty((n_dense_tot, n_b, n_b), dtype=np.float64)
        d_im = (
            np.empty((n_dense_tot, n_b, n_b), dtype=np.float64)
            if is_cplx
            else np.empty(0, dtype=np.float64)
        )
        d_pos = 0
        for i in range(n_p):
            for j, blk in dense_by_i[i]:
                d_src_list.append(j)
                # Store transposed (source-col major) for unit-stride AVX AXPY
                if is_cplx:
                    d_re[d_pos] = np.real(blk).T
                    d_im[d_pos] = np.imag(blk).T
                else:
                    d_re[d_pos] = blk.T
                d_pos += 1
            d_ptr[i + 1] = d_pos
        self._d_ptr = d_ptr
        self._d_src = np.ascontiguousarray(d_src_list, dtype=np.int32)
        self._d_re = d_re
        self._d_im = d_im

        # Pack UV CSR arrays
        uv_ptr = np.zeros(n_p + 1, dtype=np.int32)
        uv_src_l: list[int] = []
        uv_rank_l: list[int] = []
        uv_u_off_l: list[int] = []
        uv_v_off_l: list[int] = []
        uv_u_chunks: list[np.ndarray] = []
        uv_v_chunks: list[np.ndarray] = []
        u_pos = 0
        v_pos = 0
        for i in range(n_p):
            for j, u_f, v_f in uv_by_i[i]:
                k_r = int(u_f.shape[1])
                uv_src_l.append(j)
                uv_rank_l.append(k_r)
                uv_u_off_l.append(u_pos)
                uv_v_off_l.append(v_pos)
                uv_u_chunks.append(np.ascontiguousarray(u_f.ravel(), dtype=dt))
                uv_v_chunks.append(np.ascontiguousarray(v_f.ravel(), dtype=dt))
                u_pos += n_b * k_r
                v_pos += k_r * n_b
            uv_ptr[i + 1] = len(uv_src_l)
        self._uv_ptr = uv_ptr
        self._uv_src = np.ascontiguousarray(uv_src_l, dtype=np.int32)
        self._uv_rank = np.ascontiguousarray(uv_rank_l, dtype=np.int32)
        self._uv_u_off = np.ascontiguousarray(uv_u_off_l, dtype=np.int64)
        self._uv_v_off = np.ascontiguousarray(uv_v_off_l, dtype=np.int64)
        uv_u_all = (
            np.concatenate(uv_u_chunks) if uv_u_chunks else np.empty(0, dtype=dt)
        )
        uv_v_all = (
            np.concatenate(uv_v_chunks) if uv_v_chunks else np.empty(0, dtype=dt)
        )
        self._uv_ur = np.ascontiguousarray(np.real(uv_u_all), dtype=np.float64)
        self._uv_ui = (
            np.ascontiguousarray(np.imag(uv_u_all), dtype=np.float64)
            if is_cplx
            else np.empty(0, dtype=np.float64)
        )
        self._uv_vr = np.ascontiguousarray(np.real(uv_v_all), dtype=np.float64)
        self._uv_vi = (
            np.ascontiguousarray(np.imag(uv_v_all), dtype=np.float64)
            if is_cplx
            else np.empty(0, dtype=np.float64)
        )

        # Release temporary dense/RRQR assembly buffers cleanly (preconditioner
        # and NumPy fallback read directly from packed CSR arrays)
        self._bp_by_i = bp_by_i
        self._build_loopty_hybrid_views()

        # Compute exact per-pair-class diagnostics
        n_nodes = max(surface.n_nodes, 1)
        dense_pair_floats = c_stor * n_b * n_b
        stats_list: list[PairClassCompressionStats] = []
        for pk in ("self", "edge_sharing", "vertex_sharing", "near_non_touching"):
            recs = cls_records[pk]
            if not recs:
                continue
            n_cls = len(recs)
            ranks = [r[0] for r in recs]
            n_fb = sum(1 for r in recs if r[2])
            n_comp = n_cls - n_fb
            stor_fl = sum(r[1] for r in recs)
            dense_eq = n_cls * dense_pair_floats
            stats_list.append(
                PairClassCompressionStats(
                    pair_kind=pk,
                    n_pairs=n_cls,
                    n_compressed_pairs=n_comp,
                    n_dense_fallback_pairs=n_fb,
                    dense_fallback_fraction=float(n_fb) / float(n_cls),
                    median_rank=float(np.median(ranks)),
                    mean_rank=float(np.mean(ranks)),
                    max_rank=int(np.max(ranks)),
                    storage_floats=int(stor_fl),
                    dense_equivalent_floats=int(dense_eq),
                    floats_per_node=float(stor_fl) / float(n_nodes),
                    storage_mb=float(stor_fl * 8 / (1024.0 * 1024.0)),
                    compression_ratio=float(stor_fl) / float(max(dense_eq, 1)),
                )
            )
        self.pair_class_stats: tuple[PairClassCompressionStats, ...] = tuple(
            stats_list
        )

        self.near_storage_floats = int(
            c_stor
            * (
                self._d_re.size
                + self._uv_ur.size
                + self._uv_vr.size
                + self._bp_tr.size
            )
            + self._ball_e.size
        )
        self.dense_near_equivalent_floats = int(
            (n_p + len(all_near_pairs)) * dense_pair_floats
        )
        self.storage_floats = int(
            self.near_storage_floats + self._octree.storage_floats
        )

        # Optional direct far-field evaluator if far_mode == "direct"
        self._direct_far: Any = None
        if far_mode == "direct":
            from volumential.fmm.fast_surface_bie import CompiledFarFieldDirect

            self._direct_far = CompiledFarFieldDirect(
                surface,
                tuple(self._octree.far_panels),
                kernel_family=spec.family,
                param=spec.param,
                beta_dl=spec.beta_dl,
                gamma_sl=spec.gamma_sl,
            )

        self.setup_ms = (time.perf_counter() - t_setup0) * 1e3
        self.last_stats: FastBBQApplyStats | None = None
        self.total_near_apply_ms: float = 0.0
        self.total_far_apply_ms: float = 0.0
        self.total_runtime_near_kernel_evals: int = 0
        self.n_applies: int = 0

    def _build_pair_blocks_numpy(
        self,
        quad_pairs: list[tuple[int, int, PairClassKind]],
        n_sinh: int,
        sinh_pw: float,
        d_sinh_cut: float,
        d_mid_cut: float,
        mid_l1d: np.ndarray,
        mid_nodes: np.ndarray,
        mid_nrms: np.ndarray,
        mid_wts: np.ndarray,
        qp_u0: np.ndarray,
        qp_v0: np.ndarray,
        qp_del: np.ndarray,
        qp_re: np.ndarray,
        qp_im: np.ndarray,
    ) -> None:
        """Pure-NumPy fallback for assembling near-neighbor pair blocks."""
        from volumential.fmm.compressed_bbq import _eval_separable_sinh_row

        surf = self.surface
        q, n_b = surf.quad_order, surf.n_b
        q_mid = mid_l1d.shape[0]
        is_c = self.spec.is_complex
        bc: Any = (
            complex(self.spec.beta_dl)
            if is_c
            else float(complex(self.spec.beta_dl).real)
        )
        gc: Any = (
            complex(self.spec.gamma_sl)
            if is_c
            else float(complex(self.spec.gamma_sl).real)
        )
        dt = np.complex128 if is_c else np.float64

        for p_idx, (i, j, _) in enumerate(quad_pairs):
            blk = np.zeros((n_b, n_b), dtype=dt)
            y_mat = np.ascontiguousarray(surf.panel_nodes[j].reshape(q, q * 3))
            for a in range(n_b):
                del_a = float(qp_del[p_idx, a])
                xa = surf.panel_nodes[i, a : a + 1]
                for coeff, lk in ((bc, "double"), (gc, "single")):
                    if abs(coeff) == 0.0:
                        continue
                    lk_t: Literal["single", "double"] = (
                        "double" if lk == "double" else "single"
                    )
                    ks = BBQKernelSpec(self.spec.family, lk_t, self.spec.param)
                    if del_a >= d_mid_cut:
                        kv = eval_windowed_kernel(
                            xa - surf.panel_nodes[j],
                            surf.panel_normals[j] if lk == "double" else None,
                            ks,
                            part="full",
                        )
                        blk[a] += coeff * (kv * surf.panel_weights[j])
                    elif del_a >= d_sinh_cut:
                        kv = eval_windowed_kernel(
                            xa - mid_nodes[j],
                            mid_nrms[j] if lk == "double" else None,
                            ks,
                            part="full",
                        )
                        kw = (kv * mid_wts[j]).reshape(q_mid, q_mid)
                        blk[a] += coeff * ((mid_l1d.T @ kw) @ mid_l1d).ravel()
                    else:
                        rv, _, _ = _eval_separable_sinh_row(
                            surf.panel_nodes[i, a],
                            y_mat,
                            surf.gl_x,
                            float(qp_u0[p_idx, a]),
                            float(qp_v0[p_idx, a]),
                            max(del_a, 1e-6),
                            ks,
                            part="full",
                            n_pts=n_sinh,
                            panel_width=sinh_pw,
                        )
                        blk[a] += coeff * rv
            qp_re[p_idx] = blk.real
            if is_c:
                qp_im[p_idx] = blk.imag

    def reset_timers(self) -> None:
        """Reset accumulated apply timers and matvec counters."""
        self.total_near_apply_ms = 0.0
        self.total_far_apply_ms = 0.0
        self.total_runtime_near_kernel_evals = 0
        self.n_applies = 0

    def _apply_streaming_near_add(
        self,
        dens: np.ndarray,
        out_r: np.ndarray,
        out_i: np.ndarray | None,
        *,
        nt: int,
    ) -> int:
        """Add on-the-fly streaming overflow near pairs when memory-capped."""
        if self.n_streaming_near_pairs == 0:
            return 0
        surf = self.surface
        n_p, n_b, q = surf.n_panels, surf.n_b, surf.quad_order
        is_c = out_i is not None
        lib = _get_bbq_fast_lib() if self.use_compiled else None
        ke_sinh = np.zeros(1, dtype=np.int64)
        ke_mid = np.zeros(1, dtype=np.int64)
        ke_sm = np.zeros(1, dtype=np.int64)
        sw = dens * surf.quad_weights
        bc = complex(self.spec.beta_dl)
        gc = complex(self.spec.gamma_sl)

        def _upsample_mid(d_pan: np.ndarray) -> np.ndarray:
            grid = d_pan.reshape(n_p, q, q)
            tmp = np.matmul(self._mid_l1d[None, :, :], grid)
            out_u = np.matmul(tmp, self._mid_l1d.T[None, :, :])
            return out_u.reshape(n_p, self._m_mid) * self._mid_weights

        if not is_c and lib is not None:
            d_r = np.ascontiguousarray(dens, dtype=np.float64)
            sw_r = np.ascontiguousarray(sw, dtype=np.float64)
            b_dl = float(bc.real)
            g_sl = float(gc.real)
            if self._stream_sinh_tgt_loc.size > 0:
                lib.bbq_touching_sinh_apply_f64(
                    n_p,
                    q,
                    self._n_sinh,
                    self._sinh_pw,
                    self.spec.kernel_code,
                    float(self.spec.param),
                    b_dl,
                    g_sl,
                    _f64p(surf.gl_x),
                    _f64p(self._bary_w),
                    _f64p(self._gl_n),
                    _f64p(self._gw_n),
                    _i32p(self._stream_sinh_ptr),
                    _i32p(self._stream_sinh_tgt_loc),
                    _i32p(self._stream_sinh_src_pan),
                    _f64p(self._stream_sinh_u0),
                    _f64p(self._stream_sinh_v0),
                    _f64p(self._stream_sinh_del),
                    _f64p(surf.panel_nodes),
                    _f64p(d_r),
                    _f64p(out_r),
                    _i64p(ke_sinh),
                    nt,
                )
            if self._stream_mid_tgt_loc.size > 0:
                mid_sw = np.ascontiguousarray(
                    _upsample_mid(d_r).ravel(), dtype=np.float64
                )
                _loopty_bbq_smooth_rows_apply_f64(
                    n_p,
                    n_b,
                    self._m_mid,
                    self.spec.kernel_code,
                    float(self.spec.param),
                    b_dl,
                    g_sl,
                    _i32p(self._stream_mid_ptr),
                    _i32p(self._stream_mid_tgt_loc),
                    _i32p(self._stream_mid_src_pan),
                    _f64p(self._octree._sx),
                    _f64p(self._octree._sy),
                    _f64p(self._octree._sz),
                    _f64p(self._mid_x),
                    _f64p(self._mid_y),
                    _f64p(self._mid_z),
                    _f64p(self._mid_nx),
                    _f64p(self._mid_ny),
                    _f64p(self._mid_nz),
                    _f64p(mid_sw),
                    _f64p(out_r),
                    _i64p(ke_mid),
                    nt,
                )
            if self._stream_sm_tgt_loc.size > 0:
                _loopty_bbq_smooth_rows_apply_f64(
                    n_p,
                    n_b,
                    n_b,
                    self.spec.kernel_code,
                    float(self.spec.param),
                    b_dl,
                    g_sl,
                    _i32p(self._stream_sm_ptr),
                    _i32p(self._stream_sm_tgt_loc),
                    _i32p(self._stream_sm_src_pan),
                    _f64p(self._octree._sx),
                    _f64p(self._octree._sy),
                    _f64p(self._octree._sz),
                    _f64p(self._octree._sx),
                    _f64p(self._octree._sy),
                    _f64p(self._octree._sz),
                    _f64p(self._octree._snx),
                    _f64p(self._octree._sny),
                    _f64p(self._octree._snz),
                    _f64p(sw_r),
                    _f64p(out_r),
                    _i64p(ke_sm),
                    nt,
                )
            return int(ke_sinh[0] + ke_mid[0] + ke_sm[0])

        if is_c and lib is not None and self.spec.family == "helmholtz":
            assert out_i is not None
            d_c = np.ascontiguousarray(dens, dtype=np.complex128)
            d_r = np.ascontiguousarray(d_c.real, dtype=np.float64)
            d_i = np.ascontiguousarray(d_c.imag, dtype=np.float64)
            sw_c = np.ascontiguousarray(sw, dtype=np.complex128)
            sw_r = np.ascontiguousarray(sw_c.real, dtype=np.float64)
            sw_i = np.ascontiguousarray(sw_c.imag, dtype=np.float64)
            if self._stream_sinh_tgt_loc.size > 0:
                lib.bbq_touching_sinh_apply_c128(
                    n_p,
                    q,
                    self._n_sinh,
                    self._sinh_pw,
                    float(self.spec.param),
                    float(bc.real),
                    float(bc.imag),
                    float(gc.real),
                    float(gc.imag),
                    _f64p(surf.gl_x),
                    _f64p(self._bary_w),
                    _f64p(self._gl_n),
                    _f64p(self._gw_n),
                    _i32p(self._stream_sinh_ptr),
                    _i32p(self._stream_sinh_tgt_loc),
                    _i32p(self._stream_sinh_src_pan),
                    _f64p(self._stream_sinh_u0),
                    _f64p(self._stream_sinh_v0),
                    _f64p(self._stream_sinh_del),
                    _f64p(surf.panel_nodes),
                    _f64p(d_r),
                    _f64p(d_i),
                    _f64p(out_r),
                    _f64p(out_i),
                    _i64p(ke_sinh),
                    nt,
                )
            if self._stream_mid_tgt_loc.size > 0:
                mid_sw = _upsample_mid(d_c).ravel()
                mid_sw_r = np.ascontiguousarray(np.real(mid_sw), dtype=np.float64)
                mid_sw_i = np.ascontiguousarray(np.imag(mid_sw), dtype=np.float64)
                _loopty_bbq_smooth_rows_apply_c128(
                    n_p,
                    n_b,
                    self._m_mid,
                    float(self.spec.param),
                    float(bc.real),
                    float(bc.imag),
                    float(gc.real),
                    float(gc.imag),
                    _i32p(self._stream_mid_ptr),
                    _i32p(self._stream_mid_tgt_loc),
                    _i32p(self._stream_mid_src_pan),
                    _f64p(self._octree._sx),
                    _f64p(self._octree._sy),
                    _f64p(self._octree._sz),
                    _f64p(self._mid_x),
                    _f64p(self._mid_y),
                    _f64p(self._mid_z),
                    _f64p(self._mid_nx),
                    _f64p(self._mid_ny),
                    _f64p(self._mid_nz),
                    _f64p(mid_sw_r),
                    _f64p(mid_sw_i),
                    _f64p(out_r),
                    _f64p(out_i),
                    _i64p(ke_mid),
                    nt,
                )
            if self._stream_sm_tgt_loc.size > 0:
                _loopty_bbq_smooth_rows_apply_c128(
                    n_p,
                    n_b,
                    n_b,
                    float(self.spec.param),
                    float(bc.real),
                    float(bc.imag),
                    float(gc.real),
                    float(gc.imag),
                    _i32p(self._stream_sm_ptr),
                    _i32p(self._stream_sm_tgt_loc),
                    _i32p(self._stream_sm_src_pan),
                    _f64p(self._octree._sx),
                    _f64p(self._octree._sy),
                    _f64p(self._octree._sz),
                    _f64p(self._octree._sx),
                    _f64p(self._octree._sy),
                    _f64p(self._octree._sz),
                    _f64p(self._octree._snx),
                    _f64p(self._octree._sny),
                    _f64p(self._octree._snz),
                    _f64p(sw_r),
                    _f64p(sw_i),
                    _f64p(out_r),
                    _f64p(out_i),
                    _i64p(ke_sm),
                    nt,
                )
            return int(ke_sinh[0] + ke_mid[0] + ke_sm[0])

        # Pure-NumPy streaming fallback
        from volumential.fmm.compressed_bbq import _eval_separable_sinh_row

        dt = np.complex128 if is_c else np.float64
        d_arr = dens.astype(dt, copy=False).reshape(n_p, n_b)
        sw_pan = sw.astype(dt, copy=False).reshape(n_p, n_b)
        mid_sw_pan = _upsample_mid(d_arr)
        b_v: Any = bc if is_c else float(bc.real)
        g_v: Any = gc if is_c else float(gc.real)
        tot_ke = 0
        for i in range(n_p):
            s0 = int(self._stream_sm_ptr[i])
            s1 = int(self._stream_sm_ptr[i + 1])
            for k in range(s0, s1):
                a = int(self._stream_sm_tgt_loc[k])
                j = int(self._stream_sm_src_pan[k])
                xa = surf.panel_nodes[i, a : a + 1]
                val = 0.0 + 0.0j if is_c else 0.0
                for coeff, lk in ((b_v, "double"), (g_v, "single")):
                    if abs(coeff) == 0.0:
                        continue
                    ks = BBQKernelSpec(
                        self.spec.family,
                        "double" if lk == "double" else "single",
                        self.spec.param,
                    )
                    kv = eval_windowed_kernel(
                        xa - surf.panel_nodes[j],
                        surf.panel_normals[j] if lk == "double" else None,
                        ks,
                        part="full",
                    )
                    val += coeff * np.dot(kv, sw_pan[j])
                tot_ke += n_b
                if is_c and out_i is not None:
                    out_r[i * n_b + a] += float(np.real(val))
                    out_i[i * n_b + a] += float(np.imag(val))
                else:
                    out_r[i * n_b + a] += float(np.real(val))
            for k in range(
                int(self._stream_mid_ptr[i]), int(self._stream_mid_ptr[i + 1])
            ):
                a = int(self._stream_mid_tgt_loc[k])
                j = int(self._stream_mid_src_pan[k])
                xa = surf.panel_nodes[i, a : a + 1]
                val = 0.0 + 0.0j if is_c else 0.0
                for coeff, lk in ((b_v, "double"), (g_v, "single")):
                    if abs(coeff) == 0.0:
                        continue
                    ks = BBQKernelSpec(
                        self.spec.family,
                        "double" if lk == "double" else "single",
                        self.spec.param,
                    )
                    kv = eval_windowed_kernel(
                        xa - self._mid_nodes[j],
                        self._mid_nrms[j] if lk == "double" else None,
                        ks,
                        part="full",
                    )
                    val += coeff * np.dot(kv, mid_sw_pan[j])
                tot_ke += self._m_mid
                if is_c and out_i is not None:
                    out_r[i * n_b + a] += float(np.real(val))
                    out_i[i * n_b + a] += float(np.imag(val))
                else:
                    out_r[i * n_b + a] += float(np.real(val))
            for k in range(
                int(self._stream_sinh_ptr[i]), int(self._stream_sinh_ptr[i + 1])
            ):
                a = int(self._stream_sinh_tgt_loc[k])
                j = int(self._stream_sinh_src_pan[k])
                y_mat = np.ascontiguousarray(surf.panel_nodes[j].reshape(q, q * 3))
                val = 0.0 + 0.0j if is_c else 0.0
                for coeff, lk in ((b_v, "double"), (g_v, "single")):
                    if abs(coeff) == 0.0:
                        continue
                    ks = BBQKernelSpec(
                        self.spec.family,
                        "double" if lk == "double" else "single",
                        self.spec.param,
                    )
                    rv, nq_used, _ = _eval_separable_sinh_row(
                        surf.panel_nodes[i, a],
                        y_mat,
                        surf.gl_x,
                        float(self._stream_sinh_u0[k]),
                        float(self._stream_sinh_v0[k]),
                        float(self._stream_sinh_del[k]),
                        ks,
                        part="full",
                        n_pts=self._n_sinh,
                        panel_width=self._sinh_pw,
                    )
                    val += coeff * np.dot(rv, d_arr[j])
                    tot_ke += int(nq_used)
                if is_c and out_i is not None:
                    out_r[i * n_b + a] += float(np.real(val))
                    out_i[i * n_b + a] += float(np.imag(val))
                else:
                    out_r[i * n_b + a] += float(np.real(val))
        return tot_ke

    def _build_loopty_hybrid_views(self) -> None:
        """Build zero-copy Loopty CSR views for dense, UV, and ball-P2L stages."""
        n_p, n_b = self.surface.n_panels, self.surface.n_b
        is_c = self.spec.is_complex

        # 1. Dense CSR views (zero copy; _d_re/_d_im already stored transposed)
        self._d_src_rows = _make_bbq_rows(self._d_ptr, self._d_src)
        self._d_id_rows = _make_bbq_rows(
            self._d_ptr, np.arange(self._d_src.size, dtype=np.int32)
        )
        self._bound_near_plans: dict[
            tuple[bool, bool, bool, bool, bool], tuple[Any, ...]
        ] = {}

        # 2. Low-rank UV mode views (transpose U to unit-stride (r, n_b))
        n_uv_modes = int(np.sum(self._uv_rank)) if self._uv_rank.size > 0 else 0
        self._n_uv_modes = n_uv_modes
        if n_uv_modes > 0:
            uv_mode_src = np.ascontiguousarray(
                np.repeat(self._uv_src, self._uv_rank), dtype=np.int32
            )
            uv_mode_src.setflags(write=False)
            self._uv_mode_src = uv_mode_src
            uv_ut_r = np.empty((n_uv_modes, n_b), dtype=np.float64)
            uv_ut_i = (
                np.empty((n_uv_modes, n_b), dtype=np.float64)
                if is_c
                else np.empty(0, dtype=np.float64)
            )
            uv_m_ptr = np.zeros(n_p + 1, dtype=np.int64)
            pos = 0
            for i in range(n_p):
                us, ue = int(self._uv_ptr[i]), int(self._uv_ptr[i + 1])
                for k in range(us, ue):
                    r = int(self._uv_rank[k])
                    u0 = int(self._uv_u_off[k])
                    uv_ut_r[pos : pos + r] = self._uv_ur[u0 : u0 + n_b * r].reshape(
                        n_b, r
                    ).T
                    if is_c:
                        uv_ut_i[pos : pos + r] = self._uv_ui[
                            u0 : u0 + n_b * r
                        ].reshape(n_b, r).T
                    pos += r
                uv_m_ptr[i + 1] = pos
            self._uv_ut_r = uv_ut_r
            self._uv_ut_i = uv_ut_i
            self._uv_mode_id_rows = _make_bbq_rows(
                uv_m_ptr, np.arange(n_uv_modes, dtype=np.int32)
            )
        else:
            self._uv_mode_src = np.empty(0, dtype=np.int32)
            self._uv_ut_r = np.empty((0, n_b), dtype=np.float64)
            self._uv_ut_i = np.empty((0, n_b), dtype=np.float64)
            self._uv_mode_id_rows = None

        # 3. Shared-ball P2L -> L2P CSR views
        n_bp_rows = (
            int(np.sum(self._bp_nmodes)) if self._bp_nmodes.size > 0 else 0
        )
        self._n_bp_rows = n_bp_rows
        if n_bp_rows > 0:
            bp_row_src = np.ascontiguousarray(
                np.repeat(self._bp_src, self._bp_nmodes), dtype=np.int32
            )
            bp_row_src.setflags(write=False)
            self._bp_row_src = bp_row_src
            loc_panel_ptr = np.zeros(n_p + 1, dtype=np.int64)
            for i in range(n_p):
                bs, be = int(self._bp_ptr[i]), int(self._bp_ptr[i + 1])
                mm = int(self._ball_max_modes[i]) if bs < be else 0
                loc_panel_ptr[i + 1] = loc_panel_ptr[i] + mm
            n_loc_tot = int(loc_panel_ptr[-1])
            self._n_bp_loc = n_loc_tot
            e_t_modes = np.empty((n_loc_tot, n_b), dtype=np.float64)
            loc_row_lists: list[list[int]] = [[] for _ in range(n_loc_tot)]
            row_cursor = 0
            for i in range(n_p):
                bs, be = int(self._bp_ptr[i]), int(self._bp_ptr[i + 1])
                l0 = int(loc_panel_ptr[i])
                l1 = int(loc_panel_ptr[i + 1])
                mm = l1 - l0
                if mm > 0:
                    e0 = int(self._ball_e_off[i])
                    e_t_modes[l0:l1] = self._ball_e[e0 : e0 + n_b * mm].reshape(
                        n_b, mm
                    ).T
                for k in range(bs, be):
                    nm = int(self._bp_nmodes[k])
                    for m in range(nm):
                        loc_row_lists[l0 + m].append(row_cursor + m)
                    row_cursor += nm
            loc_r_ptr = np.zeros(n_loc_tot + 1, dtype=np.int64)
            loc_r_vals = np.empty(n_bp_rows, dtype=np.int32)
            rpos = 0
            for lid in range(n_loc_tot):
                lst = loc_row_lists[lid]
                ln = len(lst)
                loc_r_vals[rpos : rpos + ln] = lst
                rpos += ln
                loc_r_ptr[lid + 1] = rpos
            self._bp_e_t_modes = e_t_modes
            self._bp_l2p_loc_rows = _make_bbq_rows(
                loc_panel_ptr, np.arange(n_loc_tot, dtype=np.int32)
            )
            self._bp_loc_row_ids_rows = _make_bbq_rows(loc_r_ptr, loc_r_vals)
        else:
            self._n_bp_loc = 0
            self._bp_row_src = np.empty(0, dtype=np.int32)
            self._bp_e_t_modes = np.empty((0, n_b), dtype=np.float64)
            self._bp_l2p_loc_rows = None
            self._bp_loc_row_ids_rows = None

    def _get_bound_near_plan(
        self,
        *,
        is_c: bool,
        par_p: bool,
        par_uv: bool,
        par_bp: bool,
        par_loc: bool,
    ) -> tuple[Any, ...]:
        """Return cached zero-overhead bound Loopty near-field execution plan."""
        key = (bool(is_c), bool(par_p), bool(par_uv), bool(par_bp), bool(par_loc))
        plan = self._bound_near_plans.get(key)
        if plan is not None:
            return plan
        n_p, n_b = self.surface.n_panels, self.surface.n_b
        dt_str = "<c16" if is_c else "<f8"
        stages: list[Any] = []
        if not is_c:
            x_re = np.empty((n_p, n_b), dtype=np.float64)
            y_re = np.zeros((n_p, n_b), dtype=np.float64)
            if self._d_src.size > 0:
                stages.append(
                    _surface_bie_kernel(
                        "dense_csr_apply", dt_str, parallel=par_p
                    ).bind(
                        blk_src=self._d_src_rows,
                        blk_id=self._d_id_rows,
                        blocks_t=self._d_re.reshape(-1, n_b, n_b),
                        x=x_re,
                        y=y_re,
                    )
                )
            if self._n_uv_modes > 0:
                z_r = np.empty(self._n_uv_modes, dtype=np.float64)
                stages.append(
                    _surface_bie_kernel("mode_v_proj", dt_str, parallel=par_uv).bind(
                        mode_src=self._uv_mode_src,
                        v_modes=self._uv_vr.reshape(self._n_uv_modes, n_b),
                        x=x_re,
                        z=z_r,
                    )
                )
                stages.append(
                    _surface_bie_kernel(
                        "uv_modes_csr_accum", dt_str, parallel=par_p
                    ).bind(
                        mode_id=self._uv_mode_id_rows,
                        u_t_modes=self._uv_ut_r,
                        z=z_r,
                        y=y_re,
                    )
                )
            if self._n_bp_rows > 0:
                z_bp = np.empty(self._n_bp_rows, dtype=np.float64)
                loc_flat = np.empty(self._n_bp_loc, dtype=np.float64)
                stages.append(
                    _surface_bie_kernel("mode_v_proj", dt_str, parallel=par_bp).bind(
                        mode_src=self._bp_row_src,
                        v_modes=self._bp_tr.reshape(self._n_bp_rows, n_b),
                        x=x_re,
                        z=z_bp,
                    )
                )
                stages.append(
                    _bbq_kernel(
                        "bbq_bp_loc_reduce_csr", dt_str, parallel=par_loc
                    ).bind(
                        row_ids=self._bp_loc_row_ids_rows,
                        z_bp=z_bp,
                        loc_flat=loc_flat,
                    )
                )
                stages.append(
                    _surface_bie_kernel(
                        "uv_modes_csr_accum", "<f8", parallel=par_p
                    ).bind(
                        mode_id=self._bp_l2p_loc_rows,
                        u_t_modes=self._bp_e_t_modes,
                        z=loc_flat,
                        y=y_re,
                    )
                )
            plan = (x_re, None, y_re, None, tuple(stages))
        else:
            x_re = np.empty((n_p, n_b), dtype=np.float64)
            x_im = np.empty((n_p, n_b), dtype=np.float64)
            y_re = np.zeros((n_p, n_b), dtype=np.float64)
            y_im = np.zeros((n_p, n_b), dtype=np.float64)
            if self._d_src.size > 0:
                stages.append(
                    _surface_bie_kernel(
                        "dense_csr_apply", dt_str, parallel=par_p
                    ).bind(
                        blk_src=self._d_src_rows,
                        blk_id=self._d_id_rows,
                        blocks_t_re=self._d_re.reshape(-1, n_b, n_b),
                        blocks_t_im=self._d_im.reshape(-1, n_b, n_b),
                        x_re=x_re,
                        x_im=x_im,
                        y_re=y_re,
                        y_im=y_im,
                    )
                )
            if self._n_uv_modes > 0:
                z_r = np.empty(self._n_uv_modes, dtype=np.float64)
                z_i = np.empty(self._n_uv_modes, dtype=np.float64)
                stages.append(
                    _surface_bie_kernel("mode_v_proj", dt_str, parallel=par_uv).bind(
                        mode_src=self._uv_mode_src,
                        v_modes_re=self._uv_vr.reshape(self._n_uv_modes, n_b),
                        v_modes_im=self._uv_vi.reshape(self._n_uv_modes, n_b),
                        x_re=x_re,
                        x_im=x_im,
                        z_re=z_r,
                        z_im=z_i,
                    )
                )
                stages.append(
                    _surface_bie_kernel(
                        "uv_modes_csr_accum", dt_str, parallel=par_p
                    ).bind(
                        mode_id=self._uv_mode_id_rows,
                        u_t_modes_re=self._uv_ut_r,
                        u_t_modes_im=self._uv_ut_i,
                        z_re=z_r,
                        z_im=z_i,
                        y_re=y_re,
                        y_im=y_im,
                    )
                )
            if self._n_bp_rows > 0:
                z_bp_r = np.empty(self._n_bp_rows, dtype=np.float64)
                z_bp_i = np.empty(self._n_bp_rows, dtype=np.float64)
                loc_r = np.empty(self._n_bp_loc, dtype=np.float64)
                loc_i = np.empty(self._n_bp_loc, dtype=np.float64)
                stages.append(
                    _surface_bie_kernel("mode_v_proj", dt_str, parallel=par_bp).bind(
                        mode_src=self._bp_row_src,
                        v_modes_re=self._bp_tr.reshape(self._n_bp_rows, n_b),
                        v_modes_im=self._bp_ti.reshape(self._n_bp_rows, n_b),
                        x_re=x_re,
                        x_im=x_im,
                        z_re=z_bp_r,
                        z_im=z_bp_i,
                    )
                )
                stages.append(
                    _bbq_kernel(
                        "bbq_bp_loc_reduce_csr", dt_str, parallel=par_loc
                    ).bind(
                        row_ids=self._bp_loc_row_ids_rows,
                        z_bp_re=z_bp_r,
                        z_bp_im=z_bp_i,
                        loc_flat_re=loc_r,
                        loc_flat_im=loc_i,
                    )
                )
                stages.append(
                    _bbq_kernel(
                        "bbq_real_e_complex_l2p_csr", "<f8", parallel=par_p
                    ).bind(
                        loc_id=self._bp_l2p_loc_rows,
                        e_t_modes=self._bp_e_t_modes,
                        loc_re=loc_r,
                        loc_im=loc_i,
                        y_re=y_re,
                        y_im=y_im,
                    )
                )
            plan = (x_re, x_im, y_re, y_im, tuple(stages))
        self._bound_near_plans[key] = plan
        return plan

    def _apply_near_loopty(
        self,
        xr: np.ndarray,
        xi: np.ndarray | None,
        yr: np.ndarray,
        yi: np.ndarray | None,
        nt: int,
    ) -> None:
        """Apply packed dense + UV + shared-ball near blocks via Loopty."""
        n_p, n_b = self.surface.n_panels, self.surface.n_b
        is_c = xi is not None and yi is not None
        par_p = int(nt) != 1 and n_p >= 4
        par_uv = int(nt) != 1 and self._n_uv_modes >= 32
        par_bp = int(nt) != 1 and self._n_bp_rows >= 32
        par_loc = int(nt) != 1 and self._n_bp_loc >= 32
        if (par_p or par_uv or par_bp or par_loc) and int(nt) > 1:
            _set_bbq_omp_threads(int(nt))

        x_re, x_im, y_re, y_im, stages = self._get_bound_near_plan(
            is_c=is_c,
            par_p=par_p,
            par_uv=par_uv,
            par_bp=par_bp,
            par_loc=par_loc,
        )
        np.copyto(x_re, xr.reshape(n_p, n_b))
        if is_c:
            assert xi is not None and yi is not None
            np.copyto(x_im, xi.reshape(n_p, n_b))
        if self._d_src.size == 0:
            y_re.fill(0.0)
            if is_c:
                y_im.fill(0.0)
        for fn in stages:
            fn()
        np.copyto(yr.reshape(n_p, n_b), y_re)
        if is_c:
            assert yi is not None
            np.copyto(yi.reshape(n_p, n_b), y_im)

    def apply_near(
        self,
        density: np.ndarray,
        *,
        n_threads: int | None = None,
    ) -> np.ndarray:
        """Apply only the precomputed hybrid near-field operator (zero kernel
        evals when under memory budget)."""
        nt = self.n_threads if n_threads is None else int(n_threads)
        n_tot = self.surface.n_nodes
        vec = np.asarray(density).reshape(n_tot)
        vec_c = bool(np.iscomplexobj(vec))
        use_loopty = bool(self.use_compiled and native_c_available())
        self._last_stream_kevals = 0

        if not self.spec.is_complex and not vec_c:
            x = np.ascontiguousarray(vec, dtype=np.float64)
            y = np.zeros(n_tot, dtype=np.float64)
            if use_loopty:
                self._apply_near_loopty(x, None, y, None, nt)
            else:
                y = self._apply_near_numpy(x)
            if self.n_streaming_near_pairs > 0:
                self._last_stream_kevals = self._apply_streaming_near_add(
                    x, y, None, nt=nt
                )
            return y

        if not self.spec.is_complex and vec_c:
            yr_part = self.apply_near(
                np.ascontiguousarray(np.real(vec), dtype=np.float64), n_threads=nt
            )
            ke_r = self._last_stream_kevals
            yi_part = self.apply_near(
                np.ascontiguousarray(np.imag(vec), dtype=np.float64), n_threads=nt
            )
            self._last_stream_kevals += ke_r
            return yr_part + 1j * yi_part

        xc = np.ascontiguousarray(vec, dtype=np.complex128)
        xr = np.ascontiguousarray(xc.real, dtype=np.float64)
        xi = np.ascontiguousarray(xc.imag, dtype=np.float64)
        if use_loopty:
            yr = np.zeros(n_tot, dtype=np.float64)
            yi = np.zeros(n_tot, dtype=np.float64)
            self._apply_near_loopty(xr, xi, yr, yi, nt)
            if self.n_streaming_near_pairs > 0:
                self._last_stream_kevals = self._apply_streaming_near_add(
                    xc, yr, yi, nt=nt
                )
            return yr + 1j * yi
        yc = self._apply_near_numpy(xc)
        if self.n_streaming_near_pairs > 0:
            yr = np.ascontiguousarray(np.real(yc), dtype=np.float64)
            yi = np.ascontiguousarray(np.imag(yc), dtype=np.float64)
            self._last_stream_kevals = self._apply_streaming_near_add(
                xc, yr, yi, nt=nt
            )
            return yr + 1j * yi
        return yc

    def _apply_near_numpy(self, vec: np.ndarray) -> np.ndarray:
        """Pure-NumPy fallback for hybrid precomputed near-field apply."""
        n_p, n_b = self.surface.n_panels, self.surface.n_b
        is_c = self.spec.is_complex or bool(np.iscomplexobj(vec))
        dt = np.complex128 if is_c else np.float64
        xp = vec.reshape(n_p, n_b).astype(dt, copy=False)
        yp = np.zeros((n_p, n_b), dtype=dt)
        for i in range(n_p):
            ds, de = int(self._d_ptr[i]), int(self._d_ptr[i + 1])
            for k in range(ds, de):
                j = int(self._d_src[k])
                blk = (
                    self._d_re[k] + 1j * self._d_im[k]
                    if self.spec.is_complex
                    else self._d_re[k]
                )
                yp[i] += xp[j] @ blk
            us, ue = int(self._uv_ptr[i]), int(self._uv_ptr[i + 1])
            for k in range(us, ue):
                j = int(self._uv_src[k])
                kr = int(self._uv_rank[k])
                uo = int(self._uv_u_off[k])
                vo = int(self._uv_v_off[k])
                ur = self._uv_ur[uo : uo + n_b * kr].reshape(n_b, kr)
                vr = self._uv_vr[vo : vo + kr * n_b].reshape(kr, n_b)
                if self.spec.is_complex:
                    u_f = ur + 1j * self._uv_ui[uo : uo + n_b * kr].reshape(n_b, kr)
                    v_f = vr + 1j * self._uv_vi[vo : vo + kr * n_b].reshape(kr, n_b)
                else:
                    u_f, v_f = ur, vr
                yp[i] += u_f @ (v_f @ xp[j])
            bs, be = int(self._bp_ptr[i]), int(self._bp_ptr[i + 1])
            if bs < be:
                mm = int(self._ball_max_modes[i])
                loc = np.zeros(mm, dtype=dt)
                for k in range(bs, be):
                    j = int(self._bp_src[k])
                    nm = int(self._bp_nmodes[k])
                    off = int(self._bp_t_off[k])
                    tr = self._bp_tr[off : off + nm * n_b].reshape(nm, n_b)
                    t_mat = (
                        tr + 1j * self._bp_ti[off : off + nm * n_b].reshape(nm, n_b)
                        if self.spec.is_complex
                        else tr
                    )
                    loc[:nm] += t_mat @ xp[j]
                e_off = int(self._ball_e_off[i])
                e_mat = self._ball_e[e_off : e_off + n_b * mm].reshape(n_b, mm)
                yp[i] += e_mat @ loc
        return yp.reshape(n_p * n_b)

    def apply(
        self,
        density: np.ndarray,
        *,
        n_threads: int | None = None,
    ) -> np.ndarray:
        """Apply ``alpha*I + beta*D + gamma*S`` with zero near-field kernel evals."""
        t_all0 = time.perf_counter()
        nt = self.n_threads if n_threads is None else int(n_threads)
        n_p, n_b, n_tot = (
            self.surface.n_panels,
            self.surface.n_b,
            self.surface.n_nodes,
        )
        vec = np.asarray(density).reshape(n_tot)
        is_c = self.spec.is_complex or bool(np.iscomplexobj(vec))
        lib = _get_bbq_fast_lib() if self.use_compiled else None

        # 1. Precomputed hybrid near-field apply (STRICTLY 0 runtime kernel evals!)
        t_near0 = time.perf_counter()
        out = self.apply_near(vec, n_threads=nt)
        alpha_c = complex(self.spec.alpha)
        if abs(alpha_c) > 0.0:
            a_val: Any = alpha_c if is_c else float(alpha_c.real)
            out = out + a_val * vec
        near_ms = (time.perf_counter() - t_near0) * 1e3

        # 2. Compiled far-field apply
        t_far0 = time.perf_counter()
        far_kevals = 0
        if self.far_mode == "direct" and self._direct_far is not None:
            out = out + self._direct_far.apply(
                vec, n_threads=nt, use_compiled=self.use_compiled
            )
            far_kevals = int(
                sum(len(f) for f in self._octree.far_panels) * n_b * n_b
            )
        elif self._octree.enabled:
            leaf_lr, leaf_li = self._octree.compute_leaf_locals(vec, n_threads=nt)
            panel_lr = np.ascontiguousarray(
                leaf_lr[self._octree.panel_to_leaf], dtype=np.float64
            )
            if not is_c:
                far_out = np.zeros(n_tot, dtype=np.float64)
                if lib is not None:
                    _loopty_bbq_l2p_add_f64(
                        n_p,
                        n_b,
                        self.n_modes,
                        _f64p(self._leaf_reg_mats),
                        _f64p(panel_lr),
                        _f64p(far_out),
                        nt,
                    )
                else:
                    far_out = np.einsum(
                        "bam,bm->ba", self._leaf_reg_mats, panel_lr
                    ).ravel()
                out = out + far_out
            else:
                assert leaf_li is not None
                panel_li = np.ascontiguousarray(
                    leaf_li[self._octree.panel_to_leaf], dtype=np.float64
                )
                far_r = np.zeros(n_tot, dtype=np.float64)
                far_i = np.zeros(n_tot, dtype=np.float64)
                if lib is not None:
                    _loopty_bbq_l2p_add_c128(
                        n_p,
                        n_b,
                        self.n_modes,
                        _f64p(self._leaf_reg_mats),
                        _f64p(panel_lr),
                        _f64p(panel_li),
                        _f64p(far_r),
                        _f64p(far_i),
                        nt,
                    )
                else:
                    far_r = np.einsum(
                        "bam,bm->ba", self._leaf_reg_mats, panel_lr
                    ).ravel()
                    far_i = np.einsum(
                        "bam,bm->ba", self._leaf_reg_mats, panel_li
                    ).ravel()
                out = out + (far_r + 1j * far_i)
        far_ms = (time.perf_counter() - t_far0) * 1e3
        tot_ms = (time.perf_counter() - t_all0) * 1e3

        self.total_near_apply_ms += near_ms
        self.total_far_apply_ms += far_ms
        self.total_runtime_near_kernel_evals += int(self._last_stream_kevals)
        self.n_applies += 1
        self.last_stats = FastBBQApplyStats(
            method=f"hybrid_precompute_bbq_{self.compression}",
            setup_ms=float(self.setup_ms),
            apply_ms=float(tot_ms),
            far_apply_ms=float(far_ms),
            p2l_apply_ms=0.0,
            l2p_apply_ms=0.0,
            singular_apply_ms=0.0,
            near_apply_ms=float(near_ms),
            runtime_near_kernel_evals=int(self._last_stream_kevals),
            runtime_far_kernel_evals=int(far_kevals),
            n_balls=int(n_p),
            ball_order=int(self.ball_order),
            n_modes=int(self.n_modes),
            storage_floats=int(self.storage_floats),
            storage_mb=float(self.storage_floats * 8 / (1024.0 * 1024.0)),
        )
        return out

    def build_two_level_preconditioner(
        self,
        *,
        q_coarse: int = 4,
        use_self_smoother: bool = True,
    ) -> TwoLevelSpectralPreconditioner:
        """Build a two-level spectral coarse-grid preconditioner for this
        operator."""
        return TwoLevelSpectralPreconditioner(
            self,
            q_coarse=q_coarse,
            use_self_smoother=use_self_smoother,
            n_threads=self.n_threads,
            use_compiled=self.use_compiled,
        )

    def solve_gmres(
        self,
        rhs: np.ndarray,
        *,
        preconditioner: TwoLevelSpectralPreconditioner | None = None,
        tol: float = 1e-10,
        restart: int = 50,
        maxiter: int = 200,
        n_threads: int | None = None,
    ) -> FastBBQGMRESResult:
        """Solve ``A x = rhs`` via right-preconditioned GMRES."""
        nt = self.n_threads if n_threads is None else int(n_threads)
        n = self.surface.n_nodes
        is_c = self.spec.is_complex or bool(np.iscomplexobj(rhs))
        dt = np.dtype(np.complex128 if is_c else np.float64)
        b = np.ascontiguousarray(rhs, dtype=dt).reshape(n)
        b_norm = max(float(np.linalg.norm(b)), 1e-30)

        self.reset_timers()
        if preconditioner is not None:
            preconditioner.reset_timers()

        def _matvec(v: np.ndarray) -> np.ndarray:
            if preconditioner is not None:
                v_p = preconditioner.apply(v)
                return self.apply(v_p, n_threads=nt)
            return self.apply(v, n_threads=nt)

        linop = LinearOperator((n, n), matvec=_matvec, dtype=dt)  # pyright: ignore[reportCallIssue]
        history: list[float] = []

        def _cb(pr_norm: float) -> None:
            history.append(float(pr_norm))

        t0 = time.perf_counter()
        y_sol, info = gmres(
            linop,
            b,
            rtol=float(tol),
            atol=0.0,
            restart=int(restart),
            maxiter=int(maxiter),
            callback=_cb,
            callback_type="pr_norm",
        )
        x_sol = (
            preconditioner.apply(y_sol)
            if preconditioner is not None
            else np.asarray(y_sol, dtype=dt)
        )
        gmres_ms = (time.perf_counter() - t0) * 1e3

        near_ms = self.total_near_apply_ms
        far_ms = self.total_far_apply_ms
        n_mv = self.n_applies
        near_kevals = self.total_runtime_near_kernel_evals
        pre_apply_ms = (
            preconditioner.total_apply_ms if preconditioner is not None else 0.0
        )
        pre_setup_ms = preconditioner.setup_ms if preconditioner is not None else 0.0

        r_true = b - self.apply(x_sol, n_threads=nt)
        final_rel = float(np.linalg.norm(r_true) / b_norm)
        return FastBBQGMRESResult(
            converged=(int(info) == 0 and final_rel <= max(10.0 * tol, 1e-12)),
            n_iterations=len(history),
            final_rel_residual=final_rel,
            operator_setup_ms=float(self.setup_ms),
            precond_setup_ms=float(pre_setup_ms),
            gmres_solve_ms=float(gmres_ms),
            total_ms=float(self.setup_ms + pre_setup_ms + gmres_ms),
            near_apply_ms=float(near_ms),
            far_apply_ms=float(far_ms),
            precond_apply_ms=float(pre_apply_ms),
            n_matvecs=int(n_mv),
            total_runtime_near_kernel_evals=int(near_kevals),
            residual_history=tuple(history),
            solution=x_sol,
        )


class TwoLevelSpectralPreconditioner:
    """Two-level spectral coarse-grid preconditioner coupled to
    :class:`HybridPrecomputeBBQ`.

    Uses exact separable 1D :math:`L^2`-orthogonal Legendre restriction and
    prolongation from :mod:`volumential.fmm.fast_surface_bie`, Galerkin-projects
    the precomputed hybrid near-field blocks (dense, adaptive SVD, and analytic
    ball-expansion transfers) onto the coarse grid, assembles the coarse far
    field using compiled C99+OpenMP, factors via dense LU, and optionally
    applies exact per-patch self-block high-frequency smoothing.
    """

    def __init__(
        self,
        op: HybridPrecomputeBBQ,
        *,
        q_coarse: int = 4,
        use_self_smoother: bool = True,
        n_threads: int = 0,
        use_compiled: bool = True,
    ) -> None:
        from volumential.fmm.fast_surface_bie import (
            _assemble_coarse_far_matrix_loopty,
            _pack_far_csr,
            _sample_coarse_patch_geometry,
        )

        t0 = time.perf_counter()
        self.surface = op.surface
        self.spec = op.spec
        self.q_fine = self.surface.quad_order
        self.q_coarse = int(q_coarse)
        self.n_panels = self.surface.n_panels
        self.n_b = self.surface.n_b
        self.n_c = self.q_coarse * self.q_coarse
        self.n_fine_dofs = self.surface.n_nodes
        self.n_coarse_dofs = self.n_panels * self.n_c
        self.use_self_smoother = bool(use_self_smoother)
        self.is_complex = op.spec.is_complex
        dt = np.dtype(np.complex128 if self.is_complex else np.float64)

        self.r_1d, self.p_1d = build_spectral_grid_transfer_1d(
            self.q_fine, self.q_coarse
        )
        r_2d = np.ascontiguousarray(np.kron(self.r_1d, self.r_1d), dtype=np.float64)
        p_2d = np.ascontiguousarray(np.kron(self.p_1d, self.p_1d), dtype=np.float64)

        # 1. Assemble coarse far-field matrix
        c_nodes, c_nrms, c_weights = _sample_coarse_patch_geometry(
            self.surface, self.q_coarse
        )
        far_row_ptr, far_src = _pack_far_csr(tuple(op._octree.far_panels))
        a_coarse = np.zeros((self.n_coarse_dofs, self.n_coarse_dofs), dtype=dt)

        bc = complex(op.spec.beta_dl)
        gc = complex(op.spec.gamma_sl)

        used_loopty = bool(use_compiled) and _assemble_coarse_far_matrix_loopty(
            self.n_panels,
            self.n_c,
            op.spec.family,
            float(op.spec.param),
            bc,
            gc,
            far_row_ptr,
            far_src,
            c_nodes,
            c_nrms,
            c_weights,
            a_coarse,
            n_threads=n_threads,
        )
        if not used_loopty:
            c_pnodes = c_nodes.reshape(self.n_panels, self.n_c, 3)
            c_nr = c_nrms.reshape(self.n_panels, self.n_c, 3)
            c_w = c_weights.reshape(self.n_panels, self.n_c)
            for i in range(self.n_panels):
                f_idx = op._octree.far_panels[i]
                if not f_idx:
                    continue
                f_arr = np.asarray(f_idx, dtype=np.int32)
                diff = (
                    c_pnodes[i][:, None, :]
                    - c_pnodes[f_arr].reshape(-1, 3)[None, :, :]
                )
                k_tot = np.zeros((self.n_c, len(f_idx) * self.n_c), dtype=dt)
                if op.spec.has_dl:
                    k_tot += (
                        bc if self.is_complex else float(bc.real)
                    ) * eval_windowed_kernel(
                        diff,
                        c_nr[f_arr].reshape(-1, 3)[None, :, :],
                        BBQKernelSpec(op.spec.family, "double", op.spec.param),
                        part="full",
                    )
                if op.spec.has_sl:
                    k_tot += (
                        gc if self.is_complex else float(gc.real)
                    ) * eval_windowed_kernel(
                        diff,
                        None,
                        BBQKernelSpec(op.spec.family, "single", op.spec.param),
                        part="full",
                    )
                k_tot *= c_w[f_arr].reshape(-1)[None, :]
                i0, i1 = i * self.n_c, (i + 1) * self.n_c
                for loc_k, j in enumerate(f_idx):
                    j0, j1 = j * self.n_c, (j + 1) * self.n_c
                    a_coarse[i0:i1, j0:j1] = k_tot[
                        :, loc_k * self.n_c : (loc_k + 1) * self.n_c
                    ]

        # 2. Exact Galerkin projection of hybrid near-field blocks into A_coarse
        a_val: Any = (
            complex(op.spec.alpha)
            if self.is_complex
            else float(complex(op.spec.alpha).real)
        )
        diag_idx = np.arange(self.n_coarse_dofs)
        a_coarse[diag_idx, diag_idx] += a_val

        for i in range(self.n_panels):
            i0, i1 = i * self.n_c, (i + 1) * self.n_c
            ds, de = int(op._d_ptr[i]), int(op._d_ptr[i + 1])
            for k in range(ds, de):
                j = int(op._d_src[k])
                j0, j1 = j * self.n_c, (j + 1) * self.n_c
                blk = (
                    op._d_re[k] + 1j * op._d_im[k]
                    if op.spec.is_complex
                    else op._d_re[k]
                )
                a_coarse[i0:i1, j0:j1] += (r_2d @ blk.T) @ p_2d
            us, ue = int(op._uv_ptr[i]), int(op._uv_ptr[i + 1])
            for k in range(us, ue):
                j = int(op._uv_src[k])
                j0, j1 = j * self.n_c, (j + 1) * self.n_c
                kr = int(op._uv_rank[k])
                uo = int(op._uv_u_off[k])
                vo = int(op._uv_v_off[k])
                ur = op._uv_ur[uo : uo + self.n_b * kr].reshape(self.n_b, kr)
                vr = op._uv_vr[vo : vo + kr * self.n_b].reshape(kr, self.n_b)
                if op.spec.is_complex:
                    u_f = ur + 1j * op._uv_ui[uo : uo + self.n_b * kr].reshape(
                        self.n_b, kr
                    )
                    v_f = vr + 1j * op._uv_vi[vo : vo + kr * self.n_b].reshape(
                        kr, self.n_b
                    )
                else:
                    u_f, v_f = ur, vr
                a_coarse[i0:i1, j0:j1] += (r_2d @ u_f) @ (v_f @ p_2d)
            bs, be = int(op._bp_ptr[i]), int(op._bp_ptr[i + 1])
            if bs < be:
                mm = int(op._ball_max_modes[i])
                e_off = int(op._ball_e_off[i])
                e_mat = op._ball_e[e_off : e_off + self.n_b * mm].reshape(
                    self.n_b, mm
                )
                re_i = r_2d @ e_mat
                for k in range(bs, be):
                    j = int(op._bp_src[k])
                    nm = int(op._bp_nmodes[k])
                    t_off = int(op._bp_t_off[k])
                    tr = op._bp_tr[t_off : t_off + nm * self.n_b].reshape(
                        nm, self.n_b
                    )
                    t_mat = (
                        tr
                        + 1j
                        * op._bp_ti[t_off : t_off + nm * self.n_b].reshape(
                            nm, self.n_b
                        )
                        if self.is_complex
                        else tr
                    )
                    j0, j1 = j * self.n_c, (j + 1) * self.n_c
                    a_coarse[i0:i1, j0:j1] += re_i[:, :nm] @ (t_mat @ p_2d)

        # 3. Dense LU factorization of coarse matrix + optional self-block smoother
        self._lu_piv = sla.lu_factor(a_coarse, overwrite_a=True, check_finite=False)
        self._self_inv: np.ndarray | None = None
        if self.use_self_smoother:
            eye_b = np.eye(self.n_b, dtype=dt)[None, :, :]
            d_self = a_val * np.broadcast_to(
                eye_b, (self.n_panels, self.n_b, self.n_b)
            ).copy() + op._self_blocks.astype(dt, copy=False)
            self._self_inv = np.ascontiguousarray(np.linalg.inv(d_self), dtype=dt)
        self._alpha = complex(op.spec.alpha)
        self.setup_ms = (time.perf_counter() - t0) * 1e3
        self.total_apply_ms: float = 0.0
        self.n_applies: int = 0

    def reset_timers(self) -> None:
        """Reset accumulated preconditioner apply time and call counter."""
        self.total_apply_ms = 0.0
        self.n_applies = 0

    def apply(self, r: np.ndarray) -> np.ndarray:
        """Apply the two-level spectral preconditioner ``M^{-1} r``."""
        t0 = time.perf_counter()
        vec = np.asarray(r).reshape(self.n_fine_dofs)
        is_c = self.is_complex or bool(np.iscomplexobj(vec))
        dt = np.complex128 if is_c else np.float64
        v_in = vec.astype(dt, copy=False)

        r_c = restrict_patch_field(v_in, self.r_1d)
        if is_c and not self.is_complex:
            z_c = sla.lu_solve(self._lu_piv, np.real(r_c), check_finite=False) + (
                1j * sla.lu_solve(self._lu_piv, np.imag(r_c), check_finite=False)
            )
        else:
            z_c = sla.lu_solve(self._lu_piv, r_c, check_finite=False)

        z_coarse = prolongate_patch_field(z_c, self.p_1d)
        r_high = v_in - prolongate_patch_field(r_c, self.p_1d)
        if self._self_inv is not None:
            z_high = np.matmul(
                self._self_inv,
                r_high.reshape(self.n_panels, self.n_b, 1),
            ).reshape(self.n_fine_dofs)
        else:
            inv_a: Any = (1.0 / self._alpha) if abs(self._alpha) > 0.0 else 1.0
            if not is_c:
                inv_a = float(complex(inv_a).real)
            z_high = inv_a * r_high

        out = z_coarse + z_high
        self.total_apply_ms += (time.perf_counter() - t0) * 1e3
        self.n_applies += 1
        return out


# ---------------------------------------------------------------------------
# 6. Unified Front-End: FastBBQEvaluator (ball_local | hybrid_precompute | auto)
# ---------------------------------------------------------------------------


def estimate_breakeven_evals(
    surface: IntrinsicPatchSurface,
    spec: FastBBQOperatorSpec,
    *,
    tol: float = 1e-9,
    compression: HybridCompressionMode = "adaptive_svd",
) -> int:
    """Estimate breakeven ``N_apply`` where ``HybridPrecomputeBBQ`` beats
    ``BallLocalExpansionBBQ``.

    Compares the precomputation overhead of assembling near-field blocks once
    in compiled C99+OpenMP against the per-apply cost reduction from replacing
    matrix-free singular/P2L evaluation with zero-kernel-eval hybrid GEMV.
    """
    q = surface.quad_order
    # Empirical + FLOP-modeled crossover: higher q or Helmholtz/Yukawa kernels
    # favor precomputation sooner because kernel evaluation dominates setup.
    base = 4 if spec.family == "laplace" else 3
    if compression == "ball_p2l_l2p":
        base = max(2, base - 1)
    if q >= 10:
        base = max(2, base)
    elif q <= 6:
        base += 1
    if tol <= 1e-9:
        base = max(2, base)
    return int(base)


class FastBBQEvaluator:
    """Unified front-end for high-performance BBQ (Ball + RKE) evaluation.

    Dispatches across:

    - ``mode="ball_local"``: :class:`BallLocalExpansionBBQ` (single-eval
      GIGAQBX-style shared-ball Ball-Expansion-to-Local accelerator),
    - ``mode="target_specific"``: :class:`TargetSpecificBBQ` (single-eval
      ``O(p)`` target-specific addition-theorem BBQ accelerator),
    - ``mode="hybrid_precompute"``: :class:`HybridPrecomputeBBQ` (repeated-eval
      hybrid precompute accelerator with zero runtime near-field kernel evals),
    - ``mode="auto"``: Automatically selects ``"ball_local"`` when
      ``expected_evals < breakeven_evals`` and ``"hybrid_precompute"``
      otherwise.
    """

    def __init__(
        self,
        surface: IntrinsicPatchSurface,
        spec: FastBBQOperatorSpec,
        *,
        mode: FastBBQMode = "auto",
        expected_evals: int = 1,
        tol: float = 1e-9,
        compression: HybridCompressionMode = "adaptive_svd",
        dense_breakeven: float = 0.85,
        ball_order: int | None = None,
        far_mode: FarFieldMode = "fmm",
        max_memory_bytes: int | None = None,
        n_threads: int = 0,
        use_compiled: bool = True,
    ) -> None:
        if mode not in (
            "ball_local",
            "target_specific",
            "hybrid_precompute",
            "auto",
        ):
            raise ValueError(f"Unsupported mode: {mode!r}")
        if int(expected_evals) < 1:
            raise ValueError("expected_evals must be >= 1")
        if max_memory_bytes is not None and int(max_memory_bytes) < 0:
            raise ValueError("max_memory_bytes must be >= 0 or None")

        self.surface = surface
        self.spec = spec
        self.requested_mode: FastBBQMode = mode
        self.expected_evals = int(expected_evals)
        self.memory_budget_bytes: int = (
            default_bbq_memory_budget_bytes()
            if max_memory_bytes is None
            else int(max_memory_bytes)
        )
        self.memory_fallback: bool = False
        self.breakeven_evals = estimate_breakeven_evals(
            surface, spec, tol=tol, compression=compression
        )

        if mode == "auto":
            if self.expected_evals < self.breakeven_evals:
                resolved: Literal[
                    "ball_local", "target_specific", "hybrid_precompute"
                ] = "ball_local"
            elif self.memory_budget_bytes > 0 and (
                _estimate_hybrid_near_bytes(surface, spec, compression=compression)
                > self.memory_budget_bytes
            ):
                resolved = "ball_local"
                self.memory_fallback = True
            else:
                resolved = "hybrid_precompute"
        else:
            resolved = mode
        self.resolved_mode: Literal[
            "ball_local", "target_specific", "hybrid_precompute"
        ] = resolved

        if far_mode not in ("fmm", "direct"):
            raise ValueError(f"Unsupported far_mode: {far_mode!r}")
        if far_mode == "direct" and resolved != "hybrid_precompute":
            raise ValueError(
                "far_mode='direct' is only supported in mode='hybrid_precompute'"
            )

        self.backend: (
            BallLocalExpansionBBQ | TargetSpecificBBQ | HybridPrecomputeBBQ
        )
        if resolved == "ball_local":
            self.backend = BallLocalExpansionBBQ(
                surface,
                spec,
                tol=tol,
                ball_order=ball_order,
                n_threads=n_threads,
                use_compiled=use_compiled,
            )
        elif resolved == "target_specific":
            self.backend = TargetSpecificBBQ(
                surface,
                spec,
                tol=tol,
                ball_order=ball_order,
                n_threads=n_threads,
                use_compiled=use_compiled,
            )
        else:
            self.backend = HybridPrecomputeBBQ(
                surface,
                spec,
                tol=tol,
                compression=compression,
                dense_breakeven=dense_breakeven,
                ball_order=ball_order,
                far_mode=far_mode,
                max_memory_bytes=self.memory_budget_bytes,
                n_threads=n_threads,
                use_compiled=use_compiled,
            )

    @property
    def setup_ms(self) -> float:
        """Setup wall time in milliseconds of the selected backend."""
        return float(self.backend.setup_ms)

    @property
    def last_stats(self) -> FastBBQApplyStats | None:
        """Telemetry recorded by the most recent ``apply()`` call."""
        return self.backend.last_stats

    @property
    def pair_class_stats(self) -> tuple[PairClassCompressionStats, ...]:
        """Per-pair-class storage stats (available in ``hybrid_precompute`` mode)."""
        if isinstance(self.backend, HybridPrecomputeBBQ):
            return self.backend.pair_class_stats
        return ()

    def apply(
        self,
        density: np.ndarray,
        *,
        n_threads: int | None = None,
    ) -> np.ndarray:
        """Evaluate ``alpha*I + beta*D + gamma*S`` on ``density``."""
        return self.backend.apply(density, n_threads=n_threads)


# ---------------------------------------------------------------------------
# 7. Honest Compiled C99+OpenMP Baselines (QBX and Polar-Duffy)
# ---------------------------------------------------------------------------


class CompiledQBXBaseline:
    """Honest compiled C99+OpenMP ``O(p)`` Target-Specific QBX (TSQBX) baseline.

    Implements Siegel-Tornberg / Wala-Kloeckner ``O(p)`` Target-Specific QBX:
    constructs curvature-safe exterior one-sided expansion centers
    ``c_a^+ = x_a + r_a n_a`` for every target node, evaluates upsampled
    touching-panel contributions via the compiled C99+OpenMP ``O(p)`` Legendre
    addition-theorem kernel (collapsing ``(p + 1)^2`` spherical harmonics into
    a 1D ``p + 1`` recurrence), sums native-node smooth List-1 non-touching
    panels directly, couples with the matched compiled Octree FMM far field,
    and applies the exact exterior-limit jump correction
    (``-0.5 * beta_dl * sigma``) to recover the principal-value BIE operator.
    """

    def __init__(
        self,
        surface: IntrinsicPatchSurface,
        spec: FastBBQOperatorSpec,
        *,
        tol: float = 1e-9,
        order_qbx: int | None = None,
        q_up: int | None = None,
        radius_factor: float = 0.40,
        n_threads: int = 0,
        use_compiled: bool = True,
    ) -> None:
        t0 = time.perf_counter()
        self.surface = surface
        self.spec = spec
        self.tol = float(tol)
        self.n_threads = int(n_threads)
        self.order_qbx = (
            _select_ball_order(tol) if order_qbx is None else int(order_qbx)
        )
        self.use_compiled = _can_use_compiled(
            surface, self.order_qbx, bool(use_compiled)
        )
        q = surface.quad_order
        self.q_up = (
            max(2 * q + 10, 32 if tol <= 5e-9 else 24) if q_up is None else int(q_up)
        )
        self.m_up = self.q_up * self.q_up

        # Matched FMM octree for well-separated far field
        self._octree = _CompiledOctreeFarField(
            surface,
            spec,
            tol=tol,
            order_fmm=self.order_qbx,
            n_threads=self.n_threads,
            use_compiled=self.use_compiled,
        )

        # Upsampled geometry for near panels (self + List-1)
        (
            self._up_l1d,
            up_nodes,
            up_nrms,
            up_wts,
        ) = _build_panel_upsampling_geometry(surface, self.q_up)
        self._ux = np.ascontiguousarray(up_nodes[:, :, 0].ravel(), dtype=np.float64)
        self._uy = np.ascontiguousarray(up_nodes[:, :, 1].ravel(), dtype=np.float64)
        self._uz = np.ascontiguousarray(up_nodes[:, :, 2].ravel(), dtype=np.float64)
        self._up_nx = np.ascontiguousarray(
            up_nrms[:, :, 0].ravel(), dtype=np.float64
        )
        self._up_ny = np.ascontiguousarray(
            up_nrms[:, :, 1].ravel(), dtype=np.float64
        )
        self._up_nz = np.ascontiguousarray(
            up_nrms[:, :, 2].ravel(), dtype=np.float64
        )
        self._up_weights = np.ascontiguousarray(up_wts, dtype=np.float64)

        # Build target-grouped touching panel list for upsampled QBX P2L
        # and native-node smooth List-1 non-touching panel list (fair GIGAQBX split!)
        n_p, n_b, n_tot = surface.n_panels, surface.n_b, surface.n_nodes
        near_ptr = np.zeros(n_tot + 1, dtype=np.int32)
        near_panels_list: list[int] = []
        sm_ptr = np.zeros(n_p + 1, dtype=np.int32)
        sm_tgt_loc: list[int] = []
        sm_src_pan: list[int] = []
        qbx_rad = np.empty(n_tot, dtype=np.float64)
        for i in range(n_p):
            touch_i = sorted({i, *surface.touching_neighbors[i]})
            touch_set = set(touch_i)
            for j in self._octree.near_panels[i]:
                if j not in touch_set:
                    for a in range(n_b):
                        sm_tgt_loc.append(a)
                        sm_src_pan.append(j)
            sm_ptr[i + 1] = len(sm_tgt_loc)

            r_cand = float(radius_factor) * float(surface.panel_widths[i])
            chk_pts = surface.panel_nodes[touch_i].reshape(-1, 3)
            for a in range(n_b):
                t_idx = i * n_b + a
                xt = surface.panel_nodes[i, a]
                nt_v = surface.panel_normals[i, a]
                r_use = r_cand
                for _ in range(6):
                    c_try = xt + r_use * nt_v
                    d_min = float(
                        np.min(np.linalg.norm(chk_pts - c_try[None, :], axis=-1))
                    )
                    if d_min >= 0.96 * r_use:
                        break
                    r_use *= 0.72
                qbx_rad[t_idx] = max(r_use, 0.05 * float(surface.panel_widths[i]))
                near_panels_list.extend(touch_i)
                near_ptr[t_idx + 1] = len(near_panels_list)

        nodes = surface.nodes
        nrms = surface.normals
        centers = nodes + qbx_rad[:, None] * nrms
        self._tx = np.ascontiguousarray(nodes[:, 0], dtype=np.float64)
        self._ty = np.ascontiguousarray(nodes[:, 1], dtype=np.float64)
        self._tz = np.ascontiguousarray(nodes[:, 2], dtype=np.float64)
        self._cx = np.ascontiguousarray(centers[:, 0], dtype=np.float64)
        self._cy = np.ascontiguousarray(centers[:, 1], dtype=np.float64)
        self._cz = np.ascontiguousarray(centers[:, 2], dtype=np.float64)
        self._rad = np.ascontiguousarray(qbx_rad, dtype=np.float64)
        self._near_ptr = near_ptr
        self._near_panels = np.ascontiguousarray(near_panels_list, dtype=np.int32)
        self._sm_ptr = sm_ptr
        self._sm_tgt_loc = np.ascontiguousarray(sm_tgt_loc, dtype=np.int32)
        self._sm_src_pan = np.ascontiguousarray(sm_src_pan, dtype=np.int32)
        self.setup_ms = (time.perf_counter() - t0) * 1e3
        self.last_apply_ms: float = 0.0

    def apply(
        self,
        density: np.ndarray,
        *,
        n_threads: int | None = None,
    ) -> np.ndarray:
        """Apply the one-sided compiled C99+OpenMP QBX baseline."""
        t0 = time.perf_counter()
        nt = self.n_threads if n_threads is None else int(n_threads)
        surf = self.surface
        n_p, q, n_b, n_tot = surf.n_panels, surf.quad_order, surf.n_b, surf.n_nodes
        dens = np.asarray(density).reshape(n_tot)
        is_c = self.spec.is_complex or bool(np.iscomplexobj(dens))
        lib = _get_bbq_fast_lib() if self.use_compiled else None

        # Upsample density to q_up x q_up via separable 1D BLAS
        grid = dens.reshape(n_p, q, q)
        usw = (
            np.matmul(
                np.matmul(self._up_l1d[None, :, :], grid), self._up_l1d.T[None, :, :]
            ).reshape(n_p, self.m_up)
            * self._up_weights
        ).ravel()
        sw = dens * surf.quad_weights

        out_r = np.zeros(n_tot, dtype=np.float64)
        out_i = np.zeros(n_tot, dtype=np.float64) if is_c else None

        # 1. Matched FMM far field
        leaf_lr, leaf_li = self._octree.compute_leaf_locals(dens, n_threads=nt)
        self._octree.evaluate_leaf_locals_at_nodes(
            leaf_lr, leaf_li, out_r, out_i, n_threads=nt
        )

        # 2. Native-node smooth List-1 non-touching panels + upsampled touching QBX
        # P2L
        bc = complex(self.spec.beta_dl)
        gc = complex(self.spec.gamma_sl)
        ke_dummy = np.zeros(1, dtype=np.int64)
        if not is_c:
            usw_r = np.ascontiguousarray(usw, dtype=np.float64)
            sw_r = np.ascontiguousarray(sw, dtype=np.float64)
            if lib is not None:
                if self._sm_tgt_loc.size > 0:
                    _loopty_bbq_smooth_rows_apply_f64(
                        n_p,
                        n_b,
                        n_b,
                        self.spec.kernel_code,
                        float(self.spec.param),
                        float(bc.real),
                        float(gc.real),
                        _i32p(self._sm_ptr),
                        _i32p(self._sm_tgt_loc),
                        _i32p(self._sm_src_pan),
                        _f64p(self._tx),
                        _f64p(self._ty),
                        _f64p(self._tz),
                        _f64p(self._tx),
                        _f64p(self._ty),
                        _f64p(self._tz),
                        _f64p(self._octree._snx),
                        _f64p(self._octree._sny),
                        _f64p(self._octree._snz),
                        _f64p(sw_r),
                        _f64p(out_r),
                        _i64p(ke_dummy),
                        nt,
                    )
                lib.bbq_target_specific_addthm_f64(
                    n_tot,
                    self.m_up,
                    self.order_qbx,
                    self.spec.kernel_code,
                    float(self.spec.param),
                    float(bc.real),
                    float(gc.real),
                    _f64p(self._tx),
                    _f64p(self._ty),
                    _f64p(self._tz),
                    _f64p(self._cx),
                    _f64p(self._cy),
                    _f64p(self._cz),
                    _i32p(self._near_ptr),
                    _i32p(self._near_panels),
                    _f64p(self._ux),
                    _f64p(self._uy),
                    _f64p(self._uz),
                    _f64p(self._up_nx),
                    _f64p(self._up_ny),
                    _f64p(self._up_nz),
                    _f64p(usw_r),
                    _f64p(out_r),
                    _i64p(ke_dummy),
                    nt,
                )
            else:
                if self._sm_tgt_loc.size > 0:
                    sw_pan = sw_r.reshape(n_p, n_b)
                    for i in range(n_p):
                        s0, s1 = int(self._sm_ptr[i]), int(self._sm_ptr[i + 1])
                        if s0 >= s1:
                            continue
                        src_pans = np.unique(self._sm_src_pan[s0:s1])
                        s_pts = surf.panel_nodes[src_pans].reshape(-1, 3)
                        s_nrm = surf.panel_normals[src_pans].reshape(-1, 3)
                        s_wt = sw_pan[src_pans].ravel()
                        diff = surf.panel_nodes[i][:, None, :] - s_pts[None, :, :]
                        val_sm = np.zeros(n_b, dtype=np.float64)
                        if self.spec.has_dl:
                            kd = eval_windowed_kernel(
                                diff,
                                s_nrm[None, :, :],
                                BBQKernelSpec(
                                    self.spec.family, "double", self.spec.param
                                ),
                                part="full",
                            )
                            val_sm += float(bc.real) * (kd @ s_wt).real
                        if self.spec.has_sl:
                            ks = eval_windowed_kernel(
                                diff,
                                None,
                                BBQKernelSpec(
                                    self.spec.family, "single", self.spec.param
                                ),
                                part="full",
                            )
                            val_sm += float(gc.real) * (ks @ s_wt).real
                        out_r[i * n_b : (i + 1) * n_b] += val_sm
                centers_all = np.column_stack([self._cx, self._cy, self._cz])
                up_pts = np.column_stack([self._ux, self._uy, self._uz]).reshape(
                    n_p, self.m_up, 3
                )
                up_nrm = np.column_stack(
                    [self._up_nx, self._up_ny, self._up_nz]
                ).reshape(n_p, self.m_up, 3)
                usw_pan = usw_r.reshape(n_p, self.m_up)
                for i in range(n_p):
                    ps = int(self._near_ptr[i * n_b])
                    pe = int(self._near_ptr[i * n_b + 1])
                    pans = self._near_panels[ps:pe]
                    out_r[i * n_b : (i + 1) * n_b] += np.real(
                        _eval_addthm_numpy_pair(
                            surf.panel_nodes[i],
                            centers_all[i * n_b : (i + 1) * n_b],
                            up_pts[pans].reshape(-1, 3),
                            up_nrm[pans].reshape(-1, 3),
                            usw_pan[pans].ravel(),
                            self.spec,
                            self.order_qbx,
                        )
                    )
            # Exterior limit jump correction: D^PV = D^+ - 0.5 * sigma
            corr = float(complex(self.spec.alpha).real) - 0.5 * float(bc.real)
            out_r += corr * dens.astype(np.float64, copy=False)
            self.last_apply_ms = (time.perf_counter() - t0) * 1e3
            return out_r

        assert out_i is not None
        usw_c = np.ascontiguousarray(usw, dtype=np.complex128)
        usw_r = np.ascontiguousarray(usw_c.real, dtype=np.float64)
        usw_i = np.ascontiguousarray(usw_c.imag, dtype=np.float64)
        sw_c = np.ascontiguousarray(sw, dtype=np.complex128)
        sw_r = np.ascontiguousarray(sw_c.real, dtype=np.float64)
        sw_i = np.ascontiguousarray(sw_c.imag, dtype=np.float64)
        if lib is not None and self.spec.family == "helmholtz":
            if self._sm_tgt_loc.size > 0:
                _loopty_bbq_smooth_rows_apply_c128(
                    n_p,
                    n_b,
                    n_b,
                    float(self.spec.param),
                    float(bc.real),
                    float(bc.imag),
                    float(gc.real),
                    float(gc.imag),
                    _i32p(self._sm_ptr),
                    _i32p(self._sm_tgt_loc),
                    _i32p(self._sm_src_pan),
                    _f64p(self._tx),
                    _f64p(self._ty),
                    _f64p(self._tz),
                    _f64p(self._tx),
                    _f64p(self._ty),
                    _f64p(self._tz),
                    _f64p(self._octree._snx),
                    _f64p(self._octree._sny),
                    _f64p(self._octree._snz),
                    _f64p(sw_r),
                    _f64p(sw_i),
                    _f64p(out_r),
                    _f64p(out_i),
                    _i64p(ke_dummy),
                    nt,
                )
            lib.bbq_target_specific_addthm_c128(
                n_tot,
                self.m_up,
                self.order_qbx,
                float(self.spec.param),
                float(bc.real),
                float(bc.imag),
                float(gc.real),
                float(gc.imag),
                _f64p(self._tx),
                _f64p(self._ty),
                _f64p(self._tz),
                _f64p(self._cx),
                _f64p(self._cy),
                _f64p(self._cz),
                _i32p(self._near_ptr),
                _i32p(self._near_panels),
                _f64p(self._ux),
                _f64p(self._uy),
                _f64p(self._uz),
                _f64p(self._up_nx),
                _f64p(self._up_ny),
                _f64p(self._up_nz),
                _f64p(usw_r),
                _f64p(usw_i),
                _f64p(out_r),
                _f64p(out_i),
                _i64p(ke_dummy),
                nt,
            )
        else:
            if self._sm_tgt_loc.size > 0:
                sw_pan_c = sw_c.reshape(n_p, n_b)
                for i in range(n_p):
                    s0, s1 = int(self._sm_ptr[i]), int(self._sm_ptr[i + 1])
                    if s0 >= s1:
                        continue
                    src_pans = np.unique(self._sm_src_pan[s0:s1])
                    s_pts = surf.panel_nodes[src_pans].reshape(-1, 3)
                    s_nrm = surf.panel_normals[src_pans].reshape(-1, 3)
                    s_wt = sw_pan_c[src_pans].ravel()
                    diff = surf.panel_nodes[i][:, None, :] - s_pts[None, :, :]
                    val_sm_c = np.zeros(n_b, dtype=np.complex128)
                    if self.spec.has_dl:
                        kd = eval_windowed_kernel(
                            diff,
                            s_nrm[None, :, :],
                            BBQKernelSpec(
                                self.spec.family, "double", self.spec.param
                            ),
                            part="full",
                        )
                        val_sm_c += bc * (kd @ s_wt)
                    if self.spec.has_sl:
                        ks = eval_windowed_kernel(
                            diff,
                            None,
                            BBQKernelSpec(
                                self.spec.family, "single", self.spec.param
                            ),
                            part="full",
                        )
                        val_sm_c += gc * (ks @ s_wt)
                    out_r[i * n_b : (i + 1) * n_b] += val_sm_c.real
                    out_i[i * n_b : (i + 1) * n_b] += val_sm_c.imag
            centers_all = np.column_stack([self._cx, self._cy, self._cz])
            up_pts = np.column_stack([self._ux, self._uy, self._uz]).reshape(
                n_p, self.m_up, 3
            )
            up_nrm = np.column_stack(
                [self._up_nx, self._up_ny, self._up_nz]
            ).reshape(n_p, self.m_up, 3)
            usw_pan = usw_c.reshape(n_p, self.m_up)
            for i in range(n_p):
                ps = int(self._near_ptr[i * n_b])
                pe = int(self._near_ptr[i * n_b + 1])
                pans = self._near_panels[ps:pe]
                val_c = _eval_addthm_numpy_pair(
                    surf.panel_nodes[i],
                    centers_all[i * n_b : (i + 1) * n_b],
                    up_pts[pans].reshape(-1, 3),
                    up_nrm[pans].reshape(-1, 3),
                    usw_pan[pans].ravel(),
                    self.spec,
                    self.order_qbx,
                )
                out_r[i * n_b : (i + 1) * n_b] += np.real(val_c)
                out_i[i * n_b : (i + 1) * n_b] += np.imag(val_c)
        corr_c = complex(self.spec.alpha) - 0.5 * bc
        res = (out_r + 1j * out_i) + corr_c * dens.astype(np.complex128, copy=False)
        self.last_apply_ms = (time.perf_counter() - t0) * 1e3
        return res


class CompiledPolarDuffyReference:
    """Honest compiled C99+OpenMP uncompressed Polar-Duffy reference evaluator.

    Evaluates self-patch polar-sinh Duffy and near-panel sinh-radial Duffy
    quadrature directly on all near pairs (without Ball-Expansion-to-Local
    acceleration or low-rank compression), coupled with the matched compiled
    Octree FMM far field.  Supports both single-evaluation (``precompute=False``)
    and dense-precomputed (``precompute=True``) modes.
    """

    def __init__(
        self,
        surface: IntrinsicPatchSurface,
        spec: FastBBQOperatorSpec,
        *,
        tol: float = 1e-9,
        precompute: bool = True,
        n_threads: int = 0,
        use_compiled: bool = True,
    ) -> None:
        self.surface = surface
        self.spec = spec
        self.tol = float(tol)
        self.precompute = bool(precompute)
        self.n_threads = int(n_threads)
        self.use_compiled = bool(use_compiled)

        if self.precompute:
            # Dense precomputed near field (all self + List-1 near blocks dense!)
            self._impl: HybridPrecomputeBBQ | BallLocalExpansionBBQ = (
                HybridPrecomputeBBQ(
                    surface,
                    spec,
                    tol=tol,
                    compression="dense",
                    n_threads=n_threads,
                    use_compiled=use_compiled,
                )
            )
        else:
            # Matrix-free single-eval with P2L disabled (p2l_ratio_cutoff = 0.0 ->
            # all List-1 direct/sinh!)
            self._impl = BallLocalExpansionBBQ(
                surface,
                spec,
                tol=tol,
                p2l_ratio_cutoff=0.0,
                n_threads=n_threads,
                use_compiled=use_compiled,
            )
        self.setup_ms = float(self._impl.setup_ms)
        self.storage_floats = int(self._impl.storage_floats)
        self.last_apply_ms: float = 0.0

    def apply(
        self,
        density: np.ndarray,
        *,
        n_threads: int | None = None,
    ) -> np.ndarray:
        """Apply the compiled C99+OpenMP uncompressed Polar-Duffy reference."""
        t0 = time.perf_counter()
        out = self._impl.apply(density, n_threads=n_threads)
        self.last_apply_ms = (time.perf_counter() - t0) * 1e3
        return out
