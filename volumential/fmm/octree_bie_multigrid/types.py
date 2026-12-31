# SPDX-License-Identifier: MIT
"""Configuration, kernel specs, level containers, and result dataclasses."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Literal

import numpy as np
from scipy import (
    linalg as sla,
    sparse as sps,
)

from volumential.fmm._omg_bie_kernels import (
    _DUMMY_F64 as _MG_DUMMY_F64,
    _DUMMY_I32 as _MG_DUMMY_I32,
    _DUMMY_I64 as _MG_DUMMY_I64,
)
from volumential.fmm.nonclassical_pde_fmm import (
    NonClassicalPDESpec,
    make_anisotropic_diffusion_pde,
)


MGKernelFamily = Literal[
    "laplace", "yukawa", "helmholtz", "anisotropic_diffusion", "stokes",
    "navier_elasticity",
]
OperatorOrder = Literal[-1, 0, 1]
CycleType = Literal["V", "W"]
CycleMode = Literal["vcycle", "wcycle", "symmetric_vcycle", "symmetric_wcycle",
    "bpx"]
SmootherMode = Literal[
    "block_jacobi", "damped_jacobi", "jacobi", "vertex_sheet_block",
    "overlapping_schwarz", "list1_strong_coupling", "sym_gauss_seidel",
]
BasisMode = Literal["box_legendre", "box_l2", "trilinear_hat"]
StrongCouplingNorm = Literal["spectral", "frobenius"]
SchwarzVariant = Literal["auto", "as", "ras"]
SheetSplitMode = bool | Literal["auto", "topology", "normal"]
TopLevelMode = Literal["additive", "multiplicative"]
List2BuildMode = Literal["skeleton", "exact_galerkin"]
MatvecBackendMode = Literal["auto", "dense", "direct", "fmm"]

_VALID_MG_FAMILIES: frozenset[str] = frozenset(
    {"laplace", "yukawa", "helmholtz", "anisotropic_diffusion", "stokes",
    "navier_elasticity"}
)
_VECTOR_MG_FAMILIES: frozenset[str] = frozenset({"stokes", "navier_elasticity"})
_VALID_CYCLE_MODES: frozenset[str] = frozenset(
    {"vcycle", "wcycle", "symmetric_vcycle", "symmetric_wcycle", "bpx"}
)
_SPD_CYCLE_MODES: frozenset[str] = frozenset(
    {"bpx", "symmetric_vcycle", "symmetric_wcycle"}
)
_VALID_SMOOTHER_MODES: frozenset[str] = frozenset(
    {
        "block_jacobi", "damped_jacobi", "jacobi", "vertex_sheet_block",
        "overlapping_schwarz", "list1_strong_coupling", "sym_gauss_seidel",
    }
)
_VALID_BASIS_MODES: frozenset[str] = frozenset(
    {"box_legendre", "box_l2", "trilinear_hat"}
)
_VALID_STRONG_NORMS: frozenset[str] = frozenset({"spectral", "frobenius"})
_VALID_SCHWARZ_VARIANTS: frozenset[str] = frozenset({"auto", "as", "ras"})
_VALID_SHEET_SPLIT_STRS: frozenset[str] = frozenset({"auto", "topology", "normal"})


def _mg_arr_f64(arr: np.ndarray | None) -> np.ndarray:
    """Return a C-contiguous ``float64`` array (or dummy buffer when ``None``)."""
    return _MG_DUMMY_F64 if (arr is None
        or arr.size == 0) else np.ascontiguousarray(arr, dtype=np.float64)


def _mg_arr_val(arr: np.ndarray | None, is_complex: bool) -> np.ndarray:
    """Return a C-contiguous ``float64`` or ``complex128`` array (or dummy)."""
    if not is_complex:
        return _mg_arr_f64(arr)
    return np.zeros(1,
        dtype=np.complex128) if (arr is None
        or arr.size == 0) else np.ascontiguousarray(arr, dtype=np.complex128)


def _mg_arr_i64(arr: np.ndarray | None) -> np.ndarray:
    """Return a C-contiguous ``int64`` array (or dummy buffer when ``None``)."""
    return _MG_DUMMY_I64 if (arr is None
        or arr.size == 0) else np.ascontiguousarray(arr, dtype=np.int64)


def _mg_arr_i32(arr: np.ndarray | None) -> np.ndarray:
    """Return a C-contiguous ``int32`` array (or dummy buffer when ``None``)."""
    return _MG_DUMMY_I32 if (arr is None
        or arr.size == 0) else np.ascontiguousarray(arr, dtype=np.int32)


@dataclass(frozen=True)
class MultigridKernelSpec:
    """Unified 2D/3D scalar & vector kernel spec for :class:`OctreeBIEMultigrid`."""

    family: MGKernelFamily = "laplace"
    dim: Literal[2, 3] = 3
    param: float = 0.0
    aniso_pde: NonClassicalPDESpec | None = None
    viscosity: float = 1.0
    shear_modulus: float = 1.0
    poisson_ratio: float = 0.3

    def __post_init__(self) -> None:
        if self.family not in _VALID_MG_FAMILIES:
            raise ValueError(f"Unsupported kernel family: {self.family!r}")
        if self.dim not in (2, 3):
            raise ValueError(f"dim must be 2 or 3, got {self.dim!r}")
        if self.family in ("yukawa", "helmholtz") and self.param <= 0.0:
            raise ValueError(f"{self.family} kernel requires param > 0")
        if self.family == "anisotropic_diffusion" and self.aniso_pde is not None:
            m_inv = self.aniso_pde.metric_inv
            if m_inv is not None and m_inv.shape != (self.dim, self.dim):
                raise ValueError(
                    f"aniso_pde.metric_inv shape {m_inv.shape} != "
                    f"({self.dim}, {self.dim})"
                )
        if self.family == "stokes" and self.viscosity <= 0.0:
            raise ValueError(f"viscosity must be > 0, got {self.viscosity!r}")
        if self.family == "navier_elasticity":
            if self.shear_modulus <= 0.0:
                raise ValueError(
                    f"shear_modulus must be > 0, got {self.shear_modulus!r}")
            if not (-1.0 < float(self.poisson_ratio) < 0.5):
                raise ValueError(
                    f"poisson_ratio must lie in (-1, 0.5), "
                    f"got {self.poisson_ratio!r}"
                )

    @property
    def n_components(self) -> int:
        """Number of coupled PDE solution components per spatial node."""
        return int(self.dim) if self.family in _VECTOR_MG_FAMILIES else 1

    @property
    def is_vector(self) -> bool:
        """Whether this kernel represents a coupled 2D/3D vector PDE system."""
        return self.family in _VECTOR_MG_FAMILIES

    @property
    def is_complex(self) -> bool:
        """Whether the free-space kernel is complex-valued."""
        return self.family == "helmholtz"

    @property
    def resolved_aniso_pde(self) -> NonClassicalPDESpec:
        """Return the resolved 2D or 3D anisotropic diffusion PDE descriptor."""
        if self.family != "anisotropic_diffusion":
            raise ValueError(
                "resolved_aniso_pde is only valid for anisotropic_diffusion")
        if self.aniso_pde is not None:
            return self.aniso_pde
        if self.dim == 2:
            c, s = math.cos(0.45), math.sin(0.45)
            rot = np.array([[c, -s], [s, c]], dtype=np.float64)
            a_inv = np.ascontiguousarray(rot @ np.diag([1.0, 0.25]) @ rot.T)
            pref = math.sqrt(float(np.linalg.det(a_inv))) / (2.0 * math.pi)

            def _eval_2d(diff: np.ndarray) -> np.ndarray:
                q = np.einsum("...i,ij,...j->...", diff, a_inv, diff)
                nz = q > 1e-28
                return np.where(nz, -0.5 * pref * np.log(np.where(nz, q, 1.0)), 0.0)

            return NonClassicalPDESpec(
                name="anisotropic_diffusion_2d",
                pde_order=2,
                n_components=1,
                is_homogeneous=False,
                homogeneity_power=0,
                is_self_adjoint=True,
                kernel_eval=_eval_2d,
                metric_inv=a_inv,
                mac_ratio=4.0 / math.sqrt(2.0),
                is_isotropic=False,
            )
        return make_anisotropic_diffusion_pde()


@dataclass(frozen=True)
class OctreeMultigridConfig:
    """Configuration for :class:`OctreeBIEMultigrid`."""

    poly_degree: int = 2
    skel_degree: int | None = None
    max_leaf_nodes: int = 64
    max_bottom_dofs: int = 512
    max_tree_depth: int = 8
    leaf_depth: int | None = None
    min_coarse_levels: int = 1
    cycle_type: CycleType = "V"
    cycle: CycleMode = "vcycle"
    smoother: SmootherMode = "block_jacobi"
    basis: BasisMode = "box_legendre"
    strong_coupling_tol: float = 0.2
    strong_coupling_norm: StrongCouplingNorm = "spectral"
    energy_orthonormal: bool = False
    auto_bottom_dof_guard: bool = True
    schwarz_variant: SchwarzVariant = "auto"
    leaf_schwarz_max_dofs: int = 256
    sheet_split: SheetSplitMode = "auto"
    sheet_normal_threshold: float = -0.3
    sheet_crease_cos: float = 0.5
    max_sheet_splits: int = 2
    symmetrize_operator: bool = False
    use_compiled_c: bool = True
    n_threads: int = 0
    n_pre_smooth: int = 1
    n_post_smooth: int = 1
    n_cycles: int = 1
    omega: float = 1.0
    top_level_mode: TopLevelMode = "additive"
    use_weight_scaling: bool = True
    basis_tol: float = 1e-10
    skel_tol: float | None = None
    list2_mode: List2BuildMode = "skeleton"

    def __post_init__(self) -> None:
        for name, val, lo in (
            ("poly_degree", self.poly_degree, 0),
            ("max_leaf_nodes", self.max_leaf_nodes, 2),
            ("max_bottom_dofs", self.max_bottom_dofs, 4),
            ("max_sheet_splits", self.max_sheet_splits, 1),
            ("leaf_schwarz_max_dofs", self.leaf_schwarz_max_dofs, 4),
            ("n_pre_smooth", self.n_pre_smooth, 1),
            ("n_post_smooth", self.n_post_smooth, 0),
            ("n_cycles", self.n_cycles, 1),
        ):
            if val < lo:
                raise ValueError(f"{name} must be >= {lo}, got {val!r}")
        for name, val, allowed in (
            ("cycle_type", self.cycle_type, ("V", "W")),
            ("cycle", self.cycle, _VALID_CYCLE_MODES),
            ("smoother", self.smoother, _VALID_SMOOTHER_MODES),
            ("basis", self.basis, _VALID_BASIS_MODES),
            ("strong_coupling_norm", self.strong_coupling_norm, _VALID_STRONG_NORMS),
            ("schwarz_variant", self.schwarz_variant, _VALID_SCHWARZ_VARIANTS),
            ("top_level_mode", self.top_level_mode, ("additive", "multiplicative")),
        ):
            if val not in allowed:
                raise ValueError(
                    f"{name} must be one of {sorted(allowed)}, got {val!r}")
        if self.smoother == "jacobi":
            object.__setattr__(self, "smoother", "damped_jacobi")
        if self.basis == "box_l2":
            object.__setattr__(self, "basis", "box_legendre")
        if self.strong_coupling_tol <= 0.0:
            raise ValueError(
                f"strong_coupling_tol must be > 0, got {self.strong_coupling_tol!r}")
        if self.energy_orthonormal and self.basis == "trilinear_hat":
            raise ValueError(
                "energy_orthonormal=True requires basis='box_legendre'"
            )
        if (
            self.smoother in ("overlapping_schwarz", "list1_strong_coupling")
            and self.schwarz_variant == "ras"
            and self.cycle in _SPD_CYCLE_MODES
        ):
            raise ValueError(
                f"schwarz_variant='ras' is non-symmetric and unsupported "
                f"for SPD cycle={self.cycle!r}"
            )
        if not (
            isinstance(self.sheet_split, bool)
            or (isinstance(self.sheet_split,
            str) and self.sheet_split in _VALID_SHEET_SPLIT_STRS)
        ):
            raise ValueError(
                "sheet_split must be bool, 'auto', 'topology', or 'normal', "
                f"got {self.sheet_split!r}"
            )
        if not (-1.0 <= float(self.sheet_crease_cos) < 1.0):
            raise ValueError(
                "sheet_crease_cos must lie in [-1.0, 1.0), "
                f"got {self.sheet_crease_cos!r}"
            )
        if self.skel_tol is not None and float(self.skel_tol) <= 0.0:
            raise ValueError(f"skel_tol must be > 0 when set, got {self.skel_tol!r}")

    @property
    def sheet_split_enabled(self) -> bool:
        """Whether local-sheet splitting is active."""
        return self.sheet_split is not False

    @property
    def resolved_sheet_split_mode(self) -> Literal["off", "normal", "topology"]:
        """Resolve ``sheet_split`` to ``"off"``, ``"normal"``, or ``"topology"``."""
        if self.sheet_split is False:
            return "off"
        return "normal" if self.sheet_split == "normal" else "topology"

    @property
    def is_spd_cycle(self) -> bool:
        """Whether ``cycle`` is a strictly SPD preconditioner cycle for PCG."""
        return self.cycle in _SPD_CYCLE_MODES

    @property
    def resolved_schwarz_variant(self) -> Literal["as", "ras"]:
        """Resolve ``"auto"`` into symmetric ``"as"`` (SPD cycles) or ``"ras"``."""
        if self.schwarz_variant != "auto":
            return self.schwarz_variant
        return "as" if self.is_spd_cycle else "ras"


def auto_multigrid_config(
    operator_order: OperatorOrder,
    *,
    n_levels_est: int = 3,
    is_non_normal: bool = False,
    poly_degree: int = 2,
    max_leaf_nodes: int = 64,
    max_bottom_dofs: int = 512,
    min_coarse_levels: int = 2,
    use_compiled_c: bool = True,
    n_threads: int = 0,
) -> OctreeMultigridConfig:
    """Return the fixed zero-knob :class:`OctreeMultigridConfig` by order."""
    order_i = int(operator_order)
    if order_i not in (-1, 0, 1):
        raise ValueError(
            f"operator_order must be -1, 0, or +1, got {operator_order!r}")
    shared: dict[str, Any] = {
        "sheet_split": "auto",
        "poly_degree": poly_degree,
        "max_leaf_nodes": max_leaf_nodes,
        "max_bottom_dofs": max_bottom_dofs,
        "min_coarse_levels": min_coarse_levels,
        "use_compiled_c": use_compiled_c,
        "n_threads": n_threads,
    }
    if order_i == 0:
        cyc: CycleMode = "wcycle" if (int(n_levels_est) >= 3
            or bool(is_non_normal)) else "vcycle"
        return OctreeMultigridConfig(
            basis="box_legendre", smoother="list1_strong_coupling",
            strong_coupling_tol=0.2, cycle=cyc, **shared,  # type: ignore[arg-type]
        )
    if order_i == -1:
        return OctreeMultigridConfig(
            basis="box_legendre", energy_orthonormal=True, smoother="block_jacobi",
            cycle="symmetric_wcycle", symmetrize_operator=True, **shared,  # type: ignore[arg-type]
        )
    return OctreeMultigridConfig(
        basis="trilinear_hat", smoother="vertex_sheet_block",
        cycle="symmetric_vcycle", symmetrize_operator=True, **shared,  # type: ignore[arg-type]
    )


@dataclass
class OrthonormalBoxLevel:
    """Per-level orthonormal bases, sparse List-1/List-2 blocks, and smoothers."""

    level: int
    n_boxes: int
    r_pad: int
    ranks: np.ndarray
    dof_starts: np.ndarray
    dof_ends: np.ndarray
    total_dofs: int
    transfer_to_parent: np.ndarray | None
    s_pad: int
    skel_counts: np.ndarray
    skel_coords: np.ndarray
    monopole_m: np.ndarray
    dipole_m: np.ndarray
    list1_tgt: np.ndarray
    list1_src: np.ndarray
    list1_blocks: np.ndarray
    list2_tgt: np.ndarray
    list2_src: np.ndarray
    list2_blocks: np.ndarray
    list1_bsr: sps.bsr_matrix
    list2_bsr: sps.bsr_matrix
    restrict_bsr: sps.bsr_matrix | None
    prolong_bsr: sps.bsr_matrix | None
    diag_box_inv: np.ndarray
    diag_scalar_inv: np.ndarray
    diag_blocks: np.ndarray
    gs_lower: tuple[tuple[tuple[int, np.ndarray], ...], ...] = ()
    gs_upper: tuple[tuple[tuple[int, np.ndarray], ...], ...] = ()
    schwarz_mode: Literal["as", "ras"] = "ras"
    schwarz_patches: tuple[tuple[np.ndarray, np.ndarray], ...] = ()
    schwarz_inv_blocks: tuple[np.ndarray, ...] = ()
    schwarz_ov_scale: np.ndarray | None = None
    coupled_box_mask: np.ndarray | None = None
    monopole_src_m: np.ndarray | None = None
    curl_m: np.ndarray | None = None
    rank1_v: np.ndarray | None = None
    skel_restrict_bsr: sps.bsr_matrix | None = None
    skel_prolong_bsr: sps.bsr_matrix | None = None
    list2_skel_sl_bsr: sps.bsr_matrix | None = None
    list2_skel_dl_bsr: tuple[sps.bsr_matrix, ...] | None = None
    vec_mono_m: np.ndarray | None = None
    vec_mono_src_m: np.ndarray | None = None
    list2_skel_vec_sl_bsr: tuple[tuple[sps.bsr_matrix, ...], ...] | None = None
    list2_adj_csr: sps.csr_matrix | None = None
    exact_dense_op: np.ndarray | None = None
    matrix_free_vec_l2: bool = False


@dataclass
class TrilinearHatLevel:
    """One level of a :math:`C^0(\\Gamma)` octree multilinear-hat hierarchy."""

    level: int
    n_boxes: int
    n_verts: int
    n_corners: int
    vert_coords: np.ndarray
    box_vert_ids: np.ndarray
    e_mat: sps.csr_matrix
    e_mat_t: sps.csr_matrix
    prolong_v: sps.csr_matrix | None
    restrict_v: sps.csr_matrix | None
    near_csr: sps.csr_matrix
    diag_vals: np.ndarray
    diag_inv: np.ndarray
    near_indptr: np.ndarray
    near_indices: np.ndarray
    near_data: np.ndarray
    r_pad: int = 8
    vertex_sheet_groups: tuple[np.ndarray, ...] = ()
    vertex_sheet_inv_blocks: tuple[np.ndarray, ...] = ()
    unsplit_vert_idx: np.ndarray | None = None
    unsplit_diag_inv: np.ndarray | None = None
    n_split_verts: int = 0
    max_sheets_per_vert: int = 1
    vs_unsplit_idx_i32: np.ndarray | None = None
    vs_split_grp_offsets: np.ndarray | None = None
    vs_split_grp_vids: np.ndarray | None = None
    vs_split_inv_offsets: np.ndarray | None = None
    vs_split_inv_data: np.ndarray | None = None


@dataclass(frozen=True)
class OctreeMultigridStats:
    """Setup timing, hierarchy profile, and exact algebraic diagnostics."""

    n_fine_dofs: int
    n_coarse_levels: int
    level_n_boxes: tuple[int, ...]
    level_n_dofs: tuple[int, ...]
    level_n_list1_pairs: tuple[int, ...]
    level_n_list2_pairs: tuple[int, ...]
    bottom_dofs: int
    dof_reduction_ratio: float
    tree_setup_ms: float
    basis_setup_ms: float
    near_project_ms: float
    list2_setup_ms: float
    bottom_lu_ms: float
    smoother_setup_ms: float
    total_setup_ms: float
    orthonormality_max_err: float
    galerkin_nesting_err: float
    coarse_storage_mb: float
    n_sheet_split_boxes: tuple[int, ...] = ()
    max_sheets_per_box: tuple[int, ...] = ()
    sheet_split_counts_by_level: tuple[dict[int, int], ...] = ()
    sheet_split_mode_used: str = "off"
    compiled_c_used: bool = False
    basis_kind: str = "box_legendre"
    leaf_coupled_box_fraction: float = 0.0
    level_coupled_box_fractions: tuple[float, ...] = ()
    energy_orthonormal_max_err: float = 0.0
    max_skel_interp_entry: float = 0.0


@dataclass(frozen=True)
class OctreeMGResult:
    """Result and timing breakdown from :func:`solve_bie_gmres_mg`."""

    converged: bool
    n_iterations: int
    final_rel_residual: float
    precond_setup_ms: float
    gmres_solve_ms: float
    total_ms: float
    precond_apply_ms: float
    n_matvecs: int
    residual_history: tuple[float, ...]
    solution: np.ndarray


def _slender_bottom_box_guard(
    pts: np.ndarray, cfg: OctreeMultigridConfig, base_max_bot_boxes: int
) -> tuple[int, int]:
    """Adjust ``(max_bot_boxes, eff_max_bottom_dofs)`` for slender 3D bodies."""
    eff_bot, max_bot = int(cfg.max_bottom_dofs), int(base_max_bot_boxes)
    if not cfg.auto_bottom_dof_guard or pts.shape[0] < 32 or pts.shape[1] != 3:
        return max_bot, eff_bot
    centered = pts - np.mean(pts, axis=0, keepdims=True)
    eigvals = np.maximum(
        sla.eigvalsh((centered.T @ centered) / float(pts.shape[0]),
        check_finite=False),
        0.0,
    )
    ar = math.sqrt(float(eigvals[-1])) / max(math.sqrt(float(eigvals[0])), 1e-12)
    if ar > 15.0:
        max_bot = max(max_bot, min(64, max(32, round(ar * 0.5))))
        eff_bot = max(eff_bot, min(768, max(512, round(ar * 6.0))))
    return max_bot, eff_bot
