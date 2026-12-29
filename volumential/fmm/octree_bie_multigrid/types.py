# SPDX-License-Identifier: MIT
"""Configuration, kernel specs, level containers, and result dataclasses."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Literal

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
    "laplace",
    "yukawa",
    "helmholtz",
    "anisotropic_diffusion",
    "stokes",
    "navier_elasticity",
]


OperatorOrder = Literal[-1, 0, 1]


CycleType = Literal["V", "W"]


CycleMode = Literal[
    "vcycle", "wcycle", "symmetric_vcycle", "symmetric_wcycle", "bpx"
]


SmootherMode = Literal[
    "block_jacobi",
    "damped_jacobi",
    "jacobi",
    "vertex_sheet_block",
    "overlapping_schwarz",
    "list1_strong_coupling",
    "sym_gauss_seidel",
]


BasisMode = Literal["box_legendre", "box_l2", "trilinear_hat"]


StrongCouplingNorm = Literal["spectral", "frobenius"]


SchwarzVariant = Literal["auto", "as", "ras"]


SheetSplitMode = bool | Literal["auto", "topology", "normal"]


TopLevelMode = Literal["additive", "multiplicative"]


List2BuildMode = Literal["skeleton", "exact_galerkin"]


MatvecBackendMode = Literal["auto", "dense", "direct", "fmm"]


_VALID_MG_FAMILIES: frozenset[str] = frozenset(
    {
        "laplace",
        "yukawa",
        "helmholtz",
        "anisotropic_diffusion",
        "stokes",
        "navier_elasticity",
    }
)


_VECTOR_MG_FAMILIES: frozenset[str] = frozenset(
    {"stokes", "navier_elasticity"}
)


_VALID_CYCLE_MODES: frozenset[str] = frozenset(
    {"vcycle", "wcycle", "symmetric_vcycle", "symmetric_wcycle", "bpx"}
)


_SPD_CYCLE_MODES: frozenset[str] = frozenset(
    {"bpx", "symmetric_vcycle", "symmetric_wcycle"}
)


_VALID_SMOOTHER_MODES: frozenset[str] = frozenset(
    {
        "block_jacobi",
        "damped_jacobi",
        "jacobi",
        "vertex_sheet_block",
        "overlapping_schwarz",
        "list1_strong_coupling",
        "sym_gauss_seidel",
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
    if arr is None or arr.size == 0:
        return _MG_DUMMY_F64
    return np.ascontiguousarray(arr, dtype=np.float64)


def _mg_arr_i64(arr: np.ndarray | None) -> np.ndarray:
    """Return a C-contiguous ``int64`` array (or dummy buffer when ``None``)."""
    if arr is None or arr.size == 0:
        return _MG_DUMMY_I64
    return np.ascontiguousarray(arr, dtype=np.int64)


def _mg_arr_i32(arr: np.ndarray | None) -> np.ndarray:
    """Return a C-contiguous ``int32`` array (or dummy buffer when ``None``)."""
    if arr is None or arr.size == 0:
        return _MG_DUMMY_I32
    return np.ascontiguousarray(arr, dtype=np.int32)


@dataclass(frozen=True)
class MultigridKernelSpec:
    """Unified 2D/3D scalar & vector PDE kernel spec for :class:`OctreeBIEMultigrid`.

    Parameters
    ----------
    family:
        One of ``"laplace"``, ``"yukawa"``, ``"helmholtz"``,
        ``"anisotropic_diffusion"``, ``"stokes"``, or ``"navier_elasticity"``.
    dim:
        Ambient spatial dimension (``2`` or ``3``).
    param:
        Screening parameter :math:`\\kappa > 0` for Yukawa, wavenumber
        :math:`k > 0` for Helmholtz, or ``0.0`` for Laplace, anisotropic
        diffusion, Stokes, and Navier linear elasticity.
    aniso_pde:
        Optional :class:`~volumential.fmm.nonclassical_pde_fmm.NonClassicalPDESpec`
        for 3D rotated anisotropic diffusion; defaults to
        :func:`~volumential.fmm.nonclassical_pde_fmm.make_anisotropic_diffusion_pde`.
    viscosity:
        Positive dynamic viscosity :math:`\\mu > 0` for 3D Stokes
        (default ``1.0``).
    shear_modulus:
        Positive Lam\\'e shear modulus :math:`\\mu > 0` for 3D Navier linear
        elasticity (default ``1.0``).
    poisson_ratio:
        Poisson ratio :math:`\\nu \\in (-1, 0.5)` for 3D Navier linear
        elasticity (default ``0.3``).
    """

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
        if self.family == "anisotropic_diffusion" and self.dim != 3:
            raise ValueError("anisotropic_diffusion is supported in 3D only")
        if self.family in _VECTOR_MG_FAMILIES and self.dim != 3:
            raise ValueError(f"{self.family} is supported in 3D only")
        if self.family == "stokes" and self.viscosity <= 0.0:
            raise ValueError(f"viscosity must be > 0, got {self.viscosity!r}")
        if self.family == "navier_elasticity":
            if self.shear_modulus <= 0.0:
                raise ValueError(
                    f"shear_modulus must be > 0, got {self.shear_modulus!r}"
                )
            if not (-1.0 < float(self.poisson_ratio) < 0.5):
                raise ValueError(
                    "poisson_ratio must lie in (-1, 0.5), "
                    f"got {self.poisson_ratio!r}"
                )

    @property
    def n_components(self) -> int:
        """Number of coupled PDE solution components per spatial node."""
        return 3 if self.family in _VECTOR_MG_FAMILIES else 1

    @property
    def is_vector(self) -> bool:
        """Whether this kernel represents a coupled 3D vector PDE system."""
        return self.family in _VECTOR_MG_FAMILIES

    @property
    def is_complex(self) -> bool:
        """Whether the free-space kernel is complex-valued."""
        return self.family == "helmholtz"

    @property
    def resolved_aniso_pde(self) -> NonClassicalPDESpec:
        """Return the resolved 3D anisotropic diffusion PDE descriptor."""
        if self.family != "anisotropic_diffusion":
            raise ValueError(
                "resolved_aniso_pde is only valid for anisotropic_diffusion"
            )
        if self.aniso_pde is not None:
            return self.aniso_pde
        return make_anisotropic_diffusion_pde()


@dataclass(frozen=True)
class OctreeMultigridConfig:
    """Configuration for :class:`OctreeBIEMultigrid`.

    Parameters
    ----------
    poly_degree:
        Total degree :math:`p` of the per-box orthonormal polynomial basis
        (default ``2``: up to 6--10 surface modes/box in 3D, 3--6 in 2D).
    skel_degree:
        Polynomial degree for well-separated List-2 skeleton quadrature
        (defaults to ``max(3, poly_degree)`` when ``None``).
    skel_tol:
        Relative QR truncation tolerance for un-whitened Strong-RRQR List-2
        skeleton interpolative decomposition (defaults to ``1e-4`` when
        ``None``, decoupled from ``basis_tol`` to prevent whitening thin-cluster
        normal modes).
    max_leaf_nodes:
        Target average number of fine nodes per occupied leaf box.
    max_bottom_dofs:
        Stop coarsening once total coarse DOFs drop to or below this bound so
        the bottom dense LU remains fast (:math:`< 5\\,\\mathrm{ms}`).
    max_tree_depth:
        Maximum octree/quadtree leaf depth.
    leaf_depth:
        Optional fixed leaf depth override.
    min_coarse_levels:
        Minimum number of coarse box levels (``1`` gives a 2-level hierarchy;
        ``>= 2`` enforces a genuine 3+ level V-cycle when boxes permit).
    cycle_type:
        ``"V"`` (default) or ``"W"`` cycle on coarse levels when
        ``cycle="vcycle"``.
    cycle:
        Multigrid cycle family: ``"vcycle"`` (multiplicative V/W-cycle for
        GMRES), ``"wcycle"`` (multiplicative W-cycle with 2 recursive coarse
        calls per level for GMRES), ``"symmetric_vcycle"`` (strictly SPD
        multiplicative V-cycle for PCG), ``"symmetric_wcycle"`` (strictly SPD
        multiplicative W-cycle with 2 recursive coarse calls per level for
        PCG), or ``"bpx"`` (strictly SPD additive BPX for PCG on first-kind
        single-layer and hypersingular operators).
    smoother:
        Local smoother type: ``"block_jacobi"`` (per-box exact inverse),
        ``"damped_jacobi"`` / ``"jacobi"`` (scalar diagonal Jacobi),
        ``"vertex_sheet_block"`` (coupled per-vertex :math:`k_v \\times k_v`
        SPD sheet-block smoother for sheet-split ``basis="trilinear_hat"``:
        reduces to scalar diagonal Jacobi on unsplit vertices
        :math:`k_v = 1` and inverts the tiny :math:`k_v \\times k_v`
        cross-gap submatrix on split vertices :math:`k_v > 1` with zero
        overlapping Schwarz),
        ``"overlapping_schwarz"`` (full 1-ring box Schwarz: symmetric
        overlap-weighted AS for SPD cycles, RAS for ``"vcycle"``/``"wcycle"``),
        ``"list1_strong_coupling"`` (algebraic selective FMM List-1 strong-
        coupling smoother: cheap single-box Jacobi on smooth boxes and tiny
        coupled patches only where ``||A_{BB'}|| / ||A_{BB}|| >
        strong_coupling_tol``), or ``"sym_gauss_seidel"`` (forward/backward
        block or point Gauss--Seidel).
    basis:
        Multilevel coarse basis family: ``"box_legendre"`` / ``"box_l2"``
        (default per-box orthonormal Legendre polynomials with topology-general
        local-sheet splitting, extending Steinbach 2003 and Of 2006/2007/2008)
        or ``"trilinear_hat"`` (continuous 3D/2D octree trilinear/bilinear hat
        functions restricted to the embedded surface with optional local
        surface-sheet splitting, extending Chuang et al. 2009 and Chuang &
        Kazhdan 2015, strictly :math:`C^0` along each sheet with exact
        ``1, 1/2, 1/4, 1/8`` refinement stencils and zero overlapping Schwarz).
    strong_coupling_tol:
        Algebraic block-norm ratio threshold :math:`\\tau > 0` for
        ``smoother="list1_strong_coupling"`` (default ``0.2``).
    strong_coupling_norm:
        Matrix norm used to evaluate ``||A_{BB'}|| / ||A_{BB}||`` in
        ``smoother="list1_strong_coupling"``: ``"spectral"`` (default, operator
        2-norm) or ``"frobenius"``.
    energy_orthonormal:
        When ``True`` (with ``basis="box_legendre"`` on real SPD operators such
        as single-layer :math:`S`), orthonormalize each leaf box basis in the
        local energy inner product :math:`Q_B^T S_{BB} Q_B = I` via per-box
        Cholesky and build energy-orthogonal parent-block detail smoothers with
        zero overlapping Schwarz.
    auto_bottom_dof_guard:
        When ``True`` (default), automatically preserve adequate bottom-level
        box resolution on high-aspect-ratio slender bodies (e.g. ``100:1``
        spheroids) so normal-aware sheet splitting does not over-coarsen the
        slender axis.
    schwarz_variant:
        Overlapping Schwarz mode: ``"auto"`` (uses symmetric overlap-weighted
        ``"as"`` for ``"bpx"`` and ``"symmetric_vcycle"``, and restricted
        ``"ras"`` for ``"vcycle"``), ``"as"``, or ``"ras"``.
    leaf_schwarz_max_dofs:
        Maximum fine-level 1-ring Schwarz patch size per leaf box; larger
        1-rings prioritize closest List-1 neighbors by bounding-box distance.
    sheet_split:
        Local-sheet partitioning strategy for multi-sheet topologies, slender
        bodies, and close-to-touching surfaces:

        - ``"auto"`` (default), ``"topology"``, or ``True``: topology-general
          :math:`k_B \\ge 1` local-sheet partitioning via box-local mesh
          connectivity BFS (when element/node adjacency or component IDs are
          provided) or a local 6D :math:`(\\mathbf{x}, \\mathbf{n})` proximity
          and coplanarity graph (for pure point clouds), with connected-sheet
          upward coarsening across child-box faces. Separates arbitrary
          :math:`k`-way close touches, stacked parallel/concentric sheets with
          identical normals, and multi-fiber bundles while keeping
          :math:`Q_B^T Q_B = I`.
        - ``"normal"``: binary/quadrant normal-hemisphere splitting based only
          on opposite-facing normals
          (:math:`\\mathbf{n}_i \\cdot \\mathbf{n}_j <`
          ``sheet_normal_threshold``).
        - ``False``: disables sheet splitting (one basis per occupied box).
    sheet_normal_threshold:
        Dot-product threshold below which opposite-facing normals trigger
        hemisphere sub-splitting inside a single connected sheet or in
        ``sheet_split="normal"`` mode (default ``-0.3``).
    sheet_crease_cos:
        Cosine threshold :math:`\\cos\\theta_{\\mathrm{split}}` for splitting
        sharply creased edges in mesh-connectivity BFS and for requiring
        aligned normals :math:`\\mathbf{n}_i \\cdot \\mathbf{n}_j >`
        ``sheet_crease_cos`` in the 6D point-cloud graph (default ``0.5``,
        i.e. :math:`60^\\circ`).
    max_sheet_splits:
        Maximum recursive 2-means normal-hemisphere split rounds applied to
        any wrapped single sheet or in ``sheet_split="normal"`` mode (default
        ``2``: yields 2 sheets on parallel gaps/ribbons and up to 4 quadrants
        around thin circular cross-sections).
    symmetrize_operator:
        When ``True``, enforce exact symmetry ``0.5 * (B + B^T)`` on assembled
        List-1/List-2 blocks and fine diagonal blocks in scaled variables.
    use_compiled_c:
        Use the compiled C99+OpenMP leaf List-1 projection kernel when
        available (falls back to pure NumPy when ``False`` or unavailable).
    n_threads:
        OpenMP thread count for compiled C99 leaf setup (``0`` uses runtime
        default / ``OMP_NUM_THREADS``).
    n_pre_smooth:
        Pre-smoothing iterations per coarse level (default ``1``).
    n_post_smooth:
        Post-smoothing iterations per coarse level (default ``1``).
    n_cycles:
        Number of consecutive top-level coarse cycles per preconditioner apply
        (default ``1``; e.g. ``n_cycles=2`` applies a ``2xV`` multi-V cycle,
        strictly SPD for ``"symmetric_vcycle"`` / ``"symmetric_wcycle"``).
    omega:
        Smoother relaxation/damping factor (default ``1.0``).
    top_level_mode:
        ``"additive"`` (default; zero fine matvecs inside preconditioner apply)
        or ``"multiplicative"`` (full V-cycle starting from level 0).
    use_weight_scaling:
        Use :math:`W^{1/2}`-weighted :math:`L^2(\\Gamma)`-orthonormal bases.
    basis_tol:
        Relative singular-value cutoff for rank-revealing per-box SVD.
    list2_mode:
        ``"skeleton"`` (true :math:`O(N)` dipole/monopole skeleton evaluation)
        or ``"exact_galerkin"`` (for explicit matrix inputs).
    """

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
        if self.poly_degree < 0:
            raise ValueError(f"poly_degree must be >= 0, got {self.poly_degree!r}")
        if self.max_leaf_nodes < 2:
            raise ValueError(
                f"max_leaf_nodes must be >= 2, got {self.max_leaf_nodes!r}"
            )
        if self.max_bottom_dofs < 4:
            raise ValueError(
                f"max_bottom_dofs must be >= 4, got {self.max_bottom_dofs!r}"
            )
        if self.cycle_type not in ("V", "W"):
            raise ValueError(
                f"cycle_type must be 'V' or 'W', got {self.cycle_type!r}"
            )
        if self.cycle not in _VALID_CYCLE_MODES:
            raise ValueError(
                f"cycle must be one of {sorted(_VALID_CYCLE_MODES)}, "
                f"got {self.cycle!r}"
            )
        if self.smoother not in _VALID_SMOOTHER_MODES:
            raise ValueError(
                f"smoother must be one of {sorted(_VALID_SMOOTHER_MODES)}, "
                f"got {self.smoother!r}"
            )
        if self.smoother == "jacobi":
            object.__setattr__(self, "smoother", "damped_jacobi")
        if self.basis not in _VALID_BASIS_MODES:
            raise ValueError(
                f"basis must be one of {sorted(_VALID_BASIS_MODES)}, "
                f"got {self.basis!r}"
            )
        if self.basis == "box_l2":
            object.__setattr__(self, "basis", "box_legendre")
        if self.strong_coupling_tol <= 0.0:
            raise ValueError(
                "strong_coupling_tol must be > 0, "
                f"got {self.strong_coupling_tol!r}"
            )
        if self.strong_coupling_norm not in _VALID_STRONG_NORMS:
            raise ValueError(
                "strong_coupling_norm must be one of "
                f"{sorted(_VALID_STRONG_NORMS)}, got {self.strong_coupling_norm!r}"
            )
        if self.energy_orthonormal and self.basis == "trilinear_hat":
            raise ValueError(
                "energy_orthonormal=True is only supported with "
                "basis='box_legendre'"
            )
        if self.schwarz_variant not in _VALID_SCHWARZ_VARIANTS:
            raise ValueError(
                f"schwarz_variant must be one of {sorted(_VALID_SCHWARZ_VARIANTS)}, "
                f"got {self.schwarz_variant!r}"
            )
        if (
            self.smoother in ("overlapping_schwarz", "list1_strong_coupling")
            and self.schwarz_variant == "ras"
            and self.cycle in _SPD_CYCLE_MODES
        ):
            raise ValueError(
                "schwarz_variant='ras' is non-symmetric and unsupported for "
                f"SPD cycle={self.cycle!r}; use 'as' or 'auto' instead."
            )
        if not (
            isinstance(self.sheet_split, bool)
            or (
                isinstance(self.sheet_split, str)
                and self.sheet_split in _VALID_SHEET_SPLIT_STRS
            )
        ):
            raise ValueError(
                "sheet_split must be True, False, 'auto', 'topology', or 'normal', "
                f"got {self.sheet_split!r}"
            )
        if not (-1.0 <= float(self.sheet_crease_cos) < 1.0):
            raise ValueError(
                "sheet_crease_cos must lie in [-1.0, 1.0), "
                f"got {self.sheet_crease_cos!r}"
            )
        if self.max_sheet_splits < 1:
            raise ValueError(
                f"max_sheet_splits must be >= 1, got {self.max_sheet_splits!r}"
            )
        if self.leaf_schwarz_max_dofs < 4:
            raise ValueError(
                "leaf_schwarz_max_dofs must be >= 4, "
                f"got {self.leaf_schwarz_max_dofs!r}"
            )
        if self.top_level_mode not in ("additive", "multiplicative"):
            raise ValueError(f"Unsupported top_level_mode: {self.top_level_mode!r}")
        if self.n_pre_smooth < 1:
            raise ValueError("n_pre_smooth must be >= 1")
        if self.n_post_smooth < 0:
            raise ValueError("n_post_smooth must be >= 0")
        if self.n_cycles < 1:
            raise ValueError(f"n_cycles must be >= 1, got {self.n_cycles!r}")
        if self.skel_tol is not None and float(self.skel_tol) <= 0.0:
            raise ValueError(
                f"skel_tol must be > 0 when set, got {self.skel_tol!r}"
            )

    @property
    def sheet_split_enabled(self) -> bool:
        """Whether local-sheet splitting is active."""
        return self.sheet_split is not False

    @property
    def resolved_sheet_split_mode(self) -> Literal["off", "normal", "topology"]:
        """Resolve ``sheet_split`` to ``"off"``, ``"normal"``, or ``"topology"``."""
        if self.sheet_split is False:
            return "off"
        if self.sheet_split == "normal":
            return "normal"
        return "topology"

    @property
    def is_spd_cycle(self) -> bool:
        """Whether ``cycle`` is a strictly SPD preconditioner cycle for PCG."""
        return self.cycle in _SPD_CYCLE_MODES

    @property
    def resolved_schwarz_variant(self) -> Literal["as", "ras"]:
        """Resolve ``"auto"`` into symmetric ``"as"`` (SPD cycles) or ``"ras"``."""
        if self.schwarz_variant != "auto":
            return self.schwarz_variant
        if self.is_spd_cycle:
            return "as"
        return "ras"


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
    """Return the fixed zero-knob :class:`OctreeMultigridConfig` by operator order.

    Implements a single deterministic selection rule indexed solely by the
    pseudodifferential order :math:`2s \\in \\{-1, 0, +1\\}` of the BIE:

    - ``operator_order = 0`` (second-kind BIE, e.g., DLP / CFIE / Stokes
      Stresslet / Navier Elasticity Traction):
      ``basis="box_legendre"``, ``sheet_split="auto"``,
      ``smoother="list1_strong_coupling"`` (``strong_coupling_tol=0.2``),
      and ``cycle="wcycle"`` when ``n_levels_est >= 3`` or ``is_non_normal``
      else ``"vcycle"``.
    - ``operator_order = -1`` (first-kind single-layer BIE, e.g., Laplace /
      Yukawa / Stokeslet / Kelvinlet):
      ``basis="box_legendre"``, ``energy_orthonormal=True``
      (:math:`S_{BB}`-Cholesky), ``sheet_split="auto"``,
      ``smoother="block_jacobi"``, ``cycle="symmetric_wcycle"`` (Lanczos-damped
      SPD for PCG), and ``symmetrize_operator=True``.
    - ``operator_order = +1`` (first-kind hypersingular BIE :math:`N`):
      ``basis="trilinear_hat"``, ``sheet_split="auto"`` (sheet-split
      :math:`C^0` octree hats), ``smoother="vertex_sheet_block"`` (exact
      diagonal Jacobi on unsplit vertices and tiny :math:`k_v \\times k_v`
      SPD block inversion on split vertices, zero overlapping Schwarz),
      ``cycle="symmetric_vcycle"`` (Lanczos-damped SPD for PCG), and
      ``symmetrize_operator=True``.

    Builds on Steinbach (2003), Of (2006/2007/2008), Hackbusch, L\\"ohndorf &
    Sauter (2005/2006), Chuang et al. (2009), Chuang & Kazhdan (2015),
    Sushnikova, Turkiyyah, Chow & Keyes (2026, ``arXiv:2501.17656``),
    Ambikasaran & Darve (2014, ``arXiv:1407.1572``), and Coulier, Pouransari &
    Darve (2017, ``arXiv:1508.01835``).
    """
    order_i = int(operator_order)
    if order_i not in (-1, 0, 1):
        raise ValueError(
            f"operator_order must be -1, 0, or +1, got {operator_order!r}"
        )
    if order_i == 0:
        cyc: CycleMode = (
            "wcycle" if (int(n_levels_est) >= 3 or bool(is_non_normal)) else "vcycle"
        )
        return OctreeMultigridConfig(
            basis="box_legendre",
            sheet_split="auto",
            smoother="list1_strong_coupling",
            strong_coupling_tol=0.2,
            cycle=cyc,
            poly_degree=poly_degree,
            max_leaf_nodes=max_leaf_nodes,
            max_bottom_dofs=max_bottom_dofs,
            min_coarse_levels=min_coarse_levels,
            use_compiled_c=use_compiled_c,
            n_threads=n_threads,
        )
    if order_i == -1:
        return OctreeMultigridConfig(
            basis="box_legendre",
            energy_orthonormal=True,
            sheet_split="auto",
            smoother="block_jacobi",
            cycle="symmetric_wcycle",
            symmetrize_operator=True,
            poly_degree=poly_degree,
            max_leaf_nodes=max_leaf_nodes,
            max_bottom_dofs=max_bottom_dofs,
            min_coarse_levels=min_coarse_levels,
            use_compiled_c=use_compiled_c,
            n_threads=n_threads,
        )
    return OctreeMultigridConfig(
        basis="trilinear_hat",
        sheet_split="auto",
        smoother="vertex_sheet_block",
        cycle="symmetric_vcycle",
        symmetrize_operator=True,
        poly_degree=poly_degree,
        max_leaf_nodes=max_leaf_nodes,
        max_bottom_dofs=max_bottom_dofs,
        min_coarse_levels=min_coarse_levels,
        use_compiled_c=use_compiled_c,
        n_threads=n_threads,
    )


@dataclass
class OrthonormalBoxLevel:
    """Per-level orthonormal bases, sparse List-1/List-2 blocks, and smoothers.

    Indexing matches :class:`~volumential.tree.occupied.OccupiedBoxTree`:
    ``level = 0`` is the finest compressed box level (one box per occupied leaf
    box, with ``r_pad`` modal DOFs per box), and ``level = n_levels - 1`` is the
    coarsest bottom level.
    """

    level: int
    n_boxes: int
    r_pad: int
    ranks: np.ndarray
    dof_starts: np.ndarray
    dof_ends: np.ndarray
    total_dofs: int
    # Transfer from this level's children (level - 1) to this level:
    # For level > 0: shape (n_children, r_pad_parent, r_pad_child)
    transfer_to_parent: np.ndarray | None
    # Skeleton geometry & moments for O(N) List-2 evaluation
    s_pad: int
    skel_counts: np.ndarray
    skel_coords: np.ndarray
    monopole_m: np.ndarray
    dipole_m: np.ndarray
    # Sparse List-1 and List-2 operator blocks: shape (n_pairs, r_pad, r_pad)
    list1_tgt: np.ndarray
    list1_src: np.ndarray
    list1_blocks: np.ndarray
    list2_tgt: np.ndarray
    list2_src: np.ndarray
    list2_blocks: np.ndarray
    # Compiled SciPy BSR views for O(N) C++-speed matvecs & transfers
    list1_bsr: sps.bsr_matrix
    list2_bsr: sps.bsr_matrix
    restrict_bsr: sps.bsr_matrix | None
    prolong_bsr: sps.bsr_matrix | None
    # Exact per-box diagonal smoother inverses: shape (n_boxes, r_pad, r_pad)
    diag_box_inv: np.ndarray
    # Scalar diagonal smoother inverses: shape (n_boxes, r_pad)
    diag_scalar_inv: np.ndarray
    # Diagonal blocks for symmetric Gauss-Seidel: shape (n_boxes, r_pad, r_pad)
    diag_blocks: np.ndarray
    # Lower/upper List-1 off-diagonal blocks grouped by target box for block GS
    gs_lower: tuple[tuple[tuple[int, np.ndarray], ...], ...] = ()
    gs_upper: tuple[tuple[tuple[int, np.ndarray], ...], ...] = ()
    # Overlapping 1-ring or selective List-1 Schwarz smoother data
    schwarz_mode: Literal["as", "ras"] = "ras"
    schwarz_patches: tuple[tuple[np.ndarray, np.ndarray], ...] = ()
    schwarz_inv_blocks: tuple[np.ndarray, ...] = ()
    schwarz_ov_scale: np.ndarray | None = None
    coupled_box_mask: np.ndarray | None = None
    # Exact skeleton-space M2M/M2L/L2L data for non-L2-orthonormal bases
    # (trilinear_hat & energy_orthonormal) so Galerkin nesting holds to <1e-15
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
    """One level of a continuous :math:`C^0(\\Gamma) \\subset H^{+1/2}(\\Gamma)`
    octree/quadtree multilinear-hat hierarchy with optional local surface-sheet
    splitting (extending Chuang et al. 2009 and Chuang & Kazhdan 2015).

    Vertex DOFs live on sheet-tagged integer corners ``(v, s)`` of occupied
    boxes at ``level`` (collapsing to one DOF per geometric corner on smooth
    single-sheet regions and splitting into :math:`k_v > 1` independent sheet
    DOFs across close gaps or narrow ligaments). Prolongation ``prolong_v``
    uses the exact ``1, 1/2, 1/4, 1/8`` dyadic stencil strictly within
    connected sheets, and ``near_csr = E^T A_{\\mathrm{List1}}^{\\mathrm{box}} E``
    supplies the exact diagonal, sparse near-field matrix, and coupled
    per-vertex :math:`k_v \\times k_v` sheet blocks for cheap Jacobi,
    vertex-sheet-block, and point symmetric Gauss--Seidel smoothers without
    overlapping Schwarz.
    """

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
    # Cached contiguous CSR views for fast compiled C99 point Gauss-Seidel
    near_indptr: np.ndarray
    near_indices: np.ndarray
    near_data: np.ndarray
    # Coupled per-vertex k_v x k_v SPD sheet-block smoother data
    r_pad: int = 8
    vertex_sheet_groups: tuple[np.ndarray, ...] = ()
    vertex_sheet_inv_blocks: tuple[np.ndarray, ...] = ()
    unsplit_vert_idx: np.ndarray | None = None
    unsplit_diag_inv: np.ndarray | None = None
    n_split_verts: int = 0
    max_sheets_per_vert: int = 1
    # Packed contiguous views for compiled C99 vertex_sheet_block smoother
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
    pts: np.ndarray,
    cfg: OctreeMultigridConfig,
    base_max_bot_boxes: int,
) -> tuple[int, int]:
    """Adjust ``(max_bot_boxes, eff_max_bottom_dofs)`` for slender 3D bodies.

    When ``cfg.auto_bottom_dof_guard`` is enabled and the surface has high
    principal-axis aspect ratio (> 15), preserves enough bottom boxes along
    the slender axis so normal-aware sheet splitting does not over-coarsen
    long filaments while keeping the bottom dense LU tiny (<= 768 DOFs).
    """
    eff_bot_dofs = int(cfg.max_bottom_dofs)
    max_bot_boxes = int(base_max_bot_boxes)
    if not cfg.auto_bottom_dof_guard or pts.shape[0] < 32 or pts.shape[1] != 3:
        return max_bot_boxes, eff_bot_dofs
    centered = pts - np.mean(pts, axis=0, keepdims=True)
    cov = (centered.T @ centered) / float(pts.shape[0])
    eigvals = np.maximum(sla.eigvalsh(cov, check_finite=False), 0.0)
    s_max = math.sqrt(float(eigvals[-1]))
    s_min = math.sqrt(float(eigvals[0]))
    ar = s_max / max(s_min, 1e-12)
    if ar > 15.0:
        min_slender_boxes = min(64, max(32, round(ar * 0.5)))
        max_bot_boxes = max(max_bot_boxes, min_slender_boxes)
        eff_bot_dofs = max(eff_bot_dofs, min(768, max(512, round(ar * 6.0))))
    return max_bot_boxes, eff_bot_dofs
