# SPDX-License-Identifier: MIT
"""Unified 1D/2D/3D Box-Code Engine for Point, Layer, and Volume Potentials.

Combines:

1. **Far Field (List 2 / 3 / 4)**:
   :class:`~volumential.fmm.taylor_m2l.engine.TaylorM2LFarFieldEngine`
   (``monomial_exp`` / ``svd``, ``backend="loopty-c"`` or ``"opencl"``) acting
   on the leaf Gauss--Legendre proxy grid (zero per-particle P2M/L2P work!).
2. **Near Field (List 1)**: selectable via ``list1_mode``:

   - ``"proxy_windowed"``: leaf-scale compact-support (``pswf0`` / Kaiser--Bessel)
     or Gaussian windowed-RKE split sending :math:`K_{\\mathrm{smooth}}` through
     :math:`B_d`-canonical parity-blocked / Orbit-SVD GEMMs and restricting
     direct P2P strictly to :math:`r < r_{\\mathrm{cut}}` via sub-bucketed
     branchless Horner micro-cores (purely real even for Helmholtz!).
   - ``"direct_p2p"``: direct :math:`3^d`-box Loopty P2P List 1.
   - ``"auto"``: selects ``"proxy_windowed"`` vs ``"direct_p2p"`` automatically
     from calibrated ``(dim, avg_leaf_density, tol, kernel_type)`` crossovers.
"""

from __future__ import annotations

import math
import time
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Literal, cast

import numpy as np
from loopty import Rows
from numpy.polynomial.legendre import leggauss

from volumential._runtime.device import to_host
from volumential._runtime.native_c_backend import (
    CPUBackend,
    native_c_available,
)
from volumential.fmm.pde_recurrence import (
    eval_yukawa_2d,
    l2p_helmholtz_2d,
    l2p_helmholtz_3d,
    l2p_laplace_2d,
    l2p_laplace_3d,
    l2p_yukawa_3d,
    p2m_helmholtz_2d,
    p2m_helmholtz_3d,
    p2m_laplace_2d,
    p2m_laplace_3d,
    p2m_yukawa_3d,
)
from volumential.fmm.unified_boxcode.kernels import (
    compile_anterpolate_tab_c,
    compile_dense_gemm_c,
    compile_interpolate_tab_c,
    launch_opencl_1d,
    launch_opencl_2d,
    to_cl,
    unified_anterpolate_schedule,
    unified_dense_gemm_schedule,
    unified_interpolate_schedule,
)
from volumential.fmm.unified_boxcode.proxy_list1 import (
    MAX_PROXY_NODAL_POINTS,
    VALID_LIST1_MODES,
    BoxPartition,
    List1Mode,
    ProxyWindowedList1Plan,
    apply_direct_list1,
    apply_proxy_list1,
    build_box_partition,
    build_cheb_tables_c,
    build_proxy_list1_plan,
    select_list1_mode,
)
from volumential.fmm.unified_boxcode.windows import (
    VALID_KERNEL_KINDS,
    VALID_WINDOW_KINDS,
    KernelKind,
    WindowKind,
    eval_free_space_kernel,
    select_window_parameters,
)


if TYPE_CHECKING:
    import pyopencl as cl


def _require_pyopencl() -> tuple[Any, Any]:
    """Lazily import ``pyopencl`` and ``pyopencl.array`` for OpenCL ops."""
    try:
        import pyopencl as cl_mod
        import pyopencl.array as cla_mod
    except ImportError as exc:
        raise ImportError(
            "Install volumential[gpu] for OpenCL support "
            "(optional dependency 'pyopencl' is not installed)."
        ) from exc
    return cl_mod, cla_mod


BackendChoice = Literal["auto", "opencl", "loopty-c"]
M2LModeChoice = Literal["auto", "monomial_exp", "svd"]
FarFieldP2MMode = Literal["proxy", "recurrence"]


@dataclass(frozen=True)
class UnifiedBoxCodeConfig:
    """Configuration for :class:`UnifiedBoxCodeSolver`.

    Parameters
    ----------
    dim:
        Spatial dimension (``1``, ``2``, or ``3``).
    tol:
        Target relative :math:`L^2` accuracy tolerance in ``(0, 0.1]``
        (matching :class:`~volumential.fmm.taylor_m2l.engine.TaylorM2LConfig`).
    kernel_type:
        Free-space PDE kernel (``"laplace"``, ``"yukawa"``, or ``"helmholtz"``).
    kappa:
        Yukawa screening parameter :math:`\\mu > 0` (when ``kernel_type="yukawa"``).
    helmholtz_k:
        Helmholtz wavenumber :math:`k > 0` (when ``kernel_type="helmholtz"``).
    window_kind:
        Kernel-splitting window family (``"pswf0"``, ``"kb_i0"``,
        ``"kb_smooth"``, ``"kb_es"``, or ``"gaussian"``).
    list1_mode:
        List-1 strategy (``"auto"``, ``"proxy_windowed"``, or ``"direct_p2p"``).
    backend:
        Execution backend (``"auto"``, ``"opencl"``, or ``"loopty-c"``).
        ``"auto"`` prefers ``"loopty-c"`` when a C compiler is available on CPU.
    m2l_mode:
        ``TaylorM2L`` far-field compressor (``"auto"``, ``"monomial_exp"``, or
        ``"svd"``).
    precision:
        ``TaylorM2L`` far-field precision tier (``"auto"``, ``"fp64"``,
        ``"fp32"``, or ``"fp16_mixed"``).
    transform:
        OpenCL schedule transform hint (``"auto"``, ``"cpu"``, or ``"gpu"``).
    r_cut_ratio:
        Optional override for :math:`r_{\\mathrm{cut}} / h`.
    q_ord:
        Optional override for smooth List-1 proxy Chebyshev order.
    q_far:
        Optional override for far-field Gauss--Legendre proxy order.
    level:
        Optional fixed uniform tree refinement level (:math:`2^{\\mathrm{level}}`
        boxes per axis).  If ``None``, chosen automatically from point count and
        ``target_leaf_density``.
    target_leaf_density:
        Target average points per leaf box when ``level is None``.
    sub_div:
        Sub-cell subdivision factor per cutoff radius :math:`r_{\\mathrm{cut}}`.
    exclude_self:
        Whether to exclude the diagonal :math:`j = i` term when sources equal
        targets (standard for point potentials and punctured layer quadrature).
    far_field_p2m_mode:
        Far-field ``P2M`` / ``L2P`` path: ``"proxy"`` (default Chebyshev-to-GL
        box-proxy grid) or ``"recurrence"`` (Wave-14d AVX-512 :math:`O(p^2)`
        scattered-point solid/circular-harmonic ``P2M`` / ``L2P`` directly
        feeding :class:`~volumential.fmm.taylor_m2l.engine.TaylorM2LFarFieldEngine`
        without proxy-grid anterpolation or interpolation).
    """

    dim: int = 3
    tol: float = 1e-6
    kernel_type: KernelKind = "laplace"
    kappa: float = 0.0
    helmholtz_k: float = 0.0
    window_kind: WindowKind = "pswf0"
    list1_mode: List1Mode = "auto"
    backend: BackendChoice = "auto"
    m2l_mode: M2LModeChoice = "auto"
    precision: Literal["auto", "fp64", "fp32", "fp16_mixed"] = "auto"
    transform: str = "auto"
    r_cut_ratio: float | None = None
    q_ord: int | None = None
    q_far: int | None = None
    level: int | None = None
    target_leaf_density: int = 64
    sub_div: int = 2
    exclude_self: bool = True
    far_field_p2m_mode: FarFieldP2MMode = "proxy"

    def __post_init__(self) -> None:
        if self.dim not in (1, 2, 3):
            raise ValueError(f"dim must be in (1, 2, 3), got {self.dim!r}")
        if self.tol <= 0.0 or self.tol > 0.1:
            raise ValueError(f"tol must lie in (0, 0.1], got {self.tol!r}")
        if self.r_cut_ratio is not None and not (0.0 < self.r_cut_ratio <= 1.0):
            raise ValueError(
                f"r_cut_ratio must lie in (0, 1], got {self.r_cut_ratio!r}"
            )
        if not self.exclude_self and self.dim != 1:
            raise ValueError(
                "exclude_self=False is only defined for finite self-kernels "
                "(dim=1); 2D/3D point kernels are singular at r=0"
            )
        if self.kernel_type not in VALID_KERNEL_KINDS:
            raise ValueError(f"Unsupported kernel_type={self.kernel_type!r}")
        if self.window_kind not in VALID_WINDOW_KINDS:
            raise ValueError(f"Unsupported window_kind={self.window_kind!r}")
        if self.list1_mode not in VALID_LIST1_MODES:
            raise ValueError(f"Unsupported list1_mode={self.list1_mode!r}")
        if self.backend not in ("auto", "opencl", "loopty-c"):
            raise ValueError(f"Unsupported backend={self.backend!r}")
        if self.far_field_p2m_mode not in ("proxy", "recurrence"):
            raise ValueError(
                f"Unsupported far_field_p2m_mode={self.far_field_p2m_mode!r}; "
                f"expected 'proxy' or 'recurrence'"
            )
        if self.far_field_p2m_mode == "recurrence" and self.dim not in (2, 3):
            raise ValueError(
                "far_field_p2m_mode='recurrence' requires dim in (2, 3), "
                f"got dim={self.dim}"
            )
        if self.kernel_type == "yukawa" and self.kappa <= 0.0:
            raise ValueError("kappa must be positive for kernel_type='yukawa'")
        if self.kernel_type == "helmholtz" and self.helmholtz_k <= 0.0:
            raise ValueError(
                "helmholtz_k must be positive for kernel_type='helmholtz'"
            )

    @property
    def kernel_param(self) -> float:
        """Return active PDE parameter (``kappa``, ``helmholtz_k``, or ``0.0``)."""
        if self.kernel_type == "yukawa":
            return float(self.kappa)
        if self.kernel_type == "helmholtz":
            return float(self.helmholtz_k)
        return 0.0

    @property
    def effective_backend(self) -> CPUBackend:
        """Resolve ``"auto"`` to ``"loopty-c"`` when available, else ``"opencl"``."""
        if self.backend == "auto":
            return "loopty-c" if native_c_available() else "opencl"
        return cast(CPUBackend, self.backend)


@dataclass(frozen=True)
class UnifiedBoxCodeResult:
    """Result container returned by :class:`UnifiedBoxCodeSolver`.

    Parameters
    ----------
    potential:
        Evaluated potential array matching the input point or node ordering.
    list1_mode_used:
        Resolved List-1 strategy (``"proxy_windowed"`` or ``"direct_p2p"``).
    backend_used:
        Resolved execution backend (``"loopty-c"`` or ``"opencl"``).
    timing_ms:
        Per-stage wall-clock timings in milliseconds.
    metrics:
        Diagnostic metadata (tree level, leaf count, average leaf density,
        proxy orders, cutoff ratio, and Horner polynomial accuracy).
    """

    potential: np.ndarray
    list1_mode_used: Literal["proxy_windowed", "direct_p2p"]
    backend_used: CPUBackend
    timing_ms: dict[str, float]
    metrics: dict[str, Any]


# ---------------------------------------------------------------------------
# 1. Far-Field Bridge to TaylorM2LFarFieldEngine (1D / 2D / 3D)
# ---------------------------------------------------------------------------


def _cheb_to_gl_transfer_matrix(
    xi_gl_leaf: np.ndarray, dim: int, q_far: int
) -> tuple[np.ndarray, np.ndarray]:
    """Build exact ``(n_q_far, n_q_far)`` transfer matrix matching leaf GL order.

    Returns ``(M_c2g, full_modes)`` where ``M_c2g @ Q_cheb = Q_gl`` maps
    tensor-product Chebyshev moments to Gauss--Legendre proxy charges.
    """
    n_q = len(xi_gl_leaf)
    grids = np.meshgrid(*([np.arange(q_far)] * dim), indexing="ij")
    full_modes = np.stack([g.ravel() for g in grids], axis=-1).astype(np.int32)

    v_axes = []
    for a in range(dim):
        x = xi_gl_leaf[:, a]
        va = np.empty((n_q, q_far), dtype=np.float64)
        va[:, 0] = 1.0
        if q_far > 1:
            va[:, 1] = x
        for k in range(2, q_far):
            va[:, k] = 2.0 * x * va[:, k - 1] - va[:, k - 2]
        v_axes.append(va)

    v_nd = v_axes[0][:, full_modes[:, 0]].copy()
    for a in range(1, dim):
        v_nd *= v_axes[a][:, full_modes[:, a]]
    return np.ascontiguousarray(np.linalg.inv(v_nd).T, dtype=np.float64), full_modes


class _TaylorFarFieldBridge:
    """Far-field bridge connecting :class:`BoxPartition` to ``TaylorM2L``."""

    def __init__(
        self,
        queue: cl.CommandQueue,
        partition: BoxPartition,
        *,
        q_far: int,
        config: UnifiedBoxCodeConfig,
    ) -> None:
        self.queue = queue
        self.dim = partition.dim
        self.level = partition.level
        self.far_field_p2m_mode: FarFieldP2MMode = config.far_field_p2m_mode
        self.kernel_type: KernelKind = config.kernel_type
        self.kernel_param: float = config.kernel_param
        self.q_far = 2 if self.far_field_p2m_mode == "recurrence" else int(q_far)
        self.n_q_far = int(self.q_far**self.dim)
        self.backend: CPUBackend = config.effective_backend
        self.transform = config.transform

        width = partition.domain_width
        h = partition.h
        n_side = partition.n_side

        try:
            from volumential.fmm.taylor_m2l import (
                TaylorM2LConfig,
                TaylorM2LFarFieldEngine,
                build_1d_dyadic_plan,
            )
        except ImportError as exc:
            raise ImportError(
                "Install volumential[gpu] for OpenCL support "
                "(required by TaylorM2LFarFieldEngine far-field bridge)."
            ) from exc

        if self.dim == 1:
            plan_1d, _, _ = build_1d_dyadic_plan(
                queue,
                quad_order=self.q_far,
                level=self.level,
                a=0.0,
                b=width,
            )
            tree_or_plan: Any = plan_1d
        elif self.dim == 2:
            try:
                from sumpy.array_context import PyOpenCLArrayContext

                from volumential.mesh.meshgen import MeshGen2D
                from volumential.mesh.tree import build_particle_tree_from_box_tree
            except ImportError as exc:
                raise ImportError(
                    "Install volumential[gpu,bie] (or volumential[inducer]) "
                    "for OpenCL/boxtree support required by _TaylorFarFieldBridge."
                ) from exc
            actx = PyOpenCLArrayContext(queue)
            mesh2 = MeshGen2D(
                self.q_far,
                self.level + 1,
                a=cast(Any, 0.0),
                b=cast(Any, width),
                queue=queue,
            )
            tree_or_plan = build_particle_tree_from_box_tree(
                actx, mesh2.boxtree, mesh2.get_q_points()
            )
        else:
            try:
                from sumpy.array_context import PyOpenCLArrayContext

                from volumential.mesh.meshgen import MeshGen3D
                from volumential.mesh.tree import build_particle_tree_from_box_tree
            except ImportError as exc:
                raise ImportError(
                    "Install volumential[gpu,bie] (or volumential[inducer]) "
                    "for OpenCL/boxtree support required by _TaylorFarFieldBridge."
                ) from exc
            actx = PyOpenCLArrayContext(queue)
            mesh3 = MeshGen3D(
                self.q_far,
                self.level + 1,
                a=cast(Any, 0.0),
                b=cast(Any, width),
                queue=queue,
            )
            tree_or_plan = build_particle_tree_from_box_tree(
                actx, mesh3.boxtree, mesh3.get_q_points()
            )

        t_cfg = TaylorM2LConfig(
            tol=config.tol,
            m2l_mode=config.m2l_mode,
            precision=config.precision,
            kernel_type=config.kernel_type,
            kappa=config.kappa,
            helmholtz_k=config.helmholtz_k,
            backend=self.backend,
            use_native_c=(self.backend == "loopty-c"),
            pde_conforming=False,
            basis=(
                "recurrence" if self.far_field_p2m_mode == "recurrence" else "auto"
            ),
        )
        self.engine = TaylorM2LFarFieldEngine(
            queue,
            tree_or_plan,
            quad_order=self.q_far,
            near_field_table=None,
            config=t_cfg,
            dtype=np.complex128 if config.kernel_type == "helmholtz" else np.float64,
        )
        self.tree = self.engine.tree

        # Match TaylorM2L leaf boxes (in shifted [0, width]^d) to partition.box_ijk
        t_centers = np.asarray(
            to_host(queue, self.tree.box_centers), dtype=np.float64
        )
        if t_centers.ndim == 2 and t_centers.shape[0] == self.dim:
            t_centers = t_centers.T
        elif t_centers.ndim == 1:
            t_centers = t_centers[:, None]
        self.leaf_boxes = np.asarray(
            to_host(queue, self.engine.traversal.target_boxes), dtype=np.int32
        )
        leaf_centers = t_centers[self.leaf_boxes]
        leaf_ijk = np.clip(
            np.floor(leaf_centers / h).astype(np.int64), 0, n_side - 1
        )
        strides = np.array(
            [n_side ** (self.dim - 1 - a) for a in range(self.dim)], dtype=np.int64
        )
        self.leaf_flat = leaf_ijk @ strides

        box_src_starts = np.asarray(
            to_host(queue, self.tree.box_source_starts), dtype=np.int64
        )
        self.leaf_src_starts = box_src_starts[self.leaf_boxes]
        self.n_vol_dofs = int(self.tree.nsources)
        lev_start = int(self.engine._level_start_box_nrs[self.level])
        self.leaf_local_ids = np.ascontiguousarray(
            self.leaf_boxes - lev_start, dtype=np.int32
        )
        self._rec_diag_scale: np.ndarray | None = None
        if self.far_field_p2m_mode == "recurrence":
            self._rec_diag_scale = self._build_recurrence_diag_scale(h)

        # Extract exact local GL coordinates of leaf 0 directly from tree.sources
        s0 = int(self.leaf_src_starts[0])
        c0 = leaf_centers[0]
        src_coords = np.column_stack(
            [
                np.asarray(to_host(queue, self.tree.sources[a]), dtype=np.float64)[
                    s0 : s0 + self.n_q_far
                ]
                for a in range(self.dim)
            ]
        )
        xi_gl_leaf = 2.0 * (src_coords - c0[None, :]) / h
        m_c2g, full_modes = _cheb_to_gl_transfer_matrix(
            xi_gl_leaf, self.dim, self.q_far
        )
        self.m_c2g_t = np.ascontiguousarray(m_c2g.T, dtype=np.float64)
        self.m_g2c_t = np.ascontiguousarray(m_c2g, dtype=np.float64)
        self.full_modes = full_modes
        self.mode_axes = tuple(
            np.ascontiguousarray(full_modes[:, a], dtype=np.int32)
            for a in range(self.dim)
        )

    def _build_recurrence_diag_scale(self, h: float) -> np.ndarray:
        """Compute diagonal scaling mapping Wave-14d scattered recurrence
        modes directly into the leaf basis of :attr:`engine`.
        """
        from volumential.fmm.taylor_m2l import R_CUBE_CIRCUM, SO3BasisSpec

        bas = self.engine.basis_for_level(self.level)
        if not isinstance(bas, SO3BasisSpec):
            return np.ones(bas.n_modes, dtype=np.float64)
        p = bas.order
        n_modes = bas.n_modes
        scale = np.empty(n_modes, dtype=np.float64)
        r_phys = R_CUBE_CIRCUM * float(h)
        alpha = abs(float(self.kernel_param)) * r_phys
        is_bessel = (
            self.kernel_type in ("yukawa", "helmholtz") and bas.param_b > 1e-14
        )
        # ratio_l = (alpha)^l / (2l + 1)!! computed stably without overflow
        ratio = 1.0
        for ell in range(p + 1):
            if is_bessel and ell > 0:
                ratio *= alpha / float(2 * ell + 1)
            rad_factor = float(bas.radial_c0[ell]) * (ratio if is_bessel else 1.0)
            norm_l = math.sqrt((2.0 * ell + 1.0) / (4.0 * math.pi))
            base = ell * ell
            scale[base] = rad_factor * norm_l
            for m in range(1, ell + 1):
                sc = rad_factor * (norm_l if (m & 1) == 0 else -norm_l)
                scale[base + 2 * m - 1] = sc
                scale[base + 2 * m] = sc
        return np.ascontiguousarray(scale, dtype=np.float64)

    def _run_scattered_p2m_real(
        self, partition: BoxPartition, w_real: np.ndarray
    ) -> np.ndarray:
        """Run Wave-14d :math:`O(p^2)` scattered ``P2M`` on *partition*."""
        p = self.engine.order_for_level(self.level)
        starts = partition.box_offsets[:-1].astype(np.int64, copy=False)
        ends = partition.box_offsets[1:].astype(np.int64, copy=False)
        pts = np.ascontiguousarray(partition.pts_sorted, dtype=np.float64)
        ctrs = np.ascontiguousarray(partition.box_centers, dtype=np.float64)
        r_phys = 0.5 * math.sqrt(float(self.dim)) * partition.h
        radii = np.full(partition.n_boxes, r_phys, dtype=np.float64)
        w64 = np.ascontiguousarray(w_real, dtype=np.float64)
        bk: Literal["auto", "loopty-c", "numpy"] = (
            "loopty-c" if self.backend == "loopty-c" else "numpy"
        )
        if self.dim == 3:
            if self.kernel_type == "laplace":
                mp = p2m_laplace_3d(
                    starts,
                    ends,
                    ctrs,
                    radii,
                    pts,
                    w64,
                    p,
                    normalization="schmidt",
                    backend=bk,
                )
            elif self.kernel_type == "yukawa":
                mp = p2m_yukawa_3d(
                    starts,
                    ends,
                    ctrs,
                    radii,
                    pts,
                    w64,
                    p,
                    self.kernel_param,
                    normalization="schmidt",
                    backend=bk,
                )
            else:
                mp = p2m_helmholtz_3d(
                    starts,
                    ends,
                    ctrs,
                    radii,
                    pts,
                    w64,
                    p,
                    self.kernel_param,
                    normalization="schmidt",
                    backend=bk,
                )
        elif self.kernel_type == "laplace":
            mp = p2m_laplace_2d(starts, ends, ctrs, radii, pts, w64, p, backend=bk)
        elif self.kernel_type == "helmholtz":
            mp = p2m_helmholtz_2d(
                starts,
                ends,
                ctrs,
                radii,
                pts,
                w64,
                p,
                self.kernel_param,
                backend=bk,
            )
        else:
            n_modes = 2 * p + 1
            mp = np.zeros((partition.n_boxes, n_modes), dtype=np.float64)
            for b in range(partition.n_boxes):
                s0, e0 = int(starts[b]), int(ends[b])
                if e0 <= s0:
                    continue
                phi = eval_yukawa_2d(
                    pts[s0:e0] - ctrs[b],
                    p,
                    self.kernel_param,
                    radius=r_phys,
                )
                assert isinstance(phi, np.ndarray)
                mp[b] = w64[s0:e0] @ phi
        assert self._rec_diag_scale is not None
        return np.ascontiguousarray(
            mp.astype(np.float64, copy=False) * self._rec_diag_scale[None, :],
            dtype=np.float64,
        )

    def _run_scattered_l2p_real(
        self, partition: BoxPartition, loc_real: np.ndarray
    ) -> np.ndarray:
        """Run Wave-14d :math:`O(p^2)` scattered ``L2P`` on *partition*."""
        p = self.engine.order_for_level(self.level)
        starts = partition.box_offsets[:-1].astype(np.int64, copy=False)
        ends = partition.box_offsets[1:].astype(np.int64, copy=False)
        pts = np.ascontiguousarray(partition.pts_sorted, dtype=np.float64)
        ctrs = np.ascontiguousarray(partition.box_centers, dtype=np.float64)
        r_phys = 0.5 * math.sqrt(float(self.dim)) * partition.h
        radii = np.full(partition.n_boxes, r_phys, dtype=np.float64)
        assert self._rec_diag_scale is not None
        loc_sc = np.ascontiguousarray(
            loc_real.astype(np.float64, copy=False) * self._rec_diag_scale[None, :],
            dtype=np.float64,
        )
        bk: Literal["auto", "loopty-c", "numpy"] = (
            "loopty-c" if self.backend == "loopty-c" else "numpy"
        )
        if self.dim == 3:
            if self.kernel_type == "laplace":
                return np.ascontiguousarray(
                    l2p_laplace_3d(
                        starts,
                        ends,
                        ctrs,
                        radii,
                        pts,
                        loc_sc,
                        p,
                        normalization="schmidt",
                        backend=bk,
                    ),
                    dtype=np.float64,
                )
            if self.kernel_type == "yukawa":
                return np.ascontiguousarray(
                    l2p_yukawa_3d(
                        starts,
                        ends,
                        ctrs,
                        radii,
                        pts,
                        loc_sc,
                        p,
                        self.kernel_param,
                        normalization="schmidt",
                        backend=bk,
                    ),
                    dtype=np.float64,
                )
            return np.ascontiguousarray(
                l2p_helmholtz_3d(
                    starts,
                    ends,
                    ctrs,
                    radii,
                    pts,
                    loc_sc,
                    p,
                    self.kernel_param,
                    normalization="schmidt",
                    backend=bk,
                ),
                dtype=np.float64,
            )
        if self.kernel_type == "laplace":
            return np.ascontiguousarray(
                l2p_laplace_2d(
                    starts, ends, ctrs, radii, pts, loc_sc, p, backend=bk
                ),
                dtype=np.float64,
            )
        if self.kernel_type == "helmholtz":
            return np.ascontiguousarray(
                l2p_helmholtz_2d(
                    starts,
                    ends,
                    ctrs,
                    radii,
                    pts,
                    loc_sc,
                    p,
                    self.kernel_param,
                    backend=bk,
                ),
                dtype=np.float64,
            )
        pot = np.zeros(len(pts), dtype=np.float64)
        for b in range(partition.n_boxes):
            s0, e0 = int(starts[b]), int(ends[b])
            if e0 <= s0:
                continue
            phi = eval_yukawa_2d(
                pts[s0:e0] - ctrs[b], p, self.kernel_param, radius=r_phys
            )
            assert isinstance(phi, np.ndarray)
            pot[s0:e0] = phi @ loc_sc[b]
        return pot

    def _eval_far_recurrence_channel(
        self,
        mp_oct_re: np.ndarray,
        mp_oct_im: np.ndarray | None,
        n_boxes: int,
        valid_t: np.ndarray,
        valid_oct: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray | None]:
        """Translate leaf multipoles directly via M2M -> M2L -> L2L
        (without proxy grid).
        """
        eng = self.engine
        ad = eng.traversal
        dt_w = eng.work_dtype
        mpoles = eng.multipole_expansion_zeros()
        leaf_ids = self.leaf_local_ids[valid_t]
        n_modes = eng.n_modes_for_level(self.level)
        n_lev_boxes = int(
            eng._level_start_box_nrs[self.level + 1]
            - eng._level_start_box_nrs[self.level]
        )

        if eng.is_complex:
            re_buf = np.zeros((n_lev_boxes, n_modes), dtype=dt_w)
            im_buf = np.zeros((n_lev_boxes, n_modes), dtype=dt_w)
            re_buf[leaf_ids] = mp_oct_re[valid_oct].astype(dt_w, copy=False)
            if mp_oct_im is not None:
                im_buf[leaf_ids] = mp_oct_im[valid_oct].astype(dt_w, copy=False)
            if eng._use_native_c:
                mpoles[self.level].re[:] = re_buf
                mpoles[self.level].im[:] = im_buf
            else:
                mpoles[self.level].re.set(re_buf, queue=self.queue)
                mpoles[self.level].im.set(im_buf, queue=self.queue)
        else:
            re_buf = np.zeros((n_lev_boxes, n_modes), dtype=dt_w)
            re_buf[leaf_ids] = mp_oct_re[valid_oct].astype(dt_w, copy=False)
            if eng._use_native_c:
                mpoles[self.level][:] = re_buf
            else:
                mpoles[self.level].set(re_buf, queue=self.queue)

        mpoles, _ = eng.coarsen_multipoles(
            ad.level_start_source_parent_box_nrs, ad.source_parent_boxes, mpoles
        )
        loc, _ = eng.multipole_to_local(
            ad.level_start_target_or_target_parent_box_nrs,
            ad.target_or_target_parent_boxes,
            None,
            None,
            mpoles,
        )
        loc, _ = eng.refine_locals(
            ad.level_start_target_or_target_parent_box_nrs,
            ad.target_or_target_parent_boxes,
            loc,
        )

        loc_oct_re = np.zeros((n_boxes, n_modes), dtype=np.float64)
        if eng.is_complex:
            loc_re_h = np.asarray(to_host(self.queue, loc[self.level].re))
            loc_im_h = np.asarray(to_host(self.queue, loc[self.level].im))
            loc_oct_im = np.zeros((n_boxes, n_modes), dtype=np.float64)
            loc_oct_re[valid_oct] = loc_re_h[leaf_ids]
            loc_oct_im[valid_oct] = loc_im_h[leaf_ids]
            return loc_oct_re, loc_oct_im
        loc_h = np.asarray(to_host(self.queue, loc[self.level]))
        loc_oct_re[valid_oct] = loc_h[leaf_ids]
        return loc_oct_re, None

    def _evaluate_recurrence(
        self, partition: BoxPartition, weights_sorted: np.ndarray
    ) -> tuple[np.ndarray, float]:
        """Evaluate List-2/3/4 far field via Wave-14d scattered ``P2M``/``L2P``."""
        t0 = time.perf_counter()
        is_cplx_k = self.engine.is_complex
        is_cplx_w = bool(np.iscomplexobj(weights_sorted))

        w_re = np.ascontiguousarray(np.real(weights_sorted), dtype=np.float64)
        mp_re = self._run_scattered_p2m_real(partition, w_re)
        mp_im = (
            self._run_scattered_p2m_real(
                partition,
                np.ascontiguousarray(np.imag(weights_sorted), dtype=np.float64),
            )
            if is_cplx_w
            else None
        )

        n_side = partition.n_side
        strides = np.array(
            [n_side ** (self.dim - 1 - a) for a in range(self.dim)],
            dtype=np.int64,
        )
        oct_flat = partition.box_ijk.astype(np.int64) @ strides
        oct_lookup = {int(f): i for i, f in enumerate(oct_flat)}
        t_to_oct = np.array(
            [oct_lookup.get(int(f), -1) for f in self.leaf_flat], dtype=np.int32
        )
        valid = t_to_oct >= 0
        valid_t = np.where(valid)[0]
        valid_oct = t_to_oct[valid]

        if is_cplx_k:
            loc_re, loc_im = self._eval_far_recurrence_channel(
                mp_re, mp_im, partition.n_boxes, valid_t, valid_oct
            )
            assert loc_im is not None
            pot_re = self._run_scattered_l2p_real(partition, loc_re)
            pot_im = self._run_scattered_l2p_real(partition, loc_im)
            pot_far: np.ndarray = pot_re + 1j * pot_im
        else:
            loc_re, _ = self._eval_far_recurrence_channel(
                mp_re, None, partition.n_boxes, valid_t, valid_oct
            )
            pot_re = self._run_scattered_l2p_real(partition, loc_re)
            if mp_im is not None:
                loc_im_only, _ = self._eval_far_recurrence_channel(
                    mp_im, None, partition.n_boxes, valid_t, valid_oct
                )
                pot_im_only = self._run_scattered_l2p_real(partition, loc_im_only)
                pot_far = pot_re + 1j * pot_im_only
            else:
                pot_far = pot_re

        return pot_far, (time.perf_counter() - t0) * 1e3

    def _run_anterp_far(
        self,
        partition: BoxPartition,
        w_real: np.ndarray,
        cheb_tables: tuple[np.ndarray, ...] | None = None,
    ) -> np.ndarray:
        """Anterpolate real point weights to full ``q_far^d`` Chebyshev modes."""
        dim = self.dim
        nb = partition.n_boxes
        nq = self.n_q_far
        inv_hh = 2.0 / partition.h
        q_c = np.empty((nb, nq), dtype=np.float64)
        if self.backend == "loopty-c":
            tabs = (
                build_cheb_tables_c(partition, self.q_far)
                if cheb_tables is None
                else cheb_tables
            )
            fn = compile_anterpolate_tab_c(dim, "float64")
            w_rows = Rows(w_real, offsets=partition.box_offsets)
            zero = np.float64(0.0)
            if dim == 1:
                fn(tabs[0], w_rows, partition.box_pids, self.mode_axes[0], zero, q_c)
            elif dim == 2:
                fn(
                    tabs[0],
                    tabs[1],
                    w_rows,
                    partition.box_pids,
                    self.mode_axes[0],
                    self.mode_axes[1],
                    zero,
                    q_c,
                )
            else:
                fn(
                    tabs[0],
                    tabs[1],
                    tabs[2],
                    w_rows,
                    partition.box_pids,
                    self.mode_axes[0],
                    self.mode_axes[1],
                    self.mode_axes[2],
                    zero,
                    q_c,
                )
            return q_c

        _, cla = _require_pyopencl()
        dt = np.dtype(np.float64)
        offs_dev = to_cl(self.queue, partition.box_offsets)
        q_dev = cla.empty(self.queue, (nb, nq), dtype=dt)
        args: dict[str, Any] = {
            "pts_x": Rows(
                to_cl(self.queue, partition.pts_axes[0]), offsets=offs_dev
            ),
            "weights": Rows(to_cl(self.queue, w_real), offsets=offs_dev),
            "box_centers": to_cl(self.queue, partition.box_centers),
            "mode_ix": to_cl(self.queue, self.mode_axes[0]),
            "inv_half_h": np.float64(inv_hh),
            "q_out": q_dev,
        }
        if dim >= 2:
            args["pts_y"] = Rows(
                to_cl(self.queue, partition.pts_axes[1]), offsets=offs_dev
            )
            args["mode_iy"] = to_cl(self.queue, self.mode_axes[1])
        if dim == 3:
            args["pts_z"] = Rows(
                to_cl(self.queue, partition.pts_axes[2]), offsets=offs_dev
            )
            args["mode_iz"] = to_cl(self.queue, self.mode_axes[2])
        evt = launch_opencl_2d(
            lambda tk, wg=32, owg=1: unified_anterpolate_schedule(
                dim, self.q_far, tk, wg, owg
            ),
            self.queue,
            self.transform,
            nq,
            nb,
            dt,
            args,
        )
        evt.wait()
        return np.asarray(to_host(self.queue, q_dev), dtype=np.float64)

    def _run_interp_far(
        self,
        partition: BoxPartition,
        w_real: np.ndarray,
        u_c: np.ndarray,
        cheb_tables: tuple[np.ndarray, ...] | None = None,
    ) -> np.ndarray:
        """Interpolate full ``q_far^d`` Chebyshev far-field potentials to points."""
        dim = self.dim
        n_pts = len(w_real)
        inv_hh = 2.0 / partition.h
        pot = np.empty(n_pts, dtype=np.float64)
        if self.backend == "loopty-c":
            tabs = (
                build_cheb_tables_c(partition, self.q_far)
                if cheb_tables is None
                else cheb_tables
            )
            fn = compile_interpolate_tab_c(dim, "float64")
            w_rows = Rows(w_real, offsets=partition.box_offsets)
            p_rows = Rows(pot, offsets=partition.box_offsets)
            u_contig = np.ascontiguousarray(u_c, dtype=np.float64)
            kz = np.float64(0.0)
            if dim == 1:
                fn(
                    tabs[0],
                    w_rows,
                    partition.box_pids,
                    self.mode_axes[0],
                    kz,
                    u_contig,
                    p_rows,
                )
            elif dim == 2:
                fn(
                    tabs[0],
                    tabs[1],
                    w_rows,
                    partition.box_pids,
                    self.mode_axes[0],
                    self.mode_axes[1],
                    kz,
                    u_contig,
                    p_rows,
                )
            else:
                fn(
                    tabs[0],
                    tabs[1],
                    tabs[2],
                    w_rows,
                    partition.box_pids,
                    self.mode_axes[0],
                    self.mode_axes[1],
                    self.mode_axes[2],
                    kz,
                    u_contig,
                    p_rows,
                )
            return pot

        u_c_t = np.ascontiguousarray(u_c.T, dtype=np.float64)
        c_axes = [
            np.ascontiguousarray(partition.box_centers[:, a], dtype=np.float64)
            for a in range(dim)
        ]

        _, cla = _require_pyopencl()
        dt = np.dtype(np.float64)
        offs_dev = to_cl(self.queue, partition.box_offsets)
        pot_dev = cla.empty(self.queue, (n_pts,), dtype=dt)
        args: dict[str, Any] = {
            "pts_x": Rows(
                to_cl(self.queue, partition.pts_axes[0]), offsets=offs_dev
            ),
            "weights": Rows(to_cl(self.queue, w_real), offsets=offs_dev),
            "box_cx": to_cl(self.queue, c_axes[0]),
            "mode_ix": to_cl(self.queue, self.mode_axes[0]),
            "inv_half_h": np.float64(inv_hh),
            "k_smooth_zero": np.float64(0.0),
            "u_modes_t": to_cl(self.queue, u_c_t),
            "pot_out": Rows(pot_dev, offsets=offs_dev),
        }
        if dim >= 2:
            args["pts_y"] = Rows(
                to_cl(self.queue, partition.pts_axes[1]), offsets=offs_dev
            )
            args["box_cy"] = to_cl(self.queue, c_axes[1])
            args["mode_iy"] = to_cl(self.queue, self.mode_axes[1])
        if dim == 3:
            args["pts_z"] = Rows(
                to_cl(self.queue, partition.pts_axes[2]), offsets=offs_dev
            )
            args["box_cz"] = to_cl(self.queue, c_axes[2])
            args["mode_iz"] = to_cl(self.queue, self.mode_axes[2])
        tk = "cpu" if self.transform == "auto" else self.transform
        evt = launch_opencl_1d(
            unified_interpolate_schedule(dim, self.q_far, transform=tk),
            self.queue,
            dt,
            args,
        )
        evt.wait()
        return np.asarray(to_host(self.queue, pot_dev), dtype=np.float64)

    def _run_gemm(self, mat_a: np.ndarray, mat_b: np.ndarray) -> np.ndarray:
        """Apply transfer GEMM via ``loopty-c`` or ``opencl``."""
        m_rows, _ = mat_a.shape
        _, n_cols = mat_b.shape
        if self.backend == "loopty-c":
            out = np.empty((m_rows, n_cols), dtype=np.float64)
            compile_dense_gemm_c("float64")(mat_a, mat_b, out)
            return out
        _, cla = _require_pyopencl()
        c_dev = cla.empty(self.queue, (m_rows, n_cols), dtype=np.float64)
        evt = launch_opencl_2d(
            unified_dense_gemm_schedule,
            self.queue,
            self.transform,
            n_cols,
            m_rows,
            np.dtype(np.float64),
            {
                "mat_a": to_cl(self.queue, mat_a),
                "mat_b": to_cl(self.queue, mat_b),
                "mat_c": c_dev,
            },
        )
        evt.wait()
        return np.asarray(to_host(self.queue, c_dev), dtype=np.float64)

    def _eval_far_gl_channel(
        self,
        q_gl_chan: np.ndarray,
        n_boxes: int,
        valid_t: np.ndarray,
        valid_oct: np.ndarray,
        all_dense_contig: bool,
        dtype: Any,
    ) -> np.ndarray:
        """Run one ``TaylorM2L`` far-field pass for a single compatible channel."""
        n_q = self.n_q_far
        n_t = len(self.leaf_flat)
        src_flat = np.zeros(self.n_vol_dofs, dtype=dtype)
        if all_dense_contig:
            src_flat.reshape(n_t, n_q)[:] = q_gl_chan[valid_oct]
        else:
            for ti, oi in zip(valid_t, valid_oct, strict=False):
                s0 = int(self.leaf_src_starts[ti])
                src_flat[s0 : s0 + n_q] = q_gl_chan[oi]

        if self.backend == "loopty-c":
            src_arg: Any = src_flat
        else:
            _, cla = _require_pyopencl()
            src_arg = cla.to_device(self.queue, src_flat)
        ad = self.engine.traversal
        mp, _ = self.engine.form_multipoles(
            ad.level_start_source_box_nrs, ad.source_boxes, (src_arg,)
        )
        mp, _ = self.engine.coarsen_multipoles(
            ad.level_start_source_parent_box_nrs, ad.source_parent_boxes, mp
        )
        loc, _ = self.engine.multipole_to_local(
            ad.level_start_target_or_target_parent_box_nrs,
            ad.target_or_target_parent_boxes,
            None,
            None,
            mp,
        )
        loc, _ = self.engine.refine_locals(
            ad.level_start_target_or_target_parent_box_nrs,
            ad.target_or_target_parent_boxes,
            loc,
        )
        pot_tuple, _ = self.engine.eval_locals(
            ad.level_start_target_box_nrs, ad.target_boxes, loc
        )
        pot_flat = np.asarray(to_host(self.queue, pot_tuple[0]), dtype=dtype)

        u_gl = np.zeros((n_boxes, n_q), dtype=dtype)
        if all_dense_contig:
            u_gl[valid_oct] = pot_flat.reshape(n_t, n_q)
        else:
            for ti, oi in zip(valid_t, valid_oct, strict=False):
                s0 = int(self.leaf_src_starts[ti])
                u_gl[oi] = pot_flat[s0 : s0 + n_q]
        return u_gl

    def evaluate(
        self, partition: BoxPartition, weights_sorted: np.ndarray
    ) -> tuple[np.ndarray, float]:
        """Evaluate exact List-2/3/4 far field on *partition* via ``TaylorM2L``."""
        if self.far_field_p2m_mode == "recurrence":
            return self._evaluate_recurrence(partition, weights_sorted)
        t0 = time.perf_counter()
        is_cplx_k = self.engine.is_complex
        is_cplx_w = bool(np.iscomplexobj(weights_sorted))
        is_cplx = is_cplx_k or is_cplx_w

        w_re = np.ascontiguousarray(np.real(weights_sorted), dtype=np.float64)
        far_tabs = (
            build_cheb_tables_c(partition, self.q_far)
            if self.backend == "loopty-c"
            else None
        )
        q_c_re = self._run_anterp_far(partition, w_re, cheb_tables=far_tabs)
        q_gl_re = self._run_gemm(q_c_re, self.m_c2g_t)
        q_gl_im: np.ndarray | None = None
        if is_cplx_w:
            w_im = np.ascontiguousarray(np.imag(weights_sorted), dtype=np.float64)
            q_c_im = self._run_anterp_far(partition, w_im, cheb_tables=far_tabs)
            q_gl_im = self._run_gemm(q_c_im, self.m_c2g_t)

        # Map partition boxes -> TaylorM2L leaf array
        n_side = partition.n_side
        strides = np.array(
            [n_side ** (self.dim - 1 - a) for a in range(self.dim)], dtype=np.int64
        )
        oct_flat = partition.box_ijk.astype(np.int64) @ strides
        oct_lookup = {int(f): i for i, f in enumerate(oct_flat)}
        t_to_oct = np.array(
            [oct_lookup.get(int(f), -1) for f in self.leaf_flat], dtype=np.int32
        )

        n_q = self.n_q_far
        valid = t_to_oct >= 0
        valid_t = np.where(valid)[0]
        valid_oct = t_to_oct[valid]
        all_dense_contig = bool(
            len(valid_t) == len(t_to_oct)
            and np.all(self.leaf_src_starts == np.arange(len(t_to_oct)) * n_q)
        )

        if is_cplx_k:
            q_gl_c = (
                (q_gl_re + 1j * q_gl_im)
                if q_gl_im is not None
                else q_gl_re.astype(np.complex128, copy=False)
            )
            u_gl = self._eval_far_gl_channel(
                q_gl_c,
                partition.n_boxes,
                valid_t,
                valid_oct,
                all_dense_contig,
                np.complex128,
            )
        else:
            u_gl_re = self._eval_far_gl_channel(
                q_gl_re,
                partition.n_boxes,
                valid_t,
                valid_oct,
                all_dense_contig,
                np.float64,
            )
            if q_gl_im is not None:
                u_gl_im = self._eval_far_gl_channel(
                    q_gl_im,
                    partition.n_boxes,
                    valid_t,
                    valid_oct,
                    all_dense_contig,
                    np.float64,
                )
                u_gl = u_gl_re + 1j * u_gl_im
            else:
                u_gl = u_gl_re

        u_c_re = self._run_gemm(np.ascontiguousarray(np.real(u_gl)), self.m_g2c_t)
        pot_re = self._run_interp_far(partition, w_re, u_c_re, cheb_tables=far_tabs)
        if is_cplx:
            u_c_im = self._run_gemm(
                np.ascontiguousarray(np.imag(u_gl)), self.m_g2c_t
            )
            pot_im = self._run_interp_far(
                partition, w_re, u_c_im, cheb_tables=far_tabs
            )
            pot_far: np.ndarray = pot_re + 1j * pot_im
        else:
            pot_far = pot_re

        return pot_far, (time.perf_counter() - t0) * 1e3


class _NativeCPUFarFieldBridge:
    """Pure-CPU Loopty-C List-2+ far-field bridge without OpenCL or boxtree."""

    def __init__(
        self,
        partition: BoxPartition,
        *,
        q_far: int,
        config: UnifiedBoxCodeConfig,
    ) -> None:
        self.dim = partition.dim
        self.level = partition.level
        self.q_far = int(q_far)
        self.n_q_far = int(self.q_far**self.dim)
        self.kernel_type: KernelKind = config.kernel_type
        self.kernel_param: float = config.kernel_param
        self.is_complex_kernel = self.kernel_type == "helmholtz"

        gl_x, _ = leggauss(self.q_far)
        grids = np.meshgrid(*([gl_x] * self.dim), indexing="ij")
        self.xi_gl = np.ascontiguousarray(
            np.stack([g.ravel() for g in grids], axis=-1), dtype=np.float64
        )
        m_c2g, full_modes = _cheb_to_gl_transfer_matrix(
            self.xi_gl, self.dim, self.q_far
        )
        self.m_c2g_t = np.ascontiguousarray(m_c2g.T, dtype=np.float64)
        self.m_g2c_t = np.ascontiguousarray(m_c2g, dtype=np.float64)
        self.mode_axes = tuple(
            np.ascontiguousarray(full_modes[:, a], dtype=np.int32)
            for a in range(self.dim)
        )

    def _run_anterp_far(
        self,
        partition: BoxPartition,
        w_real: np.ndarray,
        cheb_tables: tuple[np.ndarray, ...],
    ) -> np.ndarray:
        """Anterpolate real point weights to full ``q_far^d`` Chebyshev modes."""
        nb = partition.n_boxes
        nq = self.n_q_far
        dim = self.dim
        knl = compile_anterpolate_tab_c(dim, np.dtype(np.float64))
        q_c = np.empty((nb, nq), dtype=np.float64)
        w_rows = Rows(
            np.ascontiguousarray(w_real, dtype=np.float64),
            offsets=partition.box_offsets,
        )
        zero = np.float64(0.0)
        if dim == 1:
            knl(
                cheb_tables[0],
                w_rows,
                partition.box_pids,
                self.mode_axes[0],
                zero,
                q_c,
            )
        elif dim == 2:
            knl(
                cheb_tables[0],
                cheb_tables[1],
                w_rows,
                partition.box_pids,
                self.mode_axes[0],
                self.mode_axes[1],
                zero,
                q_c,
            )
        else:
            knl(
                cheb_tables[0],
                cheb_tables[1],
                cheb_tables[2],
                w_rows,
                partition.box_pids,
                self.mode_axes[0],
                self.mode_axes[1],
                self.mode_axes[2],
                zero,
                q_c,
            )
        return q_c

    def _run_interp_far(
        self,
        partition: BoxPartition,
        u_c: np.ndarray,
        cheb_tables: tuple[np.ndarray, ...],
    ) -> np.ndarray:
        """Interpolate full ``q_far^d`` Chebyshev far-field potentials to points."""
        dim = self.dim
        n_pts = len(partition.pts_sorted)
        knl = compile_interpolate_tab_c(dim, np.dtype(np.float64))
        pot = np.empty(n_pts, dtype=np.float64)
        p_rows = Rows(pot, offsets=partition.box_offsets)
        w_zero = Rows(
            np.zeros(n_pts, dtype=np.float64), offsets=partition.box_offsets
        )
        kz = np.float64(0.0)
        u_contig = np.ascontiguousarray(u_c, dtype=np.float64)
        if dim == 1:
            knl(
                cheb_tables[0],
                w_zero,
                partition.box_pids,
                self.mode_axes[0],
                kz,
                u_contig,
                p_rows,
            )
        elif dim == 2:
            knl(
                cheb_tables[0],
                cheb_tables[1],
                w_zero,
                partition.box_pids,
                self.mode_axes[0],
                self.mode_axes[1],
                kz,
                u_contig,
                p_rows,
            )
        else:
            knl(
                cheb_tables[0],
                cheb_tables[1],
                cheb_tables[2],
                w_zero,
                partition.box_pids,
                self.mode_axes[0],
                self.mode_axes[1],
                self.mode_axes[2],
                kz,
                u_contig,
                p_rows,
            )
        return pot

    def _run_gemm(self, mat_a: np.ndarray, mat_b: np.ndarray) -> np.ndarray:
        """Apply transfer GEMM via Loopty-C."""
        knl = compile_dense_gemm_c(np.dtype(np.float64))
        out = np.empty((mat_a.shape[0], mat_b.shape[1]), dtype=np.float64)
        knl(
            np.ascontiguousarray(mat_a, dtype=np.float64),
            np.ascontiguousarray(mat_b, dtype=np.float64),
            out,
        )
        return out

    def evaluate(
        self, partition: BoxPartition, w_sorted: np.ndarray
    ) -> tuple[np.ndarray, float]:
        """Evaluate exact List-2+ far field on *partition* purely on CPU."""
        t0 = time.perf_counter()
        is_cplx_w = bool(np.iscomplexobj(w_sorted))
        is_cplx_out = self.is_complex_kernel or is_cplx_w
        cheb_tabs = build_cheb_tables_c(partition, self.q_far)

        w_re = np.ascontiguousarray(np.real(w_sorted), dtype=np.float64)
        q_gl_re = self._run_gemm(
            self._run_anterp_far(partition, w_re, cheb_tabs), self.m_c2g_t
        )
        if is_cplx_w:
            w_im = np.ascontiguousarray(np.imag(w_sorted), dtype=np.float64)
            q_gl_im = self._run_gemm(
                self._run_anterp_far(partition, w_im, cheb_tabs), self.m_c2g_t
            )
            q_gl: np.ndarray = q_gl_re + 1j * q_gl_im
        else:
            q_gl = q_gl_re

        nb = partition.n_boxes
        nq = self.n_q_far
        dim = self.dim
        x_gl = (
            partition.box_centers[:, None, :]
            + (0.5 * partition.h) * self.xi_gl[None, :, :]
        )
        ijk = partition.box_ijk
        u_gl = np.zeros(
            (nb, nq), dtype=np.complex128 if is_cplx_out else np.float64
        )

        for bt in range(nb):
            far_src = np.flatnonzero(
                np.max(np.abs(ijk - ijk[bt]), axis=1) >= 2
            )
            if far_src.size == 0:
                continue
            src_pts = x_gl[far_src].reshape(-1, dim)
            diff = x_gl[bt][:, None, :] - src_pts[None, :, :]
            dist = np.linalg.norm(diff, axis=-1)
            k_mat = eval_free_space_kernel(
                dist,
                dim=dim,
                kernel_type=self.kernel_type,
                param=self.kernel_param,
            )
            u_gl[bt] = k_mat @ q_gl[far_src].ravel()

        if is_cplx_out:
            u_c_re = self._run_gemm(
                np.ascontiguousarray(np.real(u_gl), dtype=np.float64),
                self.m_g2c_t,
            )
            u_c_im = self._run_gemm(
                np.ascontiguousarray(np.imag(u_gl), dtype=np.float64),
                self.m_g2c_t,
            )
            pot_far: np.ndarray = self._run_interp_far(
                partition, u_c_re, cheb_tabs
            ) + 1j * self._run_interp_far(partition, u_c_im, cheb_tabs)
        else:
            u_c = self._run_gemm(
                np.ascontiguousarray(u_gl, dtype=np.float64), self.m_g2c_t
            )
            pot_far = self._run_interp_far(partition, u_c, cheb_tabs)

        return pot_far, (time.perf_counter() - t0) * 1e3


# ---------------------------------------------------------------------------
# 2. Unified Box-Code Engine (Point, Layer, and Volume Potentials)
# ---------------------------------------------------------------------------


class UnifiedBoxCodeSolver:
    """Unified 1D/2D/3D Box-Code Engine for point, layer, and volume potentials.

    Parameters
    ----------
    queue:
        Optional PyOpenCL command queue (required for ``backend="opencl"`` and
        OpenCL/``TaylorM2L`` tree bridges; may be ``None`` for pure-CPU
        ``backend="loopty-c"`` solves).
    config:
        :class:`UnifiedBoxCodeConfig` controlling dimension, kernel, tolerance,
        window family, List-1 mode, and execution backend.
    """

    def __init__(
        self,
        queue: cl.CommandQueue | None = None,
        config: UnifiedBoxCodeConfig | None = None,
    ) -> None:
        self.config = UnifiedBoxCodeConfig() if config is None else config
        if self.config.effective_backend == "opencl":
            _require_pyopencl()
            if queue is None:
                raise ValueError(
                    "UnifiedBoxCodeSolver(backend='opencl') requires an OpenCL "
                    "command queue; pass queue=... or use backend='loopty-c'."
                )
        self.queue = queue
        self._far_bridge_cache: dict[
            tuple[int, int, float], _TaylorFarFieldBridge | _NativeCPUFarFieldBridge
        ] = {}

    def _choose_level(self, n_pts: int) -> int:
        """Select a uniform tree refinement level from point count."""
        if self.config.level is not None:
            return int(self.config.level)
        dim = self.config.dim
        target_leaves = max(1.0, n_pts / max(1, self.config.target_leaf_density))
        lev = round(math.log(target_leaves, 1 << dim))
        return max(2, min(6, lev))

    def _get_far_bridge(
        self, partition: BoxPartition, q_far: int
    ) -> _TaylorFarFieldBridge | _NativeCPUFarFieldBridge:
        """Return cached far-field bridge for ``(level, q_far, w)``."""
        key = (partition.level, int(q_far), round(partition.domain_width, 12))
        if key not in self._far_bridge_cache:
            if self.queue is None:
                self._far_bridge_cache[key] = _NativeCPUFarFieldBridge(
                    partition, q_far=q_far, config=self.config
                )
            else:
                self._far_bridge_cache[key] = _TaylorFarFieldBridge(
                    self.queue, partition, q_far=q_far, config=self.config
                )
        return self._far_bridge_cache[key]

    def solve_points(
        self,
        points: np.ndarray,
        weights: np.ndarray,
    ) -> UnifiedBoxCodeResult:
        """Evaluate the discrete point-cloud potential :math:`u(\\mathbf{x}_i)`.

        Computes the sum over :math:`j \\neq i` of
        :math:`K_\\zeta(\\|\\mathbf{x}_i - \\mathbf{x}_j\\|) w_j`.

        Parameters
        ----------
        points:
            Point coordinates of shape ``(n_pts, dim)`` (or ``(n_pts,)`` in 1D).
        weights:
            Source charge weights of shape ``(n_pts,)`` (real or complex).
        """
        t_all = time.perf_counter()
        pts = np.asarray(points, dtype=np.float64)
        if pts.ndim == 1 and self.config.dim == 1:
            pts = pts[:, None]
        if pts.ndim != 2 or pts.shape[1] != self.config.dim:
            raise ValueError(
                f"Expected points shape (n_pts, {self.config.dim}), got {pts.shape}"
            )
        w = np.asarray(weights)
        if w.ndim != 1 or len(w) != len(pts):
            raise ValueError(f"Expected weights shape ({len(pts)},), got {w.shape}")

        # Shift domain to [0, domain_width]^d so MeshGen/TaylorM2L match any bbox
        lo_raw = pts.min(axis=0)
        hi_raw = pts.max(axis=0)
        span = float(np.max(hi_raw - lo_raw))
        width = max(span * 1.04, 1e-6)
        center = 0.5 * (lo_raw + hi_raw)
        origin = center - 0.5 * width
        pts_shifted = np.ascontiguousarray(pts - origin[None, :], dtype=np.float64)

        level = self._choose_level(len(pts))
        t_part0 = time.perf_counter()
        partition = build_box_partition(
            pts_shifted,
            level=level,
            domain_lo=np.zeros(self.config.dim, dtype=np.float64),
            domain_width=width,
        )
        part_ms = (time.perf_counter() - t_part0) * 1e3
        w_sorted = np.ascontiguousarray(w[partition.order])

        backend = self.config.effective_backend
        param = self.config.kernel_param
        sel = select_window_parameters(
            self.config.dim,
            self.config.tol,
            kernel_type=self.config.kernel_type,
            param_h=abs(param) * partition.h,
            window_kind=self.config.window_kind,
        )
        q_far = sel.q_far if self.config.q_far is None else int(self.config.q_far)

        if self.config.list1_mode == "auto":
            mode_used = select_list1_mode(
                self.config.dim,
                partition.avg_leaf_density,
                self.config.tol,
                kernel_type=self.config.kernel_type,
            )
            eff_q_plan = (
                sel.q_ord if self.config.q_ord is None else self.config.q_ord
            )
            if (
                mode_used == "proxy_windowed"
                and eff_q_plan**self.config.dim > MAX_PROXY_NODAL_POINTS
            ):
                mode_used = "direct_p2p"
        else:
            mode_used = cast(
                Literal["proxy_windowed", "direct_p2p"], self.config.list1_mode
            )

        # Stage A: Far Field via TaylorM2L (non-empty only when level >= 2)
        if level >= 2:
            bridge = self._get_far_bridge(partition, q_far)
            pot_far, far_ms = bridge.evaluate(partition, w_sorted)
        else:
            is_cplx = self.config.kernel_type == "helmholtz" or bool(
                np.iscomplexobj(w)
            )
            pot_far = np.zeros(
                len(pts), dtype=np.complex128 if is_cplx else np.float64
            )
            far_ms = 0.0

        # Stage B: Near Field (List 1)
        timing: dict[str, float] = {"partition_ms": part_ms, "far_field_ms": far_ms}
        metrics: dict[str, Any] = {
            "dim": self.config.dim,
            "n_pts": len(pts),
            "level": level,
            "n_boxes": partition.n_boxes,
            "avg_leaf_density": partition.avg_leaf_density,
            "q_far": q_far,
            "far_field_p2m_mode": self.config.far_field_p2m_mode,
        }

        if mode_used == "proxy_windowed":
            plan: ProxyWindowedList1Plan = build_proxy_list1_plan(
                partition,
                tol=self.config.tol,
                kernel_type=self.config.kernel_type,
                param=param,
                window_kind=self.config.window_kind,
                r_cut_ratio=self.config.r_cut_ratio,
                q_ord=self.config.q_ord,
                sub_div=self.config.sub_div,
            )
            pot_l1, l1_stages = apply_proxy_list1(
                partition,
                plan,
                w_sorted,
                backend=backend,
                queue=self.queue,
                transform=self.config.transform,
                exclude_self=self.config.exclude_self,
            )
            timing.update(l1_stages)
            timing["list1_setup_ms"] = plan.setup_ms
            metrics.update(
                {
                    "window_kind": plan.window.window_kind,
                    "q_ord": plan.q_ord,
                    "n_ball_modes": len(plan.modes),
                    "r_cut": plan.r_cut,
                    "r_cut_ratio": plan.r_cut / partition.h,
                    "horner_err": plan.window.horner_err,
                }
            )
        else:
            pot_l1, direct_ms = apply_direct_list1(
                partition,
                w_sorted,
                kernel_type=self.config.kernel_type,
                param=param,
                backend=backend,
                queue=self.queue,
                transform=self.config.transform,
                exclude_self=self.config.exclude_self,
                tol=self.config.tol,
            )
            timing["total_list1_ms"] = direct_ms

        pot_sorted = pot_far + pot_l1
        pot_out = np.ascontiguousarray(pot_sorted[partition.inv_order])
        timing["total_ms"] = (time.perf_counter() - t_all) * 1e3

        return UnifiedBoxCodeResult(
            potential=pot_out,
            list1_mode_used=mode_used,
            backend_used=backend,
            timing_ms=timing,
            metrics=metrics,
        )

    def solve_layer(
        self,
        nodes: np.ndarray,
        density: np.ndarray,
        quad_weights: np.ndarray,
    ) -> UnifiedBoxCodeResult:
        """Evaluate a curve (2D) or surface (3D) single-layer potential.

        Routes the globally smooth split :math:`K_{\\mathrm{smooth}}` through
        :math:`B_d`-canonical proxy-volume orbits and restricts local pairwise
        interactions strictly to :math:`r < r_{\\mathrm{cut}}`.

        Parameters
        ----------
        nodes:
            Boundary quadrature nodes of shape ``(n_nodes, dim)``.
        density:
            Layer density :math:`\\sigma(\\mathbf{y}_j)` of shape ``(n_nodes,)``.
        quad_weights:
            Quadrature weights :math:`\\Delta s_j` of shape ``(n_nodes,)``.
        """
        eff_weights = np.asarray(density) * np.asarray(quad_weights)
        res = self.solve_points(nodes, eff_weights)
        res.metrics["potential_type"] = "layer"
        return res

    def solve_volume(
        self,
        box_weights: np.ndarray,
        *,
        src_func: np.ndarray | None = None,
        points: np.ndarray | None = None,
        tree: Any = None,
        quad_order: int | None = None,
        near_field_table: Any = None,
    ) -> UnifiedBoxCodeResult:
        """Evaluate a volume potential through the unified box-code engine.

        When *tree* and *quad_order* (and optional *near_field_table*) are
        supplied, dispatches directly to
        :class:`~volumential.fmm.taylor_m2l.engine.TaylorM2LFarFieldEngine`.
        Otherwise evaluates volume quadrature nodes *points* and *box_weights*
        through :meth:`solve_points`.
        """
        if tree is not None and quad_order is not None:
            if near_field_table is None:
                raise ValueError(
                    "solve_volume(..., tree=..., quad_order=...) requires a "
                    "non-None near_field_table so List-1 near-field "
                    "interactions are included; pass points=... without tree "
                    "to use the unified quadrature-node path."
                )
            t0 = time.perf_counter()
            backend = self.config.effective_backend
            try:
                from volumential.fmm.taylor_m2l import (
                    TaylorM2LConfig,
                    TaylorM2LFarFieldEngine,
                )
            except ImportError as exc:
                raise ImportError(
                    "Install volumential[gpu] for OpenCL support "
                    "(required by solve_volume(..., tree=..., quad_order=...))."
                ) from exc
            is_cplx_k = self.config.kernel_type == "helmholtz"
            t_cfg = TaylorM2LConfig(
                tol=self.config.tol,
                m2l_mode=self.config.m2l_mode,
                kernel_type=self.config.kernel_type,
                kappa=self.config.kappa,
                helmholtz_k=self.config.helmholtz_k,
                backend=backend,
                use_native_c=(backend == "loopty-c"),
            )
            if self.queue is None:
                raise ValueError(
                    "solve_volume(..., tree=..., quad_order=...) requires an "
                    "OpenCL command queue."
                )
            engine = TaylorM2LFarFieldEngine(
                self.queue,
                tree,
                quad_order=int(quad_order),
                near_field_table=near_field_table,
                config=t_cfg,
                dtype=np.complex128 if is_cplx_k else np.float64,
            )
            w_arr = np.ascontiguousarray(box_weights)
            f_arr = (
                np.ones_like(w_arr)
                if src_func is None
                else np.ascontiguousarray(src_func)
            )

            def _run_native_channel(wc: np.ndarray, fc: np.ndarray) -> np.ndarray:
                if backend == "loopty-c":
                    w_arg: Any = wc
                    f_arg: Any = fc
                else:
                    _, cla_mod = _require_pyopencl()
                    w_arg = cla_mod.to_device(self.queue, wc)
                    f_arg = cla_mod.to_device(self.queue, fc)
                return np.asarray(to_host(self.queue, engine.solve(w_arg, f_arg)))

            if not is_cplx_k and (np.iscomplexobj(w_arr) or np.iscomplexobj(f_arr)):
                pot_re = _run_native_channel(
                    np.ascontiguousarray(np.real(w_arr), dtype=np.float64),
                    np.ascontiguousarray(np.real(f_arr), dtype=np.float64),
                )
                pot_im = _run_native_channel(
                    np.ascontiguousarray(np.imag(w_arr), dtype=np.float64),
                    np.ascontiguousarray(np.imag(f_arr), dtype=np.float64),
                )
                pot_host: np.ndarray = pot_re + 1j * pot_im
            else:
                pot_host = _run_native_channel(w_arr, f_arr)
            ms = (time.perf_counter() - t0) * 1e3
            return UnifiedBoxCodeResult(
                potential=pot_host,
                list1_mode_used="proxy_windowed",
                backend_used=backend,
                timing_ms={"total_ms": ms},
                metrics={
                    "potential_type": "volume_native",
                    "quad_order": int(quad_order),
                },
            )

        if points is None:
            raise ValueError(
                "solve_volume requires either (tree, quad_order) or "
                "quadrature points"
            )
        res = self.solve_points(points, box_weights)
        res.metrics["potential_type"] = "volume_quadrature"
        return res


def make_unified_boxcode_solver(
    queue: cl.CommandQueue | None = None,
    *,
    dim: int = 3,
    tol: float = 1e-6,
    kernel_type: KernelKind = "laplace",
    kappa: float = 0.0,
    helmholtz_k: float = 0.0,
    window_kind: WindowKind = "pswf0",
    list1_mode: List1Mode = "auto",
    backend: BackendChoice = "auto",
    m2l_mode: M2LModeChoice = "auto",
    precision: Literal["auto", "fp64", "fp32", "fp16_mixed"] = "auto",
    transform: str = "auto",
    r_cut_ratio: float | None = None,
    q_ord: int | None = None,
    q_far: int | None = None,
    level: int | None = None,
    target_leaf_density: int = 64,
    sub_div: int = 2,
    exclude_self: bool = True,
    far_field_p2m_mode: FarFieldP2MMode = "proxy",
) -> UnifiedBoxCodeSolver:
    """Factory creating a configured :class:`UnifiedBoxCodeSolver`."""
    cfg = UnifiedBoxCodeConfig(
        dim=dim,
        tol=tol,
        kernel_type=kernel_type,
        kappa=kappa,
        helmholtz_k=helmholtz_k,
        window_kind=window_kind,
        list1_mode=list1_mode,
        backend=backend,
        m2l_mode=m2l_mode,
        precision=precision,
        transform=transform,
        r_cut_ratio=r_cut_ratio,
        q_ord=q_ord,
        q_far=q_far,
        level=level,
        target_leaf_density=target_leaf_density,
        sub_div=sub_div,
        exclude_self=exclude_self,
        far_field_p2m_mode=far_field_p2m_mode,
    )
    return UnifiedBoxCodeSolver(queue, cfg)


__all__ = [
    "BackendChoice",
    "FarFieldP2MMode",
    "M2LModeChoice",
    "UnifiedBoxCodeConfig",
    "UnifiedBoxCodeResult",
    "UnifiedBoxCodeSolver",
    "make_unified_boxcode_solver",
]
