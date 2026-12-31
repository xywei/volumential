# SPDX-License-Identifier: MIT
"""Unified Box Code + local-ball layer-potential solver configuration and driver."""

from __future__ import annotations

import math
import time
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Literal, cast

import numpy as np

from volumential._runtime.native_c_backend import native_c_available
from volumential.fmm.unified_boxcode.local_ball_layer.far_field import (
    SparseSurfaceFarFieldBridge,
    _build_cheb_val_deriv_tables_c,
    _NativeCPUSurfaceFarFieldBridge,
)
from volumential.fmm.unified_boxcode.local_ball_layer.list1 import (
    _apply_direct_2d_laplace_mrhs,
    _apply_direct_dl_list1,
    _apply_direct_stokeslet_list1,
    _apply_proxy_dl_list1,
    _apply_proxy_stokeslet_list1,
)
from volumential.fmm.unified_boxcode.local_ball_layer.local_ball import (
    LocalBallPlan2D,
    LocalBallPlan3D,
    apply_local_ball_2d,
    apply_local_ball_3d,
    build_local_ball_plan_2d,
    build_local_ball_plan_3d,
)
from volumential.fmm.unified_boxcode.local_ball_layer.meshes import (
    VALID_LAYER_KERNELS,
    VALID_LAYER_LIST1_MODES,
    VALID_POTENTIAL_KINDS,
    CurvePanelMesh2D,
    LayerKernelKind,
    LayerList1Mode,
    PotentialKind,
    SurfacePanelMesh3D,
)
from volumential.fmm.unified_boxcode.proxy_list1 import (
    MAX_PROXY_NODAL_POINTS,
    ProxyWindowedList1Plan,
    apply_direct_list1,
    apply_proxy_list1,
    build_box_partition,
    build_proxy_list1_plan,
    select_list1_mode,
)
from volumential.fmm.unified_boxcode.windows import (
    VALID_WINDOW_KINDS,
    KernelKind,
    WindowKind,
    select_window_parameters,
)


if TYPE_CHECKING:
    import pyopencl as cl

@dataclass(frozen=True)
class LocalBallLayerConfig:
    """Configuration for :class:`LocalBallLayerSolver`.

    Parameters
    ----------
    tol:
        Target relative :math:`L^2` tolerance in ``(0, 0.1]``.
    kernel_type:
        PDE kernel family (``"laplace"``, ``"yukawa"``, ``"helmholtz"``, or
        ``"stokeslet"``).
    potential_kind:
        Layer potential type (``"single"``, ``"double"``, or ``"stokeslet"``).
    kappa:
        Yukawa screening parameter :math:`\\mu > 0`.
    helmholtz_k:
        Helmholtz wavenumber :math:`k > 0`.
    list1_mode:
        Off-ball List-1 strategy: ``"cheb_direct"``, ``"proxy_windowed"``, or
        ``"auto"``.
    window_kind:
        Compact window family for ``"proxy_windowed"`` (default ``"pswf0"``).
    level:
        Uniform FMM tree depth :math:`L \\ge 2`.  If ``None``, chosen from
        target count and ``target_leaf_density``.
    r_ball:
        Optional physical local-ball radius :math:`r_{\\mathrm{ball}}`.  When
        ``None``, automatically chosen from the panel width and leaf width.
    q_ord:
        Optional override for smooth List-1 proxy Chebyshev order.
    q_far:
        Optional override for far-field Gauss--Legendre proxy order.
    target_leaf_density:
        Target points per leaf box when ``level is None``.
    sub_div:
        Sub-cell subdivision factor for ``"proxy_windowed"`` micro-core P2P.
    """

    tol: float = 1e-6
    kernel_type: LayerKernelKind = "laplace"
    potential_kind: PotentialKind = "single"
    kappa: float = 0.0
    helmholtz_k: float = 0.0
    list1_mode: LayerList1Mode = "auto"
    window_kind: WindowKind = "pswf0"
    level: int | None = None
    r_ball: float | None = None
    q_ord: int | None = None
    q_far: int | None = None
    target_leaf_density: int = 64
    sub_div: int = 2

    def __post_init__(self) -> None:
        if self.tol <= 0.0 or self.tol > 0.1:
            raise ValueError(f"tol must lie in (0, 0.1], got {self.tol!r}")
        if self.kernel_type not in VALID_LAYER_KERNELS:
            raise ValueError(
                f"Unsupported kernel_type={self.kernel_type!r}; "
                f"supported kernels are {sorted(VALID_LAYER_KERNELS)} "
                "(4th-order biharmonic layer potentials require a separate "
                "pair of boundary-condition operators)"
            )
        if self.potential_kind not in VALID_POTENTIAL_KINDS:
            raise ValueError(
                f"Unsupported potential_kind={self.potential_kind!r}; "
                f"expected one of {sorted(VALID_POTENTIAL_KINDS)}"
            )
        if self.kernel_type == "stokeslet" and self.potential_kind == "double":
            raise ValueError(
                "potential_kind='double' (stresslet) is not supported for "
                "kernel_type='stokeslet'; use potential_kind='stokeslet' or 'single'"
            )
        if self.potential_kind == "stokeslet" and self.kernel_type != "stokeslet":
            raise ValueError(
                "potential_kind='stokeslet' requires kernel_type='stokeslet', "
                f"got kernel_type={self.kernel_type!r}"
            )
        if self.list1_mode not in VALID_LAYER_LIST1_MODES:
            raise ValueError(f"Unsupported list1_mode={self.list1_mode!r}")
        if self.window_kind not in VALID_WINDOW_KINDS:
            raise ValueError(f"Unsupported window_kind={self.window_kind!r}")
        if self.kernel_type == "yukawa" and self.kappa <= 0.0:
            raise ValueError("kappa must be positive for kernel_type='yukawa'")
        if self.kernel_type == "helmholtz" and self.helmholtz_k <= 0.0:
            raise ValueError(
                "helmholtz_k must be positive for kernel_type='helmholtz'"
            )
        if self.r_ball is not None and self.r_ball <= 0.0:
            raise ValueError(f"r_ball must be positive, got {self.r_ball!r}")

    @property
    def kernel_param(self) -> float:
        """Return active PDE parameter (``kappa``, ``helmholtz_k``, or ``0.0``)."""
        if self.kernel_type == "yukawa":
            return float(self.kappa)
        if self.kernel_type == "helmholtz":
            return float(self.helmholtz_k)
        return 0.0


@dataclass(frozen=True)
class LocalBallLayerResult:
    """Result container returned by :class:`LocalBallLayerSolver`.

    Parameters
    ----------
    potential:
        Evaluated on-surface layer potential (principal value for double layer).
    list1_mode_used:
        Resolved off-ball List-1 mode (``"cheb_direct"`` or
        ``"proxy_windowed"``).
    timing_ms:
        Per-phase timings in milliseconds (``local_ball_ms``,
        ``list1_off_ball_ms``, ``far_field_fmm_ms``, ``total_ms``,
        ``setup_ms``).
    metrics:
        Diagnostic metadata (``dim``, ``n_nodes``, ``level``, ``n_boxes``,
        ``avg_leaf_density``, ``r_ball``, ``q_far``, and optional proxy order).
    """

    potential: np.ndarray
    list1_mode_used: Literal["cheb_direct", "proxy_windowed"]
    timing_ms: dict[str, float]
    metrics: dict[str, Any]


class LocalBallLayerSolver:
    """End-to-end 2D curve & 3D surface local-ball + unified List-1 + FMM solver.

    Precomputes the spatial partition, local-ball singular quadrature blocks,
    off-ball List-1 plan, and sparse occupied-only ``TaylorM2L`` far-field
    bridge once per ``(mesh, config)``, enabling fast repeated single-RHS and
    multi-RHS evaluations.
    """

    def __init__(
        self,
        queue: cl.CommandQueue | None,
        mesh: CurvePanelMesh2D | SurfacePanelMesh3D,
        config: LocalBallLayerConfig | None = None,
    ) -> None:
        self.queue = queue
        self.mesh = mesh
        self.config = LocalBallLayerConfig() if config is None else config
        self.dim = mesh.dim
        self.is_stokeslet = (
            self.config.kernel_type == "stokeslet"
            or self.config.potential_kind == "stokeslet"
        )

        t_setup0 = time.perf_counter()
        pts = mesh.nodes
        lo_raw = pts.min(axis=0)
        hi_raw = pts.max(axis=0)
        span = float(np.max(hi_raw - lo_raw))
        width = max(span * 1.04, 1e-6)
        center = 0.5 * (lo_raw + hi_raw)
        origin = center - 0.5 * width
        pts_shifted = np.ascontiguousarray(pts - origin[None, :], dtype=np.float64)

        if self.config.level is not None:
            level = int(self.config.level)
        else:
            # Surface/curve box count scales as 2^((dim-1)*L)
            target_boxes = max(
                1.0, mesh.n_nodes / max(1, self.config.target_leaf_density)
            )
            lev = round(math.log(target_boxes, 1 << (self.dim - 1)))
            level = max(2, min(7 if self.dim == 2 else 5, lev))

        self.level = level
        self.partition = build_box_partition(
            pts_shifted,
            level=level,
            domain_lo=np.zeros(self.dim, dtype=np.float64),
            domain_width=width,
        )

        scalar_k: KernelKind = (
            "laplace"
            if self.is_stokeslet
            else cast(KernelKind, self.config.kernel_type)
        )
        param = 0.0 if self.is_stokeslet else self.config.kernel_param
        self._scalar_kernel: KernelKind = scalar_k
        self._param = param

        sel = select_window_parameters(
            self.dim,
            self.config.tol,
            kernel_type=scalar_k,
            param_h=abs(param) * self.partition.h,
            window_kind=self.config.window_kind,
        )
        # Double-layer / 4-Laplace Stokeslet differentiate the far-field proxy
        # Chebyshev polynomials; add +2 proxy order for gradient accuracy.
        grad_pad = (
            2
            if (self.is_stokeslet or self.config.potential_kind == "double")
            else 0
        )
        self.q_far = (
            sel.q_far + grad_pad
            if self.config.q_far is None
            else int(self.config.q_far)
        )

        # Resolve list1_mode
        if self.config.list1_mode == "auto":
            raw_mode = select_list1_mode(
                self.dim,
                self.partition.avg_leaf_density,
                self.config.tol,
                kernel_type=scalar_k,
            )
            eff_q = sel.q_ord if self.config.q_ord is None else self.config.q_ord
            if (
                raw_mode == "proxy_windowed"
                and (eff_q + grad_pad) ** self.dim > MAX_PROXY_NODAL_POINTS
            ):
                raw_mode = "direct_p2p"
            self.list1_mode_used: Literal["cheb_direct", "proxy_windowed"] = (
                "proxy_windowed" if raw_mode == "proxy_windowed" else "cheb_direct"
            )
        else:
            self.list1_mode_used = cast(
                Literal["cheb_direct", "proxy_windowed"], self.config.list1_mode
            )

        # Determine physical local-ball radius r_ball (strictly < partition.h
        # so excluded pairs always lie inside List-1 and never leak into the
        # unmasked far field).
        default_r = (
            0.85 * mesh.min_panel_h if self.dim == 2 else 0.45 * mesh.min_panel_h
        )
        if self.config.r_ball is not None:
            raw_r = float(self.config.r_ball)
            if raw_r < 0.0:
                raise ValueError(f"r_ball must be non-negative, got {raw_r}")
            req_r_ball = min(raw_r, 0.95 * self.partition.h)
        else:
            req_r_ball = min(default_r, 0.9 * self.partition.h)

        # Build off-ball List-1 proxy plan when using proxy_windowed
        self.proxy_plan: ProxyWindowedList1Plan | None = None
        self._proxy_val_tabs: tuple[np.ndarray, ...] | None = None
        self._proxy_deriv_tabs: tuple[np.ndarray, ...] | None = None
        if self.list1_mode_used == "proxy_windowed":
            r_cut_ratio: float | None = None
            if (
                self.config.r_ball is not None
                and self.config.r_ball <= self.partition.h
            ):
                r_cut_ratio = float(self.config.r_ball) / self.partition.h
            q_pad_l1 = grad_pad if self.dim == 2 else min(grad_pad, 1)
            eff_q_ord = (
                min(
                    sel.q_ord + q_pad_l1,
                    round(MAX_PROXY_NODAL_POINTS ** (1.0 / self.dim)),
                )
                if self.config.q_ord is None
                else int(self.config.q_ord)
            )
            self.proxy_plan = build_proxy_list1_plan(
                self.partition,
                tol=self.config.tol,
                kernel_type=scalar_k,
                param=param,
                window_kind=self.config.window_kind,
                r_cut_ratio=r_cut_ratio,
                q_ord=eff_q_ord,
                sub_div=self.config.sub_div,
            )
            if self.is_stokeslet or self.config.potential_kind == "double":
                self._proxy_val_tabs, self._proxy_deriv_tabs = (
                    _build_cheb_val_deriv_tables_c(
                        self.partition, self.proxy_plan.q_ord
                    )
                )

        # Build local-ball singular quadrature plan:
        # - For cheb_direct: mask r <= mask_r in List-1 and omit those smooth pairs
        #   from local-ball subtraction (true zero-redundancy r < r_ball split).
        # - For proxy_windowed: List-1 evaluates smooth + micro-core (punctured),
        #   so local-ball applies the exact singular - smooth patch correction.
        mask_r_arg = req_r_ball if self.list1_mode_used == "cheb_direct" else 0.0
        if self.dim == 2:
            assert isinstance(mesh, CurvePanelMesh2D)
            self.local_plan_2d: LocalBallPlan2D | None = build_local_ball_plan_2d(
                mesh,
                kernel_type=self.config.kernel_type,
                param=param,
                potential_kind=self.config.potential_kind,
                tol=self.config.tol,
                mask_r=mask_r_arg,
            )
            self.local_plan_3d: LocalBallPlan3D | None = None
            self.r_ball = (
                self.local_plan_2d.mask_r
                if self.list1_mode_used == "cheb_direct"
                else (
                    self.proxy_plan.r_cut
                    if self.proxy_plan is not None
                    else req_r_ball
                )
            )
        else:
            assert isinstance(mesh, SurfacePanelMesh3D)
            self.local_plan_2d = None
            self.local_plan_3d = build_local_ball_plan_3d(
                mesh,
                kernel_type=self.config.kernel_type,
                param=param,
                potential_kind=self.config.potential_kind,
                tol=self.config.tol,
                mask_r=mask_r_arg,
            )
            self.r_ball = (
                self.local_plan_3d.mask_r
                if self.list1_mode_used == "cheb_direct"
                else (
                    self.proxy_plan.r_cut
                    if self.proxy_plan is not None
                    else req_r_ball
                )
            )

        # Build occupied-only far-field bridge (TaylorM2L when an OpenCL queue
        # is provided, or pure-CPU native bridge when queue is None).
        self.far_bridge: (
            SparseSurfaceFarFieldBridge | _NativeCPUSurfaceFarFieldBridge | None
        )
        if self.level >= 2:
            if queue is None:
                self.far_bridge = _NativeCPUSurfaceFarFieldBridge(
                    self.partition,
                    q_far=self.q_far,
                    kernel_type=scalar_k,
                    param=param,
                )
            else:
                self.far_bridge = SparseSurfaceFarFieldBridge(
                    queue,
                    self.partition,
                    q_far=self.q_far,
                    tol=self.config.tol,
                    kernel_type=scalar_k,
                    param=param,
                )
        else:
            self.far_bridge = None
        self.setup_ms = (time.perf_counter() - t_setup0) * 1e3

    def evaluate(self, density: np.ndarray) -> LocalBallLayerResult:
        """Evaluate the on-surface layer potential for *density*.

        Parameters
        ----------
        density:
            - Scalar single/double layer: shape ``(n_nodes,)`` (single-RHS) or
              ``(n_nodes, n_rhs)`` (multi-RHS).
            - 3D Stokeslet single layer: shape ``(n_nodes, 3)`` (single-RHS) or
              ``(n_nodes, 3, n_rhs)`` (multi-RHS).
        """
        t_all = time.perf_counter()
        dens = np.asarray(density)
        part = self.partition

        if self.is_stokeslet:
            return self._evaluate_stokeslet(dens, t_all)
        if self.config.potential_kind == "double":
            return self._evaluate_double_layer(dens, t_all)

        # Scalar single-layer potential
        is_mrhs = dens.ndim == 2
        w_eff = (
            dens * self.mesh.quad_weights[:, None]
            if is_mrhs
            else dens * self.mesh.quad_weights
        )
        w_sorted = np.ascontiguousarray(w_eff[part.order])

        # Stage 1: Local-Ball Singular Quadrature
        if self.dim == 2:
            assert self.local_plan_2d is not None
            pot_ball, ball_ms = apply_local_ball_2d(self.local_plan_2d, dens)
        else:
            assert self.local_plan_3d is not None
            pot_ball, ball_ms = apply_local_ball_3d(self.local_plan_3d, dens)

        # Stage 2: Off-Ball List-1
        if self.list1_mode_used == "proxy_windowed":
            assert self.proxy_plan is not None
            pot_l1_s, l1_stages = apply_proxy_list1(
                part,
                self.proxy_plan,
                w_sorted,
                backend="loopty-c",
                queue=self.queue,
                exclude_self=True,
            )
            list1_ms = l1_stages["total_list1_ms"]
        else:
            min_r = self.r_ball if self.r_ball > 0.0 else None
            if (
                self.dim == 2
                and self._scalar_kernel == "laplace"
                and is_mrhs
                and native_c_available()
            ):
                pot_l1_s, list1_ms = _apply_direct_2d_laplace_mrhs(
                    part, w_sorted, min_r=min_r
                )
            else:
                pot_l1_s, list1_ms = apply_direct_list1(
                    part,
                    w_sorted,
                    kernel_type=self._scalar_kernel,
                    param=self._param,
                    backend="loopty-c",
                    queue=self.queue,
                    exclude_self=True,
                    tol=self.config.tol,
                    min_r=min_r,
                )

        # Stage 3: Far-Field FMM (List-2+)
        if self.far_bridge is not None:
            pot_far_s, far_ms = self.far_bridge.evaluate_values(part, w_sorted)
        else:
            pot_far_s = np.zeros_like(pot_l1_s)
            far_ms = 0.0

        pot_total = pot_ball + (pot_l1_s + pot_far_s)[part.inv_order]
        total_ms = (time.perf_counter() - t_all) * 1e3
        return LocalBallLayerResult(
            potential=np.ascontiguousarray(pot_total),
            list1_mode_used=self.list1_mode_used,
            timing_ms={
                "local_ball_ms": ball_ms,
                "list1_off_ball_ms": list1_ms,
                "far_field_fmm_ms": far_ms,
                "total_ms": total_ms,
                "setup_ms": self.setup_ms,
            },
            metrics=self._build_metrics(
                n_rhs=int(dens.shape[1]) if is_mrhs else 1
            ),
        )

    def _evaluate_double_layer(
        self, dens: np.ndarray, t_all: float
    ) -> LocalBallLayerResult:
        """Evaluate 2D/3D scalar double-layer principal-value potential."""
        if dens.ndim not in (1, 2):
            raise ValueError(
                f"Double-layer evaluation expects 1D or 2D density, "
                f"got shape {dens.shape}"
            )
        is_mrhs = dens.ndim == 2
        n_rhs = int(dens.shape[1]) if is_mrhs else 1
        part = self.partition

        # Stage 1: Local-Ball (natively supports both 1D and (N, K) inputs)
        if self.dim == 2:
            assert self.local_plan_2d is not None
            pot_ball, ball_ms = apply_local_ball_2d(self.local_plan_2d, dens)
        else:
            assert self.local_plan_3d is not None
            pot_ball, ball_ms = apply_local_ball_3d(self.local_plan_3d, dens)

        if not is_mrhs:
            dipole = (dens * self.mesh.quad_weights)[:, None] * self.mesh.normals
            dipole_sorted = np.ascontiguousarray(dipole[part.order])

            # Stage 2: Off-Ball List-1
            if self.list1_mode_used == "proxy_windowed":
                assert self.proxy_plan is not None
                assert self._proxy_val_tabs is not None
                assert self._proxy_deriv_tabs is not None
                pot_l1_s, list1_ms = _apply_proxy_dl_list1(
                    part,
                    self.proxy_plan,
                    dipole_sorted,
                    self._proxy_val_tabs,
                    self._proxy_deriv_tabs,
                )
            else:
                pot_l1_s, list1_ms = _apply_direct_dl_list1(
                    part,
                    dipole_sorted,
                    kernel_type=self._scalar_kernel,
                    param=self._param,
                    min_r=self.r_ball if self.r_ball > 0.0 else None,
                )

            # Stage 3: Far-Field FMM via -sum_a d/dx_a (G * dipole_a)
            if self.far_bridge is not None:
                _, grads_far, far_ms = self.far_bridge.evaluate_values_and_grads(
                    part, dipole_sorted
                )
                pot_far_s = -sum(grads_far[:, a, a] for a in range(self.dim))
            else:
                pot_far_s = np.zeros_like(pot_l1_s)
                far_ms = 0.0

            pot_total = pot_ball + (pot_l1_s + pot_far_s)[part.inv_order]
            total_ms = (time.perf_counter() - t_all) * 1e3
            return LocalBallLayerResult(
                potential=np.ascontiguousarray(pot_total),
                list1_mode_used=self.list1_mode_used,
                timing_ms={
                    "local_ball_ms": ball_ms,
                    "list1_off_ball_ms": list1_ms,
                    "far_field_fmm_ms": far_ms,
                    "total_ms": total_ms,
                    "setup_ms": self.setup_ms,
                },
                metrics=self._build_metrics(n_rhs=1),
            )

        # Multi-RHS (N, K) path: dipole_all has shape (N, K * dim)
        dip_cols: list[np.ndarray] = []
        l1_cols: list[np.ndarray] = []
        list1_ms = 0.0
        for r in range(n_rhs):
            dip_r = (
                (dens[:, r] * self.mesh.quad_weights)[:, None] * self.mesh.normals
            )
            dip_r_s = np.ascontiguousarray(dip_r[part.order])
            dip_cols.append(dip_r_s)
            if self.list1_mode_used == "proxy_windowed":
                assert self.proxy_plan is not None
                assert self._proxy_val_tabs is not None
                assert self._proxy_deriv_tabs is not None
                p_l1_r, t_l1_r = _apply_proxy_dl_list1(
                    part,
                    self.proxy_plan,
                    dip_r_s,
                    self._proxy_val_tabs,
                    self._proxy_deriv_tabs,
                )
            else:
                p_l1_r, t_l1_r = _apply_direct_dl_list1(
                    part,
                    dip_r_s,
                    kernel_type=self._scalar_kernel,
                    param=self._param,
                    min_r=self.r_ball if self.r_ball > 0.0 else None,
                )
            l1_cols.append(p_l1_r)
            list1_ms += t_l1_r

        pot_l1_mrhs = np.column_stack(l1_cols)
        if self.far_bridge is not None:
            dip_batched = np.ascontiguousarray(np.concatenate(dip_cols, axis=1))
            _, grads_far, far_ms = self.far_bridge.evaluate_values_and_grads(
                part, dip_batched
            )
            far_cols = [
                -sum(
                    grads_far[:, a, r * self.dim + a] for a in range(self.dim)
                )
                for r in range(n_rhs)
            ]
            pot_far_mrhs = np.column_stack(far_cols)
        else:
            pot_far_mrhs = np.zeros_like(pot_l1_mrhs)
            far_ms = 0.0

        pot_total = pot_ball + (pot_l1_mrhs + pot_far_mrhs)[part.inv_order]
        total_ms = (time.perf_counter() - t_all) * 1e3
        return LocalBallLayerResult(
            potential=np.ascontiguousarray(pot_total),
            list1_mode_used=self.list1_mode_used,
            timing_ms={
                "local_ball_ms": ball_ms,
                "list1_off_ball_ms": list1_ms,
                "far_field_fmm_ms": far_ms,
                "total_ms": total_ms,
                "setup_ms": self.setup_ms,
            },
            metrics=self._build_metrics(n_rhs=n_rhs),
        )

    def _evaluate_stokeslet(
        self, forces: np.ndarray, t_all: float
    ) -> LocalBallLayerResult:
        """Evaluate 2D/3D Stokeslet velocity for ``(N, dim)`` or ``(N, dim, K)``."""
        dim = self.dim
        part = self.partition
        is_mrhs = forces.ndim == 3
        if forces.ndim not in (2, 3) or forces.shape[1] != dim:
            raise ValueError(
                f"Stokeslet evaluation expects forces shape (N, {dim}) or "
                f"(N, {dim}, K), got {forces.shape}"
            )
        n_rhs = int(forces.shape[2]) if is_mrhs else 1
        if is_mrhs:
            f_eff = forces * self.mesh.quad_weights[:, None, None]
        else:
            f_eff = forces * self.mesh.quad_weights[:, None]
        f_sorted = np.ascontiguousarray(f_eff[part.order], dtype=np.float64)

        # Stage 1: Local-Ball Stokeslet singular quadrature (2D graded / 3D Duffy)
        if dim == 2:
            assert self.local_plan_2d is not None
            u_ball, ball_ms = apply_local_ball_2d(self.local_plan_2d, forces)
        else:
            assert self.local_plan_3d is not None
            u_ball, ball_ms = apply_local_ball_3d(self.local_plan_3d, forces)

        # Stage 2: Off-Ball List-1
        if self.list1_mode_used == "proxy_windowed":
            assert self.proxy_plan is not None
            assert self._proxy_val_tabs is not None
            assert self._proxy_deriv_tabs is not None
            u_l1_s, list1_ms = _apply_proxy_stokeslet_list1(
                part,
                self.proxy_plan,
                f_sorted,
                self._proxy_val_tabs,
                self._proxy_deriv_tabs,
            )
        else:
            u_l1_s, list1_ms = _apply_direct_stokeslet_list1(
                part,
                f_sorted,
                min_r=self.r_ball if self.r_ball > 0.0 else None,
            )

        # Stage 3: Far-Field FMM via exact (dim + 1)-Laplace decomposition
        if self.far_bridge is not None:
            pts = part.pts_sorted
            f_3d = f_sorted[:, :, None] if not is_mrhs else f_sorted
            n_ch_per_rhs = dim + 1
            ydotf = np.zeros((len(pts), n_rhs), dtype=np.float64)
            for a in range(dim):
                ydotf += pts[:, a : a + 1] * f_3d[:, a, :]
            ch_w = np.empty((len(pts), n_ch_per_rhs * n_rhs), dtype=np.float64)
            for r in range(n_rhs):
                for a in range(dim):
                    ch_w[:, n_ch_per_rhs * r + a] = f_3d[:, a, r]
                ch_w[:, n_ch_per_rhs * r + dim] = ydotf[:, r]
            vals, grads, far_ms = self.far_bridge.evaluate_values_and_grads(
                part, ch_w
            )
            u_far_3d = np.empty((len(pts), dim, n_rhs), dtype=np.float64)
            for r in range(n_rhs):
                base = n_ch_per_rhs * r
                for a in range(dim):
                    x_dot_g = sum(
                        pts[:, b] * grads[:, a, base + b] for b in range(dim)
                    )
                    u_far_3d[:, a, r] = 0.5 * (
                        vals[:, base + a] - x_dot_g + grads[:, a, base + dim]
                    )
            u_far_s = u_far_3d if is_mrhs else u_far_3d[:, :, 0]
        else:
            u_far_s = np.zeros_like(u_l1_s)
            far_ms = 0.0

        u_total = u_ball + (u_l1_s + u_far_s)[part.inv_order]
        total_ms = (time.perf_counter() - t_all) * 1e3
        return LocalBallLayerResult(
            potential=np.ascontiguousarray(u_total),
            list1_mode_used=self.list1_mode_used,
            timing_ms={
                "local_ball_ms": ball_ms,
                "list1_off_ball_ms": list1_ms,
                "far_field_fmm_ms": far_ms,
                "total_ms": total_ms,
                "setup_ms": self.setup_ms,
            },
            metrics=self._build_metrics(n_rhs=n_rhs),
        )

    def _build_metrics(self, *, n_rhs: int) -> dict[str, Any]:
        """Build diagnostic metadata dictionary."""
        m: dict[str, Any] = {
            "dim": self.dim,
            "geometry": self.mesh.name,
            "kernel_type": self.config.kernel_type,
            "potential_kind": self.config.potential_kind,
            "n_nodes": self.mesh.n_nodes,
            "n_panels": self.mesh.n_panels,
            "n_rhs": int(n_rhs),
            "level": self.level,
            "n_boxes": self.partition.n_boxes,
            "avg_leaf_density": self.partition.avg_leaf_density,
            "h": self.partition.h,
            "r_ball": self.r_ball,
            "q_far": self.q_far,
        }
        if self.proxy_plan is not None:
            m["q_ord"] = self.proxy_plan.q_ord
            m["r_cut"] = self.proxy_plan.r_cut
            m["window_kind"] = self.proxy_plan.window.window_kind
        return m

