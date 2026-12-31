# SPDX-License-Identifier: MIT
"""UnifiedBoxCodeSolver driver and make_unified_boxcode_solver factory."""

from __future__ import annotations

import math
import time
from typing import TYPE_CHECKING, Any, Literal, cast

import numpy as np

from volumential._runtime.device import to_host
from volumential.fmm.unified_boxcode.proxy_list1 import (
    MAX_PROXY_NODAL_POINTS,
    BoxPartition,
    List1Mode,
    ProxyWindowedList1Plan,
    apply_direct_list1,
    apply_proxy_list1,
    build_box_partition,
    build_proxy_list1_plan,
    select_list1_mode,
)
from volumential.fmm.unified_boxcode.solver._config import (
    BackendChoice,
    FarFieldP2MMode,
    M2LModeChoice,
    UnifiedBoxCodeConfig,
    UnifiedBoxCodeResult,
    _require_pyopencl,
)
from volumential.fmm.unified_boxcode.solver._native_bridge import (
    _NativeCPUFarFieldBridge,
)
from volumential.fmm.unified_boxcode.solver._taylor_bridge import (
    _TaylorFarFieldBridge,
)
from volumential.fmm.unified_boxcode.windows import (
    KernelKind,
    WindowKind,
    select_window_parameters,
)


if TYPE_CHECKING:
    import pyopencl as cl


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
            Source charge weights of shape ``(n_pts,)`` (single-RHS) or
            ``(n_pts, n_rhs)`` (multi-RHS), real or complex.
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
        if w.ndim not in (1, 2) or w.shape[0] != len(pts):
            raise ValueError(
                f"Expected weights shape ({len(pts)},) or ({len(pts)}, n_rhs), "
                f"got {w.shape}"
            )
        is_mrhs = w.ndim == 2
        n_rhs = int(w.shape[1]) if is_mrhs else 1
        backend = self.config.effective_backend

        if len(pts) == 0:
            is_cplx_empty = self.config.kernel_type == "helmholtz" or bool(
                np.iscomplexobj(w)
            )
            out_shape = (0, n_rhs) if is_mrhs else (0,)
            empty_mode: Literal["proxy_windowed", "direct_p2p"] = (
                "proxy_windowed"
                if self.config.list1_mode == "proxy_windowed"
                else "direct_p2p"
            )
            return UnifiedBoxCodeResult(
                potential=np.zeros(
                    out_shape,
                    dtype=np.complex128 if is_cplx_empty else np.float64,
                ),
                list1_mode_used=empty_mode,
                backend_used=backend,
                timing_ms={
                    "partition_ms": 0.0,
                    "far_field_ms": 0.0,
                    "total_list1_ms": 0.0,
                    "total_ms": (time.perf_counter() - t_all) * 1e3,
                },
                metrics={
                    "dim": self.config.dim,
                    "n_pts": 0,
                    "n_rhs": n_rhs,
                    "level": (
                        0 if self.config.level is None else int(self.config.level)
                    ),
                    "n_boxes": 0,
                    "avg_leaf_density": 0.0,
                    "q_far": (
                        0 if self.config.q_far is None else int(self.config.q_far)
                    ),
                    "far_field_p2m_mode": self.config.far_field_p2m_mode,
                },
            )

        # Shift domain to [0, domain_width]^d so MeshGen/TaylorM2L match any bbox
        lo_raw = pts.min(axis=0)
        hi_raw = pts.max(axis=0)
        span = float(np.max(hi_raw - lo_raw))
        width = span * 1.04 if span > 0.0 else 1e-6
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
                n_rhs=n_rhs,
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
            far_shape = (len(pts), n_rhs) if is_mrhs else (len(pts),)
            pot_far = np.zeros(
                far_shape, dtype=np.complex128 if is_cplx else np.float64
            )
            far_ms = 0.0

        # Stage B: Near Field (List 1)
        l1_precision: Literal["fp64", "fp32"] = (
            "fp32" if self.config.precision == "fp32" else "fp64"
        )
        timing: dict[str, float] = {"partition_ms": part_ms, "far_field_ms": far_ms}
        metrics: dict[str, Any] = {
            "dim": self.config.dim,
            "n_pts": len(pts),
            "n_rhs": n_rhs,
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
                precision=l1_precision,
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
                precision=l1_precision,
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
        dens = np.asarray(density)
        qw = np.asarray(quad_weights)
        eff_weights = dens * qw[:, None] if dens.ndim == 2 else dens * qw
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
                precision=self.config.precision,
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
