# SPDX-License-Identifier: MIT
"""UnifiedBoxCode configuration, result container, solver driver, and factory."""

from __future__ import annotations

import math
import time
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Literal, cast

import numpy as np

from volumential._runtime.device import to_host
from volumential._runtime.native_c_backend import CPUBackend, native_c_available
from volumential.fmm.unified_boxcode.kernels import _require_pyopencl
from volumential.fmm.unified_boxcode.proxy_list1 import (
    MAX_PROXY_NODAL_POINTS,
    VALID_LIST1_MODES,
    BoxPartition,
    List1Mode,
    apply_direct_list1,
    apply_proxy_list1,
    build_box_partition,
    build_proxy_list1_plan,
    select_list1_mode,
)
from volumential.fmm.unified_boxcode.solver._bridges import (
    _NativeCPUFarFieldBridge,
    _TaylorFarFieldBridge,
)
from volumential.fmm.unified_boxcode.windows import (
    VALID_KERNEL_KINDS,
    VALID_WINDOW_KINDS,
    KernelKind,
    WindowKind,
    select_window_parameters,
)


if TYPE_CHECKING:
    import pyopencl as cl

BackendChoice = Literal["auto", "opencl", "loopty-c"]
M2LModeChoice = Literal["auto", "monomial_exp", "svd"]
FarFieldP2MMode = Literal["proxy", "recurrence"]


@dataclass(frozen=True)
class UnifiedBoxCodeConfig:
    """Configuration for :class:`UnifiedBoxCodeSolver`."""

    dim: int = 3
    tol: float = 1e-6
    kernel_type: KernelKind = "laplace"
    kappa: float = 0.0
    helmholtz_k: float = 0.0
    window_kind: WindowKind = "pswf0"
    list1_mode: List1Mode = "auto"
    backend: Literal["auto", "opencl", "loopty-c"] = "auto"
    m2l_mode: Literal["auto", "monomial_exp", "svd"] = "auto"
    precision: Literal["auto", "fp64", "fp32", "fp16_mixed"] = "auto"
    transform: str = "auto"
    r_cut_ratio: float | None = None
    q_ord: int | None = None
    q_far: int | None = None
    level: int | None = None
    target_leaf_density: int = 64
    sub_div: int = 2
    exclude_self: bool = True
    far_field_p2m_mode: Literal["proxy", "recurrence"] = "proxy"

    def __post_init__(self) -> None:
        checks = [
            (
                self.dim not in (1, 2, 3),
                f"dim must be in (1, 2, 3), got {self.dim!r}",
            ),
            (
                self.tol <= 0.0 or self.tol > 0.1,
                f"tol must lie in (0, 0.1], got {self.tol!r}",
            ),
            (
                self.r_cut_ratio is not None and not (0.0 < self.r_cut_ratio <= 1.0),
                f"r_cut_ratio must lie in (0, 1], got {self.r_cut_ratio!r}",
            ),
            (
                not self.exclude_self and self.dim != 1,
                "exclude_self=False is only defined for finite self-kernels (dim=1)",
            ),
            (
                self.kernel_type not in VALID_KERNEL_KINDS,
                f"Unsupported kernel_type={self.kernel_type!r}",
            ),
            (
                self.window_kind not in VALID_WINDOW_KINDS,
                f"Unsupported window_kind={self.window_kind!r}",
            ),
            (
                self.list1_mode not in VALID_LIST1_MODES,
                f"Unsupported list1_mode={self.list1_mode!r}",
            ),
            (
                self.backend not in ("auto", "opencl", "loopty-c"),
                f"Unsupported backend={self.backend!r}",
            ),
            (
                self.far_field_p2m_mode not in ("proxy", "recurrence"),
                f"Unsupported far_field_p2m_mode={self.far_field_p2m_mode!r}",
            ),
            (
                self.far_field_p2m_mode == "recurrence" and self.dim not in (2, 3),
                "far_field_p2m_mode='recurrence' requires dim in (2, 3), "
                f"got {self.dim}",
            ),
            (
                self.kernel_type == "yukawa" and self.kappa <= 0.0,
                "kappa must be positive for kernel_type='yukawa'",
            ),
            (
                self.kernel_type == "helmholtz" and self.helmholtz_k <= 0.0,
                "helmholtz_k must be positive for kernel_type='helmholtz'",
            ),
        ]
        for bad, msg in checks:
            if bad:
                raise ValueError(msg)

    @property
    def kernel_param(self) -> float:
        """Return active PDE parameter (``kappa``, ``helmholtz_k``, or ``0.0``)."""
        if self.kernel_type == "yukawa":
            return float(self.kappa)
        return float(self.helmholtz_k) if self.kernel_type == "helmholtz" else 0.0

    @property
    def effective_backend(self) -> CPUBackend:
        """Resolve ``"auto"`` to ``"loopty-c"`` when available, else ``"opencl"``."""
        if self.backend == "auto":
            return "loopty-c" if native_c_available() else "opencl"
        return cast(CPUBackend, self.backend)


@dataclass(frozen=True)
class UnifiedBoxCodeResult:
    """Result container returned by :class:`UnifiedBoxCodeSolver`."""

    potential: np.ndarray
    list1_mode_used: Literal["proxy_windowed", "direct_p2p"]
    backend_used: CPUBackend
    timing_ms: dict[str, float]
    metrics: dict[str, Any]


class UnifiedBoxCodeSolver:
    """Unified 1D/2D/3D Box-Code Engine for point, layer, and volume potentials."""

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
                    "UnifiedBoxCodeSolver(backend='opencl') requires a queue."
                )
        self.queue = queue
        self._far_bridge_cache: dict[
            tuple[int, int, float], _TaylorFarFieldBridge | _NativeCPUFarFieldBridge
        ] = {}

    def _choose_level(self, n_pts: int) -> int:
        """Select a uniform tree refinement level from point count."""
        if self.config.level is not None:
            return int(self.config.level)
        leaves = max(1.0, n_pts / max(1, self.config.target_leaf_density))
        return max(2, min(6, round(math.log(leaves, 1 << self.config.dim))))

    def _get_far_bridge(
        self, partition: BoxPartition, q_far: int
    ) -> _TaylorFarFieldBridge | _NativeCPUFarFieldBridge:
        """Return cached far-field bridge for ``(level, q_far, w)``."""
        key = (partition.level, int(q_far), round(partition.domain_width, 12))
        if key not in self._far_bridge_cache:
            self._far_bridge_cache[key] = (
                _NativeCPUFarFieldBridge(partition, q_far=q_far, config=self.config)
                if self.queue is None
                else _TaylorFarFieldBridge(
                    self.queue, partition, q_far=q_far, config=self.config
                )
            )
        return self._far_bridge_cache[key]

    def solve_points(
        self, points: np.ndarray, weights: np.ndarray
    ) -> UnifiedBoxCodeResult:
        """Evaluate the discrete point-cloud potential :math:`u(\\mathbf{x}_i)`."""
        t_all = time.perf_counter()
        cfg = self.config
        pts = np.asarray(points, dtype=np.float64)
        if pts.ndim == 1 and cfg.dim == 1:
            pts = pts[:, None]
        if pts.ndim != 2 or pts.shape[1] != cfg.dim:
            raise ValueError(
                f"Expected points shape (n_pts, {cfg.dim}), got {pts.shape}"
            )
        w = np.asarray(weights)
        if w.ndim not in (1, 2) or w.shape[0] != len(pts):
            raise ValueError(
                f"Expected weights shape ({len(pts)},) or "
                f"({len(pts)}, n_rhs), got {w.shape}"
            )
        is_mrhs, backend = w.ndim == 2, cfg.effective_backend
        n_rhs = int(w.shape[1]) if is_mrhs else 1
        is_cplx = cfg.kernel_type == "helmholtz" or bool(np.iscomplexobj(w))

        if len(pts) == 0:
            empty_mode: Literal["proxy_windowed", "direct_p2p"] = (
                "proxy_windowed"
                if cfg.list1_mode == "proxy_windowed"
                else "direct_p2p"
            )
            return UnifiedBoxCodeResult(
                potential=np.zeros(
                    (0, n_rhs) if is_mrhs else (0,),
                    dtype=np.complex128 if is_cplx else np.float64,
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
                    "dim": cfg.dim,
                    "n_pts": 0,
                    "n_rhs": n_rhs,
                    "level": 0 if cfg.level is None else int(cfg.level),
                    "n_boxes": 0,
                    "avg_leaf_density": 0.0,
                    "q_far": 0 if cfg.q_far is None else int(cfg.q_far),
                    "far_field_p2m_mode": cfg.far_field_p2m_mode,
                },
            )

        lo_raw, hi_raw = pts.min(axis=0), pts.max(axis=0)
        span = float(np.max(hi_raw - lo_raw))
        width = span * 1.04 if span > 0.0 else 1e-6
        origin = 0.5 * (lo_raw + hi_raw) - 0.5 * width
        level = self._choose_level(len(pts))
        t_p0 = time.perf_counter()
        partition = build_box_partition(
            np.ascontiguousarray(pts - origin[None, :], dtype=np.float64),
            level=level,
            domain_lo=np.zeros(cfg.dim, dtype=np.float64),
            domain_width=width,
        )
        part_ms = (time.perf_counter() - t_p0) * 1e3
        w_sorted = np.ascontiguousarray(w[partition.order])
        param = cfg.kernel_param
        sel = select_window_parameters(
            cfg.dim,
            cfg.tol,
            kernel_type=cfg.kernel_type,
            param_h=abs(param) * partition.h,
            window_kind=cfg.window_kind,
        )
        q_far = sel.q_far if cfg.q_far is None else int(cfg.q_far)
        if cfg.list1_mode == "auto":
            mode_used = select_list1_mode(
                cfg.dim,
                partition.avg_leaf_density,
                cfg.tol,
                kernel_type=cfg.kernel_type,
                n_rhs=n_rhs,
            )
            eff_q = sel.q_ord if cfg.q_ord is None else cfg.q_ord
            if (
                mode_used == "proxy_windowed"
                and eff_q**cfg.dim > MAX_PROXY_NODAL_POINTS
            ):
                mode_used = "direct_p2p"
        else:
            mode_used = cast(Literal["proxy_windowed", "direct_p2p"], cfg.list1_mode)

        if level >= 2:
            pot_far, far_ms = self._get_far_bridge(partition, q_far).evaluate(
                partition, w_sorted
            )
        else:
            pot_far = np.zeros(
                (len(pts), n_rhs) if is_mrhs else (len(pts),),
                dtype=np.complex128 if is_cplx else np.float64,
            )
            far_ms = 0.0

        l1_prec: Literal["fp64", "fp32"] = (
            "fp32" if cfg.precision == "fp32" else "fp64"
        )
        timing: dict[str, float] = {"partition_ms": part_ms, "far_field_ms": far_ms}
        metrics: dict[str, Any] = {
            "dim": cfg.dim,
            "n_pts": len(pts),
            "n_rhs": n_rhs,
            "level": level,
            "n_boxes": partition.n_boxes,
            "avg_leaf_density": partition.avg_leaf_density,
            "q_far": q_far,
            "far_field_p2m_mode": cfg.far_field_p2m_mode,
        }
        if mode_used == "proxy_windowed":
            plan = build_proxy_list1_plan(
                partition,
                tol=cfg.tol,
                kernel_type=cfg.kernel_type,
                param=param,
                window_kind=cfg.window_kind,
                r_cut_ratio=cfg.r_cut_ratio,
                q_ord=cfg.q_ord,
                sub_div=cfg.sub_div,
            )
            pot_l1, l1_stages = apply_proxy_list1(
                partition,
                plan,
                w_sorted,
                backend=backend,
                queue=self.queue,
                transform=cfg.transform,
                exclude_self=cfg.exclude_self,
                precision=l1_prec,
            )
            timing.update(l1_stages)
            timing["list1_setup_ms"] = plan.setup_ms
            metrics.update(
                window_kind=plan.window.window_kind,
                q_ord=plan.q_ord,
                n_ball_modes=len(plan.modes),
                r_cut=plan.r_cut,
                r_cut_ratio=plan.r_cut / partition.h,
                horner_err=plan.window.horner_err,
            )
        else:
            pot_l1, direct_ms = apply_direct_list1(
                partition,
                w_sorted,
                kernel_type=cfg.kernel_type,
                param=param,
                backend=backend,
                queue=self.queue,
                transform=cfg.transform,
                precision=l1_prec,
                exclude_self=cfg.exclude_self,
                tol=cfg.tol,
            )
            timing["total_list1_ms"] = direct_ms

        timing["total_ms"] = (time.perf_counter() - t_all) * 1e3
        return UnifiedBoxCodeResult(
            potential=np.ascontiguousarray((pot_far + pot_l1)[partition.inv_order]),
            list1_mode_used=mode_used,
            backend_used=backend,
            timing_ms=timing,
            metrics=metrics,
        )

    def solve_layer(
        self, nodes: np.ndarray, density: np.ndarray, quad_weights: np.ndarray
    ) -> UnifiedBoxCodeResult:
        """Evaluate a curve (2D) or surface (3D) single-layer potential."""
        dens, qw = np.asarray(density), np.asarray(quad_weights)
        res = self.solve_points(
            nodes, dens * qw[:, None] if dens.ndim == 2 else dens * qw
        )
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
        """Evaluate a volume potential through the unified box-code engine."""
        if tree is not None and quad_order is not None:
            if near_field_table is None:
                raise ValueError(
                    "solve_volume(..., tree=..., quad_order=...) requires a "
                    "non-None near_field_table."
                )
            t0, cfg = time.perf_counter(), self.config
            backend = cfg.effective_backend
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
            if self.queue is None:
                raise ValueError(
                    "solve_volume(..., tree=..., quad_order=...) requires "
                    "an OpenCL queue."
                )
            is_cplx_k = cfg.kernel_type == "helmholtz"
            engine = TaylorM2LFarFieldEngine(
                self.queue,
                tree,
                quad_order=int(quad_order),
                near_field_table=near_field_table,
                config=TaylorM2LConfig(
                    tol=cfg.tol,
                    m2l_mode=cfg.m2l_mode,
                    precision=cfg.precision,
                    kernel_type=cfg.kernel_type,
                    kappa=cfg.kappa,
                    helmholtz_k=cfg.helmholtz_k,
                    backend=backend,
                    use_native_c=(backend == "loopty-c"),
                ),
                dtype=np.complex128 if is_cplx_k else np.float64,
            )
            w_arr = np.ascontiguousarray(box_weights)
            f_arr = (
                np.ones_like(w_arr)
                if src_func is None
                else np.ascontiguousarray(src_func)
            )

            def _run_chan(wc: np.ndarray, fc: np.ndarray) -> np.ndarray:
                if backend == "loopty-c":
                    w_arg: Any = wc
                    f_arg: Any = fc
                else:
                    _, cla_mod = _require_pyopencl()
                    w_arg = cla_mod.to_device(self.queue, wc)
                    f_arg = cla_mod.to_device(self.queue, fc)
                return np.asarray(to_host(self.queue, engine.solve(w_arg, f_arg)))

            if not is_cplx_k and (np.iscomplexobj(w_arr) or np.iscomplexobj(f_arr)):
                pot_host: np.ndarray = _run_chan(
                    np.ascontiguousarray(np.real(w_arr), dtype=np.float64),
                    np.ascontiguousarray(np.real(f_arr), dtype=np.float64),
                ) + 1j * _run_chan(
                    np.ascontiguousarray(np.imag(w_arr), dtype=np.float64),
                    np.ascontiguousarray(np.imag(f_arr), dtype=np.float64),
                )
            else:
                pot_host = _run_chan(w_arr, f_arr)
            return UnifiedBoxCodeResult(
                potential=pot_host,
                list1_mode_used="proxy_windowed",
                backend_used=backend,
                timing_ms={"total_ms": (time.perf_counter() - t0) * 1e3},
                metrics={
                    "potential_type": "volume_native",
                    "quad_order": int(quad_order),
                },
            )
        if points is None:
            raise ValueError(
                "solve_volume requires either (tree, quad_order) or points"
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
    backend: Literal["auto", "opencl", "loopty-c"] = "auto",
    m2l_mode: Literal["auto", "monomial_exp", "svd"] = "auto",
    precision: Literal["auto", "fp64", "fp32", "fp16_mixed"] = "auto",
    transform: str = "auto",
    r_cut_ratio: float | None = None,
    q_ord: int | None = None,
    q_far: int | None = None,
    level: int | None = None,
    target_leaf_density: int = 64,
    sub_div: int = 2,
    exclude_self: bool = True,
    far_field_p2m_mode: Literal["proxy", "recurrence"] = "proxy",
) -> UnifiedBoxCodeSolver:
    """Factory creating a configured :class:`UnifiedBoxCodeSolver`."""
    return UnifiedBoxCodeSolver(
        queue,
        UnifiedBoxCodeConfig(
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
        ),
    )
