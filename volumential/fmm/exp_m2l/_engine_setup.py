# SPDX-License-Identifier: MIT
"""Initialization and level-plan construction helpers for ExpM2LFarFieldEngine."""

from __future__ import annotations

import logging
from collections.abc import Sequence
from dataclasses import replace as dataclass_replace
from typing import TYPE_CHECKING, Any, Literal, cast

import numpy as np
from numpy.polynomial.legendre import leggauss

from volumential._runtime.device import _resolve_queue, to_host
from volumential._runtime.native_c_backend import (
    CPUBackend,
    HostScratchPool,
    SolverCalls,
)
from volumential._runtime.precision import (
    DEFAULT_PRECISION_POLICY,
    PrecisionReport,
    auto_precision_tol_for_quad_order,
    check_geometry_fp32_safe,
    device_has_native_fp16,
    device_supports_fp16,
    resolve_precision,
)
from volumential._runtime.traversal import NativeTreeGeometry
from volumential.fmm.exp_m2l.harmonics import (
    _sh_mode_parities,
    _walsh_hadamard_8,
    eval_regular_solid_harmonics,
)
from volumential.fmm.exp_m2l.kernels import _require_pyopencl
from volumential.fmm.exp_m2l.pde_conforming import ExpM2LPDEConformingEngine
from volumential.fmm.exp_m2l.plans import (
    ExpM2LConfig,
    _build_level_m2l_plan,
    _LevelHierarchyPlan,
    _LevelM2LDeviceOps,
    _LevelM2LPlan,
    _List34LevelPlan,
    _upload_level_m2l_ops,
)
from volumential.fmm.exp_m2l.quadrature import (
    ExpM2LQuadratureRule,
    build_exp_m2l_quadrature,
    select_exp_m2l_order,
)
from volumential.fmm.exp_m2l.rsr import (
    build_exp_rsr_m2m_operators,
    build_octant_m2m_matrix,
    resolve_exp_m2m_mode,
)
from volumential.fmm.native_driver import (
    NativeFMMPlan,
    NativeTraversalAdapter,
    build_native_fmm_plan,
)
from volumential.fmm.pde_conforming.config import PDEConformingConfig
from volumential.fmm.unequal_lists import (
    UnequalLists,
)


if TYPE_CHECKING:
    import pyopencl as cl
    import pyopencl.array


logger = logging.getLogger("volumential.fmm.exp_m2l")


class _LevelExpansionList(list):
    """Per-level device expansion list supporting ``+`` and ``+=`` for native
    drivers.
    """

    def __add__(self, other: Any) -> _LevelExpansionList:
        """Return elementwise level-by-level sum of two expansion lists."""
        if not isinstance(other, (list, tuple)) or len(other) != len(self):
            return NotImplemented
        return _LevelExpansionList([a + b for a, b in zip(self, other, strict=True)])

    def __iadd__(self, other: Any) -> _LevelExpansionList:
        """Accumulate *other* in place level-by-level."""
        if not isinstance(other, (list, tuple)) or len(other) != len(self):
            return NotImplemented
        for idx, b in enumerate(other):
            self[idx] += b
        return self


class _ExpM2LTreeIndepProxy:
    """Minimal tree-independent metadata container expected by
    ``BasePDEConformingEngine``.
    """

    def __init__(self, target_kernels: Sequence[Any]) -> None:
        """Store *target_kernels* list."""
        self.target_kernels = tuple(target_kernels)



def _init_engine_impl(
    self,
    queue: cl.CommandQueue,
    tree_or_plan: NativeFMMPlan | NativeTraversalAdapter | Any,
    *,
    quad_order: int,
    near_field_table: Any = None,
    config: ExpM2LConfig | None = None,
    dtype: Any = np.float64,
    kernel: Any = None,
    kernel_extra_kwargs: dict | None = None,
    list1_extra_kwargs: dict | None = None,
) -> None:
    """Initialize the native 6-directional ExpM2L engine on *queue*."""
    self.queue = _resolve_queue(queue, tree_or_plan, None)
    self.config = ExpM2LConfig() if config is None else config
    self.backend: CPUBackend = self.config.effective_backend
    self._use_native_c: bool = self.backend == "loopty-c"
    self.quad_order = int(quad_order)
    self.potential_kind = 1
    self.source_extra_kwargs: dict[str, Any] = {}
    self.dtype = np.dtype(dtype)
    if self.queue is not None:
        _, cla = _require_pyopencl()
        import pyopencl.tools as cl_tools

        self._mem_pool: Any = cl_tools.MemoryPool(
            cl_tools.ImmediateAllocator(self.queue)
        )
    else:
        cla = None
        self._mem_pool = None
    # Arrays and bound calls that stay from one native-C solve to the next.
    self._solver_calls = SolverCalls(enabled=self._use_native_c)
    self._nc_scratch: HostScratchPool = self._solver_calls.scratch

    # Resolve kernel type and Yukawa screening parameter kappa
    kkw = dict(kernel_extra_kwargs or {})
    if kernel is None:
        from sumpy.kernel import LaplaceKernel, YukawaKernel

        if self.config.kernel_type == "yukawa":
            kernel = YukawaKernel(3)
            kkw.setdefault("lam", float(self.config.kappa))
        else:
            kernel = LaplaceKernel(3)
    self.kernel = kernel
    self.kernel_extra_kwargs = kkw

    # Infer kernel type and Yukawa screening parameter kappa
    knl_name = type(kernel).__name__.lower()
    if "yukawa" in knl_name or (
        kernel is None and self.config.kernel_type == "yukawa"
    ):
        lam_name = str(getattr(kernel, "yukawa_lambda_name", "lam"))
        if lam_name in kkw:
            kap = float(kkw[lam_name])
        elif "lam" in kkw:
            kap = float(kkw["lam"])
        else:
            kap = float(self.config.kappa)
        if kap <= 0.0:
            raise ValueError(
                f"Yukawa ExpM2L requires positive {lam_name}/kappa, got {kap!r}"
            )
        kkw.setdefault(lam_name, kap)
        self.kernel_type: Literal["laplace", "yukawa"] = "yukawa"
        self.kappa: float = kap
    elif "laplace" in knl_name:
        self.kernel_type = "laplace"
        self.kappa = 0.0
    else:
        raise ValueError(
            "ExpM2LFarFieldEngine supports only 3D Laplace and Yukawa "
            f"kernels, got {type(kernel).__name__}"
        )

    self.tree_indep = _ExpM2LTreeIndepProxy([self.kernel])

    # Reuse supplied NativeFMMPlan (preserving OOC streaming) or build one
    if isinstance(tree_or_plan, NativeFMMPlan):
        self.native_plan: NativeFMMPlan = tree_or_plan
    else:
        self.native_plan = build_native_fmm_plan(
            tree_or_plan,
            traversal_mode=cast(Any, self.config.traversal_mode),
            queue=self.queue,
            transform=self.config.transform,
        )
    self.traversal: NativeTraversalAdapter = self.native_plan.traversal
    self.tree: Any = self.traversal.tree
    self.geometry: NativeTreeGeometry = self.native_plan.geometry
    if int(self.geometry.dim) != 3:
        raise ValueError(
            "ExpM2LFarFieldEngine supports 3D trees only, "
            f"got dim={self.geometry.dim}"
        )
    if not getattr(self.tree, "sources_are_targets", False):
        raise ValueError(
            "ExpM2LFarFieldEngine requires tree.sources_are_targets=True; "
            "non-collocated source and target trees are not supported"
        )
    self.nlevels: int = int(self.traversal.nlevels)
    self.nboxes: int = int(self.geometry.n_boxes)
    self._level_start_box_nrs: np.ndarray = np.asarray(
        to_host(self.queue, self.tree.level_start_box_nrs), dtype=np.int64
    )
    self._root_extent: float = float(self.tree.root_extent)

    # Resolve precision tier (fp64 / fp32 / fp16_mixed)
    policy = (
        DEFAULT_PRECISION_POLICY
        if self.config.precision_policy is None
        else self.config.precision_policy
    )
    req_tol = float(self.config.tol)
    uses_pde_near = (
        near_field_table is not None and self.config.pde_conforming is not False
    )
    eff_prec_tol = (
        auto_precision_tol_for_quad_order(
            req_tol,
            quad_order=self.quad_order,
            dim=3,
            pde_conforming=uses_pde_near,
            fp64_max_tol=policy.fp64_max_tol,
            fp32_max_tol=policy.fp32_max_tol,
        )
        if self.config.precision == "auto"
        else req_tol
    )
    cl_dev = getattr(self.queue, "device", None)
    has_fp16 = (
        device_has_native_fp16(cl_dev, backend=self.backend)
        if self.config.precision == "auto"
        else device_supports_fp16(cl_dev)
    )
    prec_report = resolve_precision(
        self.config.precision,
        eps=eff_prec_tol,
        has_fp16=has_fp16,
        dtype=self.dtype,
        is_complex=False,
        policy=policy,
    )
    if eff_prec_tol < req_tol:
        if prec_report.resolved == "fp64":
            prec_report = dataclass_replace(
                prec_report,
                eps=req_tol,
                fallback_reason="high_order_fp32_conditioning",
            )
        elif prec_report.resolved == "fp32":
            prec_report = dataclass_replace(
                prec_report,
                eps=req_tol,
                fallback_reason="high_order_fp16_conditioning",
            )
    if prec_report.resolved in ("fp32", "fp16", "mixed"):
        min_ll, max_ll = self.geometry._leaf_level_bounds
        geom_check = check_geometry_fp32_safe(
            self._root_extent,
            dim=3,
            min_level=min_ll,
            max_level=max_ll,
            policy=policy,
        )
        if not geom_check.fp32_safe:
            if policy.allow_fallback:
                prec_report = dataclass_replace(
                    resolve_precision(
                        "fp64",
                        eps=req_tol,
                        dtype=self.dtype,
                        is_complex=False,
                        policy=policy,
                    ),
                    requested=prec_report.requested,
                    source="fallback_dynamic_range",
                    dynamic_range_safety_margin=geom_check.safety_margin,
                    fallback_reason=geom_check.reason or "geometry_scale_overflow",
                )
            else:
                raise OverflowError(
                    f"Domain geometry scale ({geom_check.reason}; "
                    f"root_extent={self._root_extent:.3e}, "
                    f"levels=[{min_ll}, {max_ll}]) cannot be represented safely "
                    f"in {prec_report.resolved}; use precision='fp64' or enable "
                    "allow_fallback"
                )
    self.precision_report: PrecisionReport = prec_report
    self._use_fp16_e2e: bool = self.precision_report.resolved == "fp16"
    if self.precision_report.resolved == "fp64":
        self.precision_mode: str = "fp64"
        self.work_dtype: np.dtype[Any] = np.dtype(np.float64)
    elif self._use_fp16_e2e:
        self.precision_mode = "fp16_mixed"
        self.work_dtype = np.dtype(np.float32)
    elif self.precision_report.resolved == "mixed":
        self.precision_mode = "mixed"
        self.work_dtype = np.dtype(np.float32)
    else:
        self.precision_mode = "fp32"
        self.work_dtype = np.dtype(np.float32)

    # Effective far-field tolerance & spherical-harmonic order p
    max_kappa_b = (
        self.kappa
        * self._root_extent
        * (0.5 ** min(2, max(0, self.nlevels - 1)))
    )
    self.order: int = (
        select_exp_m2l_order(self.config.tol, kappa_b=max_kappa_b)
        if self.config.order is None
        else int(self.config.order)
    )
    self.n_sh: int = (self.order + 1) ** 2
    self.m2m_mode: Literal["dense_wh", "rotate_shift_rotate"] = (
        resolve_exp_m2m_mode(
            self.config.m2m_mode,
            self.order,
            backend=self.backend,
            device=getattr(self.queue, "device", None),
            dtype=self.work_dtype,
            kappa=self.kappa,
        )
    )

    # Shared static device tables for octant Walsh-Hadamard M2M/L2L
    wh_h = np.ascontiguousarray(_walsh_hadamard_8(), dtype=self.work_dtype)
    self._wh_signs_host: np.ndarray = wh_h
    self._wh_signs_dev: Any = (
        cla.to_device(self.queue, wh_h) if cla is not None else None
    )
    if self.m2m_mode == "dense_wh":
        sh_pars = _sh_mode_parities(self.order)
        par_xor = np.ascontiguousarray(
            np.bitwise_xor(sh_pars[:, None], sh_pars[None, :]), dtype=np.int32
        )
        self._par_xor_host: np.ndarray = par_xor
        self._par_xor_dev: Any = (
            cla.to_device(self.queue, par_xor) if cla is not None else None
        )
    else:
        self._par_xor_host = np.zeros((1, 1), dtype=np.int32)
        self._par_xor_dev = (
            cla.to_device(self.queue, self._par_xor_host)
            if cla is not None
            else None
        )
    self._user_source_ids_host: np.ndarray | None = None
    self._sorted_target_ids_host: np.ndarray | None = None

    # Caches for per-level operators, plans, and leaf geometry
    self._level_ops_cache: dict[
        tuple[int, float, float, str], _LevelM2LDeviceOps
    ] = {}
    self._m2l_plans: dict[int, _LevelM2LPlan] = {}
    self._hier_plans: dict[int, _LevelHierarchyPlan] = {}
    self._leaf_gidx_cache: dict[
        int,
        tuple[
            pyopencl.array.Array,
            pyopencl.array.Array,
            pyopencl.array.Array,
        ],
    ] = {}
    self._leaf_gidx_host_cache: dict[
        int, tuple[np.ndarray, np.ndarray, np.ndarray]
    ] = {}
    self._p2m_mat_cache: dict[int, pyopencl.array.Array] = {}
    self._p2m_mat_host_cache: dict[int, np.ndarray] = {}
    self._l2p_mat_cache: dict[int, pyopencl.array.Array] = {}
    self._l2p_mat_host_cache: dict[int, np.ndarray] = {}
    self._list3_plan_cache: dict[int, _List34LevelPlan] = {}
    self._list3_host_cache: dict[int, dict[str, Any]] = {}
    self._list4_plan_cache: dict[tuple[int, int], Any] = {}
    self._list4_host_cache: dict[tuple[int, int], Any] = {}
    self._unequal_lists = UnequalLists(
        self,
        self.config.unequal_lists,
        backend=self.backend,
        wave_tol=self.config.tol if self.kappa == 0.0 else None,
    )
    self._nc_l3_inputs_cache: tuple[list[np.ndarray], list[Any]] | None = None
    self._nc_l3_inputs_built: bool = False
    self._nc_l4_inputs_cache: tuple[np.ndarray, np.ndarray] | None = None
    self._nc_l4_inputs_built: bool = False
    self._list4_plan: _List34LevelPlan | None = None
    self._list4_plan_built: bool = False
    self._user_target_ids: pyopencl.array.Array | None = None
    self._pde_accumulate_pot: Any = None
    self._driver_skip_empty_stage_alloc = False
    self._last_stage_zero = False

    # Pre-resolve canonical reference rule (at coarsest M2L level 2 or 0)
    ref_lev = min(2, max(0, self.nlevels - 1))
    self._ref_rule: ExpM2LQuadratureRule = build_exp_m2l_quadrature(
        self.config.tol,
        kappa_b=self.kappa * self._root_extent * (0.5**ref_lev),
    )

    # Optional List 1 near-field table & Wave-9d PDE-conforming leaf engine
    self._has_near_field = near_field_table is not None
    self._pde_conforming_engine: ExpM2LPDEConformingEngine | None = None
    self._pde_conforming_arg: Any = self.config.pde_conforming
    self._pde_conforming_auto: bool = self.config.pde_conforming == "auto"
    self._pde_defer_list1_decode = False
    self._pde_driver_pass_active = False
    self._pde_canonical_src_weights = False

    if self._has_near_field:
        self._init_nearfield_and_list4(
            near_field_table=near_field_table,
            tree=self.tree,
            traversal=self.traversal,
            queue=self.queue,
            source_extra_kwargs=None,
            kernel_extra_kwargs=self.kernel_extra_kwargs,
            list1_extra_kwargs=list1_extra_kwargs,
            list4_upsampling=self.config.list4_upsampling,
            assemble_mixed_screened=False,
        )
        pde_arg = self.config.pde_conforming
        if pde_arg == "auto" or pde_arg is True:
            pde_cfg: Any = PDEConformingConfig(
                precision=self.precision_mode,
                precision_tol=self.config.tol,
                precision_policy=self.config.precision_policy,
                transform=self.config.transform,
                traversal_mode=cast(Any, self.config.traversal_mode),
                orbit_resident_tables="auto",
                backend=self.backend,
            )
        elif isinstance(pde_arg, dict):
            merged = dict(pde_arg)
            merged.setdefault("precision", self.precision_mode)
            if "precision" not in pde_arg or pde_arg["precision"] == "auto":
                merged.setdefault("precision_tol", self.config.tol)
            merged.setdefault("transform", self.config.transform)
            merged.setdefault("traversal_mode", self.config.traversal_mode)
            merged.setdefault("backend", self.backend)
            pde_cfg = PDEConformingConfig(**merged)
        elif isinstance(pde_arg, PDEConformingConfig):
            pde_cfg = (
                dataclass_replace(pde_arg, backend="loopty-c")
                if (
                    self._use_native_c
                    and pde_arg.effective_backend != "loopty-c"
                )
                else pde_arg
            )
        else:
            pde_cfg = pde_arg

        self._init_pde_conforming(
            pde_cfg,
            ExpM2LPDEConformingEngine,
            backend_label="ExpM2L",
            was_auto=(pde_arg == "auto"),
        )
    else:
        self._init_list4_upsampling(self.config.list4_upsampling, 3)
        self._init_nearfield_caches(list1_extra_kwargs)


def _get_leaf_box_gather_and_mats_impl(
    self, lev: int, lev_boxes_host: np.ndarray
) -> tuple[
    pyopencl.array.Array,
    pyopencl.array.Array,
    pyopencl.array.Array,
    pyopencl.array.Array,
]:
    """Build cached ``(box_gidx, dst_local_ids, p2m_mat, l2p_mat)`` for *lev*."""
    _, cla = _require_pyopencl()
    if lev not in self._leaf_gidx_cache:
        q = self.quad_order
        n_q = q**3
        box_starts = np.asarray(
            to_host(self.queue, self.tree.box_source_starts), dtype=np.int64
        )
        box_centers = np.asarray(
            to_host(self.queue, self.tree.box_centers), dtype=np.float64
        )
        sources = np.asarray(
            [to_host(self.queue, c) for c in self.tree.sources], dtype=np.float64
        )
        b_l = self._root_extent * (0.5**lev)
        xi_1d, _ = leggauss(q)
        xi_u = 0.5 * xi_1d
        strides = np.array([q * q, q, 1], dtype=np.int64)

        n_lv = int(lev_boxes_host.size)
        gidx = np.empty((n_lv, n_q), dtype=np.int32)
        for idx_b, bid in enumerate(lev_boxes_host.tolist()):
            s0 = int(box_starts[bid])
            pts_rel = (
                sources[:, s0 : s0 + n_q] - box_centers[:, bid : bid + 1]
            ) / b_l
            c_pos = sum(
                np.argmin(np.abs(pts_rel[ax, :, None] - xi_u[None, :]), axis=1)
                * strides[ax]
                for ax in range(3)
            )
            inv_p = np.empty(n_q, dtype=np.int32)
            inv_p[c_pos] = np.arange(s0, s0 + n_q, dtype=np.int32)
            gidx[idx_b] = inv_p

        lev_start = int(self._level_start_box_nrs[lev])
        dst_ids = (lev_boxes_host - lev_start).astype(np.int32)
        gidx_c = np.ascontiguousarray(gidx)
        dst_c = np.ascontiguousarray(dst_ids)
        boxes_c = np.ascontiguousarray(lev_boxes_host, dtype=np.int32)
        self._leaf_gidx_host_cache[lev] = (gidx_c, dst_c, boxes_c)
        self._leaf_gidx_cache[lev] = (
            cla.to_device(self.queue, gidx_c),
            cla.to_device(self.queue, dst_c),
            cla.to_device(self.queue, boxes_c),
        )

    if lev not in self._p2m_mat_cache:
        q = self.quad_order
        xi_1d, _ = leggauss(q)
        xi_u = 0.5 * xi_1d
        grid = np.stack(
            [g.ravel() for g in np.meshgrid(xi_u, xi_u, xi_u, indexing="ij")],
            axis=0,
        )
        b_l = self._root_extent * (0.5**lev)
        gamma_l = self.kappa * b_l
        r_mat = eval_regular_solid_harmonics(
            self.order, grid[0], grid[1], grid[2], kappa_b=gamma_l
        )  # (n_q, n_sh)
        p2m_h = np.ascontiguousarray(r_mat.T, dtype=self.work_dtype)
        l2p_h = np.ascontiguousarray(r_mat, dtype=self.work_dtype)
        self._p2m_mat_host_cache[lev] = p2m_h
        self._l2p_mat_host_cache[lev] = l2p_h
        self._p2m_mat_cache[lev] = cla.to_device(self.queue, p2m_h)
        self._l2p_mat_cache[lev] = cla.to_device(self.queue, l2p_h)

    gidx_dev, dst_dev, _ = self._leaf_gidx_cache[lev]
    return gidx_dev, dst_dev, self._p2m_mat_cache[lev], self._l2p_mat_cache[lev]


def _get_hierarchy_plan_impl(self, parent_level: int) -> _LevelHierarchyPlan | None:
    """Build or retrieve cached octant-butterfly plan for *parent_level*."""
    if parent_level in self._hier_plans:
        return self._hier_plans[parent_level]
    _, cla = _require_pyopencl()

    child_level = parent_level + 1
    if child_level >= self.nlevels:
        return None
    p_start = int(self._level_start_box_nrs[parent_level])
    p_stop = int(self._level_start_box_nrs[parent_level + 1])
    c_start = int(self._level_start_box_nrs[child_level])
    c_stop = int(self._level_start_box_nrs[child_level + 1])
    if p_stop <= p_start or c_stop <= c_start:
        return None

    self.geometry.ensure_hierarchy()
    assert self.geometry.parent_box_ids is not None
    child_boxes = np.arange(c_start, c_stop, dtype=np.int32)
    child_parents = self.geometry.parent_box_ids[child_boxes]
    child_coords = self.geometry.box_coords[child_boxes]
    # Flip mask relative to canonical (+, +, +) octant (where t_m2m is built):
    # bit a = 0 means +0.25 (odd child coord, no flip), bit a = 1 means -0.25
    # (flip).
    child_octs = (
        (1 - (child_coords[:, 0] & 1))
        | ((1 - (child_coords[:, 1] & 1)) << 1)
        | ((1 - (child_coords[:, 2] & 1)) << 2)
    ).astype(np.int32)

    uniq_parents, inv_p = np.unique(child_parents, return_inverse=True)
    n_par = int(uniq_parents.size)
    if n_par == 0:
        return None

    c_ids = np.zeros((n_par, 8), dtype=np.int32)
    c_val = np.zeros((n_par, 8), dtype=self.work_dtype)
    c_local = (child_boxes - c_start).astype(np.int32)
    c_ids[inv_p, child_octs] = c_local
    c_val[inv_p, child_octs] = self.work_dtype.type(1.0)

    p_local = (uniq_parents - p_start).astype(np.int32)
    b_child = self._root_extent * (0.5**child_level)
    use_rsr = self.m2m_mode == "rotate_shift_rotate"
    if use_rsr:
        rsr_ops = build_exp_rsr_m2m_operators(
            self.order, kappa_b_child=self.kappa * b_child
        )
        dummy_f = cla.to_device(
            self.queue, np.zeros((1, 1), dtype=self.work_dtype)
        )
        dummy_i = cla.to_device(self.queue, np.zeros((1, 1, 1), dtype=np.int32))
        t_m2m_dev = dummy_f
        t_l2l_val_dev = cla.to_device(
            self.queue, np.zeros((1, 1, 1), dtype=self.work_dtype)
        )
        t_l2l_row_dev = dummy_i
    else:
        rsr_ops = None
        t_m2m_h = build_octant_m2m_matrix(
            self.order, kappa_b_child=self.kappa * b_child
        )
        t_m2m_dev = cla.to_device(
            self.queue, np.ascontiguousarray(t_m2m_h.T, dtype=self.work_dtype)
        )
        # Pack L2L by octant parity sector k = par(nu) ^ par(mu) into
        # (8, k_par_max, n_sh)
        sh_pars = _sh_mode_parities(self.order)
        par_groups: list[np.ndarray] = [
            np.flatnonzero(sh_pars == kp).astype(np.int32) for kp in range(8)
        ]
        k_par_max = max(int(g.size) for g in par_groups)
        t_l2l_val_h = np.zeros((8, k_par_max, self.n_sh), dtype=self.work_dtype)
        t_l2l_row_h = np.zeros((8, k_par_max, self.n_sh), dtype=np.int32)
        for mu in range(self.n_sh):
            p_mu = int(sh_pars[mu])
            for k in range(8):
                rows = par_groups[k ^ p_mu]
                nr = int(rows.size)
                if nr > 0:
                    t_l2l_val_h[k, :nr, mu] = t_m2m_h[rows, mu].astype(
                        self.work_dtype, copy=False
                    )
                    t_l2l_row_h[k, :nr, mu] = rows
        t_l2l_val_dev = cla.to_device(
            self.queue, np.ascontiguousarray(t_l2l_val_h)
        )
        t_l2l_row_dev = cla.to_device(
            self.queue, np.ascontiguousarray(t_l2l_row_h)
        )

    hplan = _LevelHierarchyPlan(
        parent_level=parent_level,
        child_level=child_level,
        n_parents=n_par,
        n_active_children=int(child_boxes.size),
        child_ids_dev=cla.to_device(self.queue, c_ids),
        child_valid_dev=cla.to_device(self.queue, c_val),
        parent_local_ids_dev=cla.to_device(self.queue, p_local),
        active_child_parent_dev=cla.to_device(
            self.queue, np.ascontiguousarray(inv_p, dtype=np.int32)
        ),
        active_child_oct_dev=cla.to_device(
            self.queue, np.ascontiguousarray(child_octs, dtype=np.int32)
        ),
        active_child_dst_dev=cla.to_device(
            self.queue, np.ascontiguousarray(c_local, dtype=np.int32)
        ),
        t_m2m_dev=t_m2m_dev,
        t_l2l_val_dev=t_l2l_val_dev,
        t_l2l_row_dev=t_l2l_row_dev,
        use_rsr_m2m=use_rsr,
        rsr_ops=rsr_ops,
    )
    self._hier_plans[parent_level] = hplan
    return hplan


def _get_m2l_level_plan_impl(self, level: int) -> _LevelM2LPlan:
    """Build or retrieve cached 6-cone M2L plan for *level*."""
    plan_lv = self._m2l_plans.get(level)
    if plan_lv is not None:
        return plan_lv
    b_l = self._root_extent * (0.5**level)
    ops = _upload_level_m2l_ops(
        self.queue,
        self.order,
        b_l,
        self.kappa,
        self.config.tol,
        self.work_dtype,
        self._level_ops_cache,
    )
    lstarts_totp = self.traversal._structural_host[
        "level_start_target_or_target_parent_box_nrs"
    ]
    totp_all = self.traversal._structural_host["target_or_target_parent_boxes"]
    totp_lev = totp_all[int(lstarts_totp[level]) : int(lstarts_totp[level + 1])]
    plan_lv = _build_level_m2l_plan(
        self.queue,
        level,
        self.geometry,
        self.native_plan.traversal_plan,
        self._level_start_box_nrs,
        totp_lev,
        ops,
        self.work_dtype,
        use_merge_shift=bool(self.config.use_merge_shift),
    )
    self._m2l_plans[level] = plan_lv
    return plan_lv
