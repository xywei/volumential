# SPDX-License-Identifier: MIT
"""Initialization and hierarchy/M2L/leaf-gather planning for TaylorM2L."""

from __future__ import annotations

import math
from dataclasses import replace as dataclass_replace
from typing import TYPE_CHECKING, Any, Literal, cast

import numpy as np
from numpy.polynomial.legendre import leggauss

from volumential._runtime.device import (
    _resolve_queue,
)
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
from volumential.fmm.native_driver import (
    NativeFMMPlan,
    NativeTraversalAdapter,
    build_native_fmm_plan,
)
from volumential.fmm.pde_conforming.config import (
    PDEConformingConfig,
)
from volumential.fmm.pde_recurrence import (
    PDESymmetryResult,
    detect_pde_symmetry,
)
from volumential.fmm.taylor_m2l.basis import (
    ParsedTaylorKernel,
    TaylorBasisSpec,
    build_taylor_octant_m2m,
    eval_taylor_basis,
    parse_taylor_kernel,
    walsh_hadamard,
)
from volumential.fmm.taylor_m2l.engine._config import TaylorM2LConfig
from volumential.fmm.taylor_m2l.engine._pde_engine import (
    TaylorM2LPDEConformingEngine,
)
from volumential.fmm.taylor_m2l.engine._schedules import (
    _engine_to_host as to_host,
    _require_pyopencl,
    _TaylorTreeIndepProxy,
)
from volumential.fmm.taylor_m2l.legendre_basis import (
    AUTO_LEGENDRE_KB_THRESHOLD,
    AUTO_LEGENDRE_ORDER_THRESHOLD,
    LegendreBasisSpec,
    _quantize_pde_terms,
    adjoint_pde_terms,
    build_legendre_all_orthant_m2m,
    build_legendre_octant_m2m,
    is_self_adjoint_pde,
    normalize_pde_terms,
    parse_symbolic_pde,
    pde_order_from_terms,
    resolve_basis_kind,
    select_adaptive_orders_by_level,
)
from volumential.fmm.taylor_m2l.operators import (
    select_taylor_m2l_order,
)
from volumential.fmm.taylor_m2l.plans import (
    BesselLevelDeviceOps,
    LevelHierarchyPlan,
    LevelM2LPlan,
    List4DevicePlan,
    List34LevelPlan,
    MonomialLevelDeviceOps,
    SVDLevelDeviceOps,
    build_level_m2l_plan,
    upload_bessel_level_ops,
    upload_monomial_level_ops,
    upload_svd_level_ops,
)
from volumential.fmm.taylor_m2l.recurrence_basis import (
    RecurrenceBasisSpec,
    build_recurrence_all_orthant_m2m,
    build_recurrence_octant_m2m,
)
from volumential.fmm.taylor_m2l.rsr_m2m import (
    RSR_SUPPORTED_KINDS,
    SO3BasisSpec,
    build_rsr_dense_octant_m2m,
    build_rsr_m2m_operators,
    resolve_m2m_mode,
)
from volumential.fmm.unequal_lists import (
    UnequalLists,
)


if TYPE_CHECKING:
    import pyopencl as cl
    import pyopencl.array


def _init_far_field_engine_impl(
    self,
    queue: cl.CommandQueue,
    tree_or_plan: NativeFMMPlan | NativeTraversalAdapter | Any,
    *,
    quad_order: int,
    near_field_table: Any = None,
    config: TaylorM2LConfig | None = None,
    dtype: Any = np.float64,
    kernel: Any = None,
    kernel_extra_kwargs: dict | None = None,
    list1_extra_kwargs: dict | None = None,
) -> None:
    """Initialize the Wave-11 Cartesian Taylor 6-cone FMM engine on *queue*."""
    self.queue = _resolve_queue(queue, tree_or_plan, None)
    self.config = TaylorM2LConfig() if config is None else config
    self.backend: CPUBackend = self.config.effective_backend
    self._use_native_c: bool = self.backend == "loopty-c"
    self.quad_order = int(quad_order)
    self.potential_kind = 1
    self.source_extra_kwargs: dict[str, Any] = {}
    if self.queue is not None:
        cl, cla = _require_pyopencl()
        import pyopencl.tools as cl_tools

        self._mem_pool: Any = cl_tools.MemoryPool(
            cl_tools.ImmediateAllocator(self.queue)
        )
    else:
        cl = cla = None
        self._mem_pool = None
    # Arrays and bound calls that stay from one native-C solve to the next.
    self._solver_calls = SolverCalls(enabled=self._use_native_c)
    self._nc_scratch: HostScratchPool = self._solver_calls.scratch

    # Build or reuse Wave-9c NativeFMMPlan first so spatial dim is known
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
    self.dim: int = int(self.geometry.dim)
    if self.dim not in (1, 2, 3):
        raise ValueError(
            f"TaylorM2LFarFieldEngine supports dim in (1, 2, 3), got "
            f"dim={self.dim}"
        )
    self.n_orth: int = 1 << self.dim
    if not getattr(self.tree, "sources_are_targets", False):
        raise ValueError(
            "TaylorM2LFarFieldEngine requires tree.sources_are_targets=True"
        )
    self.nlevels: int = int(self.traversal.nlevels)
    self.nboxes: int = int(self.geometry.n_boxes)
    self._level_start_box_nrs: np.ndarray = np.asarray(
        to_host(self.queue, self.tree.level_start_box_nrs), dtype=np.int64
    )
    self._root_extent: float = float(self.tree.root_extent)

    self.parsed_kernel: ParsedTaylorKernel = parse_taylor_kernel(
        kernel=kernel,
        kernel_type=self.config.kernel_type,
        kappa=self.config.kappa,
        helmholtz_k=self.config.helmholtz_k,
        kernel_extra_kwargs=kernel_extra_kwargs,
        dim=self.dim,
    )
    self.kernel = self.parsed_kernel.kernel
    self.kernel_extra_kwargs = dict(self.parsed_kernel.kernel_extra_kwargs)
    self.is_complex: bool = self.parsed_kernel.is_complex
    self.dtype = np.dtype(
        np.complex128
        if (self.is_complex and np.dtype(dtype).kind != "c")
        else dtype
    )
    self.real_dtype = np.dtype(
        np.float32
        if (self.dtype.itemsize <= 8 and self.is_complex)
        or (not self.is_complex and self.dtype.itemsize <= 4)
        else np.float64
    )
    self.tree_indep = _TaylorTreeIndepProxy([self.kernel])

    # Resolve symbolic plane-wave differential-operator lifting (Wave-12a)
    from volumential.fmm.taylor_m2l._lifting import resolve_lifting_spec

    self._lifting_spec = resolve_lifting_spec(self.parsed_kernel)

    # Optional custom constant-coefficient linear PDE specification
    self._custom_pde_terms_phys: (
        dict[tuple[int, ...], float | complex] | None
    ) = None
    self._custom_pde_terms_adj_phys: (
        dict[tuple[int, ...], float | complex] | None
    ) = None
    self._custom_pde_terms_key: (
        tuple[tuple[tuple[int, ...], complex], ...] | None
    ) = None
    if self.config.pde_terms is not None:
        self._custom_pde_terms_phys = normalize_pde_terms(
            self.config.pde_terms, dim=self.dim, box_extent=1.0
        )
    elif self.config.pde_expr is not None:
        self._custom_pde_terms_phys = parse_symbolic_pde(
            self.config.pde_expr,
            self.config.pde_diff_vars,
            box_extent=1.0,
            params=self.config.pde_params,
        )
        if self._custom_pde_terms_phys:
            pde_dim = len(next(iter(self._custom_pde_terms_phys)))
            if pde_dim != self.dim:
                raise ValueError(
                    f"pde_expr dimension {pde_dim} does not match "
                    f"tree dim={self.dim}"
                )
    if self._custom_pde_terms_phys is not None:
        if any(
            abs(complex(c).imag) > 0.0
            for c in self._custom_pde_terms_phys.values()
        ):
            raise NotImplementedError(
                "Complex-coefficient custom pde_terms/pde_expr are supported "
                "by build_legendre_pde_basis and build_legendre_m2l_matrices, "
                "not yet by TaylorM2LFarFieldEngine real P2M/L2P kernels."
            )
        self._custom_pde_terms_key = _quantize_pde_terms(
            self._custom_pde_terms_phys, self.dim
        )
        if not is_self_adjoint_pde(self._custom_pde_terms_phys):
            self._custom_pde_terms_adj_phys = adjoint_pde_terms(
                self._custom_pde_terms_phys
            )
    self._effective_pde_order: int = (
        pde_order_from_terms(self._custom_pde_terms_phys)
        if self._custom_pde_terms_phys is not None
        else self.parsed_kernel.pde_order
    )

    # Resolve M2L mode
    ref_lev = min(2, max(0, self.nlevels - 1))
    max_param_b = self.parsed_kernel.param_at_extent(
        self._root_extent * (0.5**ref_lev)
    )
    from volumential.fmm.taylor_m2l._helmholtz_exp import (
        HELMHOLTZ_MONOMIAL_EXP_MAX_KB,
        helmholtz_supports_monomial_exp,
    )

    mono_supported_kinds = {
        1: ("yukawa",),
        2: ("laplace", "yukawa"),
        3: ("laplace", "yukawa", "biharmonic"),
    }[self.dim]
    helmholtz_mono_ok = (
        self.parsed_kernel.kind == "helmholtz"
        and helmholtz_supports_monomial_exp(self.dim, max_param_b)
    )
    supports_monomial = self._custom_pde_terms_phys is None and (
        self.parsed_kernel.kind in mono_supported_kinds
        or self._lifting_spec is not None
        or helmholtz_mono_ok
    )
    if self.config.m2l_mode == "auto":
        self.m2l_mode: Literal["monomial_exp", "svd"] = (
            "monomial_exp" if supports_monomial else "svd"
        )
    else:
        if self.config.m2l_mode == "monomial_exp" and not supports_monomial:
            if (
                self._custom_pde_terms_phys is None
                and self.parsed_kernel.kind == "helmholtz"
                and self.dim in (2, 3)
            ):
                raise ValueError(
                    f"m2l_mode='monomial_exp' for {self.dim}D Helmholtz "
                    f"supports box wavenumber kb <= "
                    f"{HELMHOLTZ_MONOMIAL_EXP_MAX_KB:g}, got "
                    f"kb={max_param_b:.3g}; use m2l_mode='svd' or 'auto' "
                    f"for higher frequencies"
                )
            raise ValueError(
                f"m2l_mode='monomial_exp' in {self.dim}D supports "
                f"{mono_supported_kinds}, symbolically lifted kernels, and "
                f"2D/3D Helmholtz for kb <= {HELMHOLTZ_MONOMIAL_EXP_MAX_KB:g} "
                f"(without custom pde_terms); "
                f"use m2l_mode='svd' or 'auto' for {self.parsed_kernel.kind!r}"
            )
        self.m2l_mode = cast(
            Literal["monomial_exp", "svd"], self.config.m2l_mode
        )

    # Resolve precision tier (fp64 / fp32 / fp16_mixed)
    policy = (
        DEFAULT_PRECISION_POLICY
        if self.config.precision_policy is None
        else self.config.precision_policy
    )
    req_tol = float(self.config.tol)
    # 3D Biharmonic monomial_exp subtracts C_const ~ 150 from r ~ 2 (~2.5
    # digits of cancellation), so auto-precision tightens its tol by 1e-2.
    eff_prec_tol = (
        req_tol * 1e-2
        if (
            self.m2l_mode == "monomial_exp"
            and self.dim == 3
            and (
                self.parsed_kernel.kind == "biharmonic"
                or (
                    self._lifting_spec is not None
                    and self._lifting_spec.base_kind == "biharmonic"
                )
            )
            and self.config.precision == "auto"
        )
        else req_tol
    )
    uses_pde_near = (
        near_field_table is not None and self.config.pde_conforming is not False
    )
    high_order_tightened = False
    if self.config.precision == "auto":
        q_tol = auto_precision_tol_for_quad_order(
            eff_prec_tol,
            quad_order=self.quad_order,
            dim=self.dim,
            pde_conforming=uses_pde_near,
            fp64_max_tol=policy.fp64_max_tol,
            fp32_max_tol=policy.fp32_max_tol,
        )
        if q_tol < eff_prec_tol:
            eff_prec_tol = q_tol
            high_order_tightened = True
    supports_fp16_e2e = (
        not self.is_complex
        and self.m2l_mode == "monomial_exp"
        and self._lifting_spec is None
        and not (self.dim == 3 and self.parsed_kernel.kind == "biharmonic")
    )
    cl_dev = getattr(self.queue, "device", None)
    dev_fp16 = (
        device_has_native_fp16(cl_dev, backend=self.backend)
        if self.config.precision == "auto"
        else device_supports_fp16(cl_dev)
    )
    prec_report = resolve_precision(
        self.config.precision,
        eps=eff_prec_tol,
        has_fp16=supports_fp16_e2e and dev_fp16,
        dtype=self.real_dtype,
        is_complex=self.is_complex,
        policy=policy,
    )
    if high_order_tightened:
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
        leaf_bounds = getattr(self.geometry, "_leaf_level_bounds", None)
        if leaf_bounds is not None:
            min_ll, max_ll = leaf_bounds
        else:
            leaf_ids = getattr(self.geometry, "leaf_box_ids", None)
            box_levs = getattr(self.geometry, "box_levels", None)
            if (
                leaf_ids is not None
                and box_levs is not None
                and len(leaf_ids) > 0
            ):
                ll_arr = np.asarray(box_levs)[np.asarray(leaf_ids)]
                min_ll, max_ll = int(ll_arr.min()), int(ll_arr.max())
            else:
                min_ll, max_ll = 0, 0
        geom_check = check_geometry_fp32_safe(
            self._root_extent,
            dim=self.dim,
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
                        dtype=self.real_dtype,
                        is_complex=self.is_complex,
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
    self._use_fp16_e2e: bool = (
        supports_fp16_e2e and self.precision_report.resolved == "fp16"
    )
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

    # Expansion order p (uniform or per-level adaptive) and basis kind
    if self.config.order is None:
        base_order = select_taylor_m2l_order(
            self.config.tol,
            kind=self.parsed_kernel.kind,
            param_b=max_param_b,
            dim=self.dim,
        )
        if self._lifting_spec is not None and self._lifting_spec.deriv_order > 0:
            if self.dim == 3:
                d_ord = self._lifting_spec.deriv_order
                if d_ord == 1:
                    bump = 2
                elif self._lifting_spec.base_kind == "laplace":
                    bump = 6
                else:
                    bump = 4
            else:
                bump = min(3, self._lifting_spec.deriv_order)
            base_order = min(24, base_order + bump)
    else:
        base_order = int(self.config.order)
    obl = self.config.order_by_level
    if obl == "auto":
        self._order_by_level: tuple[int, ...] = select_adaptive_orders_by_level(
            self.nlevels,
            self._root_extent,
            tol=self.config.tol,
            kind=self.parsed_kernel.kind,
            param=self.parsed_kernel.param,
            dim=self.dim,
        )
    elif isinstance(obl, dict):
        self._order_by_level = tuple(
            int(obl.get(lv, base_order)) for lv in range(self.nlevels)
        )
    elif obl is not None:
        seq = tuple(int(x) for x in obl)
        if len(seq) != self.nlevels:
            raise ValueError(
                f"order_by_level sequence length {len(seq)} does not match "
                f"nlevels={self.nlevels}"
            )
        self._order_by_level = seq
    else:
        self._order_by_level = tuple(base_order for _ in range(self.nlevels))

    self._has_varying_orders: bool = len(set(self._order_by_level)) > 1
    self.order: int = self._order_by_level[ref_lev]
    max_active_order = max(
        self._order_by_level[lv]
        for lv in range(min(2, self.nlevels - 1), self.nlevels)
    )
    if self._has_varying_orders and self.config.basis == "monomial":
        raise ValueError(
            "order_by_level with varying orders across levels requires "
            "basis='legendre' or basis='auto'"
        )
    if (
        self._custom_pde_terms_phys is not None
        and self.config.basis == "monomial"
    ):
        raise ValueError(
            "custom pde_terms/pde_expr requires basis='legendre' or basis='auto'"
        )
    # Build PDE symmetry descriptor for Wave-14d auto/recurrence dispatch
    pde_for_sym: Any = None
    pde_sym_kwargs: dict[str, Any] = {}
    if self.dim in (2, 3) and self._lifting_spec is None:
        if self._custom_pde_terms_phys is not None:
            pde_for_sym = self._custom_pde_terms_phys
        elif self.parsed_kernel.kind == "laplace":
            pde_for_sym = "laplace"
        elif self.parsed_kernel.kind == "yukawa":
            pde_for_sym = "yukawa"
            pde_sym_kwargs = {"kappa": float(self.parsed_kernel.param)}
        elif self.parsed_kernel.kind == "helmholtz":
            pde_for_sym = "helmholtz"
            pde_sym_kwargs = {"k": float(self.parsed_kernel.param)}
        elif self.parsed_kernel.kind == "biharmonic":
            pde_for_sym = "biharmonic"
        elif self.parsed_kernel.kind == "modified_biharmonic":
            pde_for_sym = "screened_biharmonic"
            pde_sym_kwargs = {"kappa": float(self.parsed_kernel.param)}

    self.pde_symmetry: PDESymmetryResult | None = (
        detect_pde_symmetry(pde_for_sym, dim=self.dim, **pde_sym_kwargs)
        if pde_for_sym is not None
        else None
    )
    self.basis_kind: Literal["monomial", "legendre", "recurrence"] = cast(
        Literal["monomial", "legendre", "recurrence"],
        resolve_basis_kind(
            self.config.basis,
            max_order=max_active_order,
            max_param_b=max_param_b,
            tol=self.config.tol,
            has_adaptive_orders=self._has_varying_orders,
            has_custom_pde=self._custom_pde_terms_phys is not None,
            pde=pde_for_sym,
            dim=self.dim,
            pde_kwargs=pde_sym_kwargs,
        ),
    )
    if self.basis_kind == "recurrence" and (
        self.dim not in (2, 3)
        or self.pde_symmetry is None
        or not self.pde_symmetry.has_recurrence
    ):
        reason = (
            self.pde_symmetry.reason
            if self.pde_symmetry is not None
            else (
                f"unsupported dim={self.dim} or "
                f"kernel={self.parsed_kernel.kind!r}"
            )
        )
        raise ValueError(
            f"basis='recurrence' requires a symmetric 2D/3D PDE: {reason}"
        )
    # Legendre/Recurrence Spherical-Bessel exponential M2L supports
    # Laplace/Yukawa/Biharmonic.  For Helmholtz Weyl or symbolically lifted
    # monomial_exp, honor explicit m2l_mode='monomial_exp' when basis='auto'
    # (keeping basis='monomial'), and route explicit basis='legendre'/
    # 'recurrence' to SVD.
    if (
        self.basis_kind in ("legendre", "recurrence")
        and self.m2l_mode == "monomial_exp"
        and (
            self.parsed_kernel.kind not in mono_supported_kinds
            or self._lifting_spec is not None
        )
    ):
        if (
            self.config.basis == "auto"
            and (
                self.config.m2l_mode == "monomial_exp"
                or (
                    self.config.m2l_mode == "auto"
                    and self.parsed_kernel.kind == "helmholtz"
                    and max_active_order < AUTO_LEGENDRE_ORDER_THRESHOLD
                    and max_param_b < AUTO_LEGENDRE_KB_THRESHOLD
                    and float(self.config.tol) >= 1e-10
                )
            )
            and not self._has_varying_orders
            and self._custom_pde_terms_phys is None
        ):
            self.basis_kind = "monomial"
        else:
            self.m2l_mode = "svd"
    is_opencl_gpu = (
        not self._use_native_c
        and cl is not None
        and self.queue is not None
        and bool(self.queue.device.type & cl.device_type.GPU)
    )
    gpu_local_mem = (
        int(getattr(self.queue.device, "local_mem_size", 0))
        if is_opencl_gpu
        else None
    )
    max_rsr_param_child = max(
        (
            abs(
                self.parsed_kernel.param_at_extent(
                    self._root_extent * (0.5**child_lv)
                )
            )
            for child_lv in range(3, self.nlevels)
        ),
        default=0.0,
    )
    self.m2m_mode: Literal["dense_wh", "rotate_shift_rotate"] = cast(
        Literal["dense_wh", "rotate_shift_rotate"],
        resolve_m2m_mode(
            self.config.m2m_mode,
            basis_kind=self.basis_kind,
            dim=self.dim,
            kernel_kind=self.parsed_kernel.kind,
            max_order=max_active_order,
            has_custom_pde=self._custom_pde_terms_phys is not None,
            device_kind="gpu" if is_opencl_gpu else "cpu",
            local_mem_size=gpu_local_mem,
            work_dtype=self.work_dtype,
            param_child=max_rsr_param_child,
        ),
    )
    self._use_so3_basis: bool = self.m2m_mode == "rotate_shift_rotate" or (
        self.basis_kind == "recurrence"
        and self.dim == 3
        and self._custom_pde_terms_phys is None
        and self.parsed_kernel.kind in RSR_SUPPORTED_KINDS
    )

    def _exact_mode_count(ord_p: int) -> int:
        po = self._effective_pde_order
        if po <= 0 or ord_p < po:
            return math.comb(ord_p + self.dim, self.dim)
        return math.comb(ord_p + self.dim, self.dim) - math.comb(
            ord_p - po + self.dim, self.dim
        )

    self._ref_basis: (
        TaylorBasisSpec | LegendreBasisSpec | SO3BasisSpec | RecurrenceBasisSpec
    ) = self.basis_for_level(ref_lev)
    expected_ref_modes = _exact_mode_count(self._order_by_level[ref_lev])
    if (
        self.basis_kind == "recurrence"
        and self._ref_basis.n_modes != expected_ref_modes
    ):
        if self.config.basis == "auto":
            self.basis_kind = "legendre"
            self._use_so3_basis = False
            self._ref_basis = self.basis_for_level(ref_lev)
        else:
            raise ValueError(
                f"Recurrence basis produced {self._ref_basis.n_modes} modes at "
                f"order={self._order_by_level[ref_lev]}, disagreeing with the "
                f"PDE-conforming mode count {expected_ref_modes}; "
                "use basis='legendre' or basis='auto'."
            )

    self._n_modes_by_level: tuple[int, ...] = tuple(
        _exact_mode_count(self._order_by_level[lv]) for lv in range(self.nlevels)
    )
    self.n_modes: int = self._ref_basis.n_modes

    # Shared static device tables for B_d orthant Walsh-Hadamard M2M/L2L
    wh_h = np.ascontiguousarray(walsh_hadamard(self.dim), dtype=self.work_dtype)
    self._wh_signs_host: np.ndarray = wh_h
    self._wh_signs_dev: Any = (
        cla.to_device(self.queue, wh_h) if cla is not None else None
    )
    par_xor = np.ascontiguousarray(
        np.bitwise_xor(
            self._ref_basis.parities[:, None], self._ref_basis.parities[None, :]
        ),
        dtype=np.int32,
    )
    self._par_xor_host: np.ndarray = par_xor
    self._par_xor_dev: Any = (
        cla.to_device(self.queue, par_xor) if cla is not None else None
    )
    self._user_source_ids_host: np.ndarray | None = None
    self._sorted_target_ids_host: np.ndarray | None = None

    # Caches
    self._mono_ops_cache: dict[tuple[Any, ...], MonomialLevelDeviceOps] = {}
    self._bessel_ops_cache: dict[tuple[Any, ...], BesselLevelDeviceOps] = {}
    self._svd_ops_cache: dict[tuple[Any, ...], SVDLevelDeviceOps] = {}
    self._all_list2_pairs: tuple[np.ndarray, np.ndarray] | None = None
    self._m2l_plans: dict[int, LevelM2LPlan] = {}
    self._hier_plans: dict[int, LevelHierarchyPlan] = {}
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
    self._leaf_mat_t_cache: dict[
        tuple[str, int], tuple[np.ndarray, np.ndarray]
    ] = {}
    self._list3_plan_cache: dict[int, List34LevelPlan] = {}
    self._list4_plan_cache: dict[
        tuple[int, int, int], List4DevicePlan | None
    ] = {}
    self._unequal_lists = UnequalLists(
        self, self.config.unequal_lists, backend=self.backend
    )
    self._nc_l3_inputs_cache: tuple[list[np.ndarray], list[Any]] | None = None
    self._nc_l3_inputs_built: bool = False
    self._nc_l4_inputs_cache: tuple[np.ndarray, np.ndarray] | None = None
    self._nc_l4_inputs_built: bool = False
    self._pde_accumulate_pot: Any = None
    self._driver_skip_empty_stage_alloc = False
    self._last_stage_zero = False

    # Pre-warm reference M2L operators at ref_lev for telemetry & fast first call
    ref_b = self._root_extent * (0.5**ref_lev)
    self._ref_mono_ops: MonomialLevelDeviceOps | None = None
    self._ref_bessel_ops: BesselLevelDeviceOps | None = None
    self._ref_svd_ops: SVDLevelDeviceOps | None = None
    if self.m2l_mode == "monomial_exp":
        if self.basis_kind in ("legendre", "recurrence"):
            self._ref_bessel_ops = upload_bessel_level_ops(
                self.queue,
                self.order,
                self.parsed_kernel.kind,
                ref_b,
                self.parsed_kernel.param,
                self.config.tol,
                self.work_dtype,
                self._bessel_ops_cache,
                dim=self.dim,
                use_so3=self._use_so3_basis,
                use_recurrence=(
                    self.basis_kind == "recurrence" and not self._use_so3_basis
                ),
            )
        else:
            mono_kind = (
                self._lifting_spec.base_kind
                if self._lifting_spec is not None
                else self.parsed_kernel.kind
            )
            mono_kap = (
                self._lifting_spec.kappa
                if self._lifting_spec is not None
                else self.parsed_kernel.param
            )
            mono_tol = (
                float(self.config.tol) * self._lifting_spec.effective_tol_factor
                if self._lifting_spec is not None
                else float(self.config.tol)
            )
            self._ref_mono_ops = upload_monomial_level_ops(
                self.queue,
                self.order,
                mono_kind,
                ref_b,
                mono_kap,
                mono_tol,
                self.work_dtype,
                self._mono_ops_cache,
                dim=self.dim,
                lifting_spec=self._lifting_spec,
            )
    else:
        self._ref_svd_ops = upload_svd_level_ops(
            self.queue,
            self.order,
            self.parsed_kernel,
            ref_b,
            self.config.tol,
            self.work_dtype,
            self._svd_ops_cache,
            basis_kind=self.basis_kind,
            pde_terms_phys=self._custom_pde_terms_key,
            use_so3=self._use_so3_basis,
        )

    # Optional List 1 near-field table & Wave-9d PDE-conforming leaf engine
    self._has_near_field = near_field_table is not None
    self._pde_conforming_engine: TaylorM2LPDEConformingEngine | None = None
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
            TaylorM2LPDEConformingEngine,
            backend_label="TaylorM2L",
            was_auto=(pde_arg == "auto"),
        )
    else:
        self._init_list4_upsampling(self.config.list4_upsampling, self.dim)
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
    d = self.dim
    q = self.quad_order
    n_q = q**d
    if lev not in self._leaf_gidx_cache:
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
        strides = np.array(
            [q ** (d - 1 - ax) for ax in range(d)], dtype=np.int64
        )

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
                for ax in range(d)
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
        xi_1d, _ = leggauss(q)
        xi_u = 0.5 * xi_1d
        grid = np.stack(
            [g.ravel() for g in np.meshgrid(*([xi_u] * d), indexing="ij")],
            axis=0,
        )
        bas_tgt = self.basis_for_level(lev)
        bas_src = self.source_basis_for_level(lev)
        b_tgt = eval_taylor_basis(
            bas_tgt, *(grid[ax] for ax in range(d))
        )  # (n_q, n_modes)
        b_src = (
            b_tgt
            if bas_src is bas_tgt
            else eval_taylor_basis(bas_src, *(grid[ax] for ax in range(d)))
        )
        p2m_h = np.ascontiguousarray(b_src, dtype=self.work_dtype)
        l2p_h = np.ascontiguousarray(b_tgt.T, dtype=self.work_dtype)
        self._p2m_mat_host_cache[lev] = p2m_h
        self._l2p_mat_host_cache[lev] = l2p_h
        self._p2m_mat_cache[lev] = cla.to_device(self.queue, p2m_h)
        self._l2p_mat_cache[lev] = cla.to_device(self.queue, l2p_h)

    gidx_dev, dst_dev, _ = self._leaf_gidx_cache[lev]
    return gidx_dev, dst_dev, self._p2m_mat_cache[lev], self._l2p_mat_cache[lev]


def _get_hierarchy_plan_impl(self, parent_level: int) -> LevelHierarchyPlan | None:
    """Build or retrieve cached :math:`2^d` orthant-butterfly M2M/L2L plan."""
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
    d = self.dim
    n_orth = self.n_orth
    child_boxes = np.arange(c_start, c_stop, dtype=np.int32)
    child_parents = self.geometry.parent_box_ids[child_boxes]
    child_coords = self.geometry.box_coords[child_boxes]
    child_octs = np.zeros(int(child_boxes.size), dtype=np.int32)
    for ax in range(d):
        child_octs |= (1 - (child_coords[:, ax] & 1)) << ax

    uniq_parents, inv_p = np.unique(child_parents, return_inverse=True)
    n_par = int(uniq_parents.size)
    if n_par == 0:
        return None

    c_ids = np.zeros((n_par, n_orth), dtype=np.int32)
    c_val = np.zeros((n_par, n_orth), dtype=self.work_dtype)
    c_local = (child_boxes - c_start).astype(np.int32)
    c_ids[inv_p, child_octs] = c_local
    c_val[inv_p, child_octs] = self.work_dtype.type(1.0)
    p_local = (uniq_parents - p_start).astype(np.int32)

    b_child = self._root_extent * (0.5**child_level)
    p_par = self.order_for_level(parent_level)
    p_ch = self.order_for_level(child_level)
    bas_par = self.basis_for_level(parent_level)
    bas_ch = self.basis_for_level(child_level)
    src_bas_par = self.source_basis_for_level(parent_level)
    src_bas_ch = self.source_basis_for_level(child_level)
    n_ch_m = bas_ch.n_modes
    use_general_m2m = (
        isinstance(bas_par, (LegendreBasisSpec, RecurrenceBasisSpec))
        and isinstance(bas_ch, (LegendreBasisSpec, RecurrenceBasisSpec))
        and (
            not bas_par.has_full_orthant_parity
            or not bas_ch.has_full_orthant_parity
            or self._custom_pde_terms_adj_phys is not None
        )
    )
    t_m2m_by_oct_h: np.ndarray | None = None
    t_l2l_by_oct_h: np.ndarray | None = None
    oct_p_locs: tuple[np.ndarray, ...] | None = None
    oct_c_locs: tuple[np.ndarray, ...] | None = None
    if self.m2m_mode == "rotate_shift_rotate":
        rsr_ops = build_rsr_m2m_operators(
            p_par,
            order_child=p_ch,
            kind=self.parsed_kernel.kind,
            param_child=self.parsed_kernel.param_at_extent(b_child),
        )
        dummy_f = cla.to_device(
            self.queue, np.zeros((1, 1), dtype=self.work_dtype)
        )
        dummy_l = cla.to_device(
            self.queue, np.zeros((n_orth, 1, 1), dtype=self.work_dtype)
        )
        dummy_r = cla.to_device(
            self.queue, np.zeros((n_orth, 1, 1), dtype=np.int32)
        )
        hplan = LevelHierarchyPlan(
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
            t_m2m_dev=dummy_f,
            t_l2l_val_dev=dummy_l,
            t_l2l_row_dev=dummy_r,
            par_xor_dev=None,
            use_rsr_m2m=True,
            rsr_ops=rsr_ops,
        )
        self._hier_plans[parent_level] = hplan
        return hplan
    if use_general_m2m:
        if isinstance(bas_par, RecurrenceBasisSpec) and isinstance(
            bas_ch, RecurrenceBasisSpec
        ):
            assert isinstance(src_bas_par, RecurrenceBasisSpec) and isinstance(
                src_bas_ch, RecurrenceBasisSpec
            )
            t_m2m_by_oct_h = np.ascontiguousarray(
                build_recurrence_all_orthant_m2m(src_bas_par, src_bas_ch),
                dtype=self.work_dtype,
            )
            if self._custom_pde_terms_adj_phys is not None:
                t_l2l_by_oct_h = np.ascontiguousarray(
                    build_recurrence_all_orthant_m2m(bas_par, bas_ch),
                    dtype=self.work_dtype,
                )
        else:
            assert isinstance(bas_par, LegendreBasisSpec) and isinstance(
                bas_ch, LegendreBasisSpec
            )
            assert isinstance(src_bas_par, LegendreBasisSpec) and isinstance(
                src_bas_ch, LegendreBasisSpec
            )
            t_m2m_by_oct_h = np.ascontiguousarray(
                build_legendre_all_orthant_m2m(src_bas_par, src_bas_ch),
                dtype=self.work_dtype,
            )
            if self._custom_pde_terms_adj_phys is not None:
                t_l2l_by_oct_h = np.ascontiguousarray(
                    build_legendre_all_orthant_m2m(bas_par, bas_ch),
                    dtype=self.work_dtype,
                )
        t_m2m_h = t_m2m_by_oct_h[0]
        p_locs_list: list[np.ndarray] = []
        c_locs_list: list[np.ndarray] = []
        for oct_id in range(n_orth):
            mask = child_octs == oct_id
            p_locs_list.append(
                np.ascontiguousarray(p_local[inv_p[mask]], dtype=np.int32)
            )
            c_locs_list.append(
                np.ascontiguousarray(c_local[mask], dtype=np.int32)
            )
        oct_p_locs = tuple(p_locs_list)
        oct_c_locs = tuple(c_locs_list)
    elif self._use_so3_basis:
        rsr_dense_ops = build_rsr_m2m_operators(
            p_par,
            order_child=p_ch,
            kind=self.parsed_kernel.kind,
            param_child=self.parsed_kernel.param_at_extent(b_child),
        )
        t_m2m_h = build_rsr_dense_octant_m2m(rsr_dense_ops)
    elif self.basis_kind == "recurrence":
        assert isinstance(bas_par, RecurrenceBasisSpec) and isinstance(
            bas_ch, RecurrenceBasisSpec
        )
        t_m2m_h = build_recurrence_octant_m2m(bas_par, bas_ch)
    elif self.basis_kind == "legendre":
        t_m2m_h = build_legendre_octant_m2m(
            p_par,
            order_child=p_ch,
            pde_order=self.parsed_kernel.pde_order,
            sigma_child=self.parsed_kernel.sigma_at_extent(b_child),
            pde_terms_phys=self._custom_pde_terms_phys,
            box_extent_child=b_child,
            dim=d,
        )
    else:
        t_m2m_h = build_taylor_octant_m2m(
            p_par,
            pde_order=self.parsed_kernel.pde_order,
            sigma_child=self.parsed_kernel.sigma_at_extent(b_child),
            dim=d,
        )
    t_m2m_dev = cla.to_device(
        self.queue, np.ascontiguousarray(t_m2m_h.T, dtype=self.work_dtype)
    )
    pars_par = bas_par.parities
    pars_ch = bas_ch.parities
    par_groups = [
        np.flatnonzero(pars_par == kp).astype(np.int32) for kp in range(n_orth)
    ]
    k_par_max = max((int(g.size) for g in par_groups), default=1)
    k_par_max = max(1, k_par_max)
    t_l2l_val_h = np.zeros((n_orth, k_par_max, n_ch_m), dtype=self.work_dtype)
    t_l2l_row_h = np.zeros((n_orth, k_par_max, n_ch_m), dtype=np.int32)
    for mu in range(n_ch_m):
        p_mu = int(pars_ch[mu])
        for k in range(n_orth):
            rows = par_groups[k ^ p_mu]
            nr = int(rows.size)
            if nr > 0:
                t_l2l_val_h[k, :nr, mu] = t_m2m_h[rows, mu].astype(
                    self.work_dtype, copy=False
                )
                t_l2l_row_h[k, :nr, mu] = rows

    par_xor_lv_dev: pyopencl.array.Array | None = None
    if self._has_varying_orders or p_par != p_ch:
        par_xor_lv = np.ascontiguousarray(
            np.bitwise_xor(pars_ch[:, None], pars_par[None, :]), dtype=np.int32
        )
        par_xor_lv_dev = cla.to_device(self.queue, par_xor_lv)

    hplan = LevelHierarchyPlan(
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
        t_l2l_val_dev=cla.to_device(
            self.queue, np.ascontiguousarray(t_l2l_val_h)
        ),
        t_l2l_row_dev=cla.to_device(
            self.queue, np.ascontiguousarray(t_l2l_row_h)
        ),
        par_xor_dev=par_xor_lv_dev,
        use_general_m2m=use_general_m2m,
        t_m2m_by_oct_host=t_m2m_by_oct_h,
        t_l2l_by_oct_host=t_l2l_by_oct_h,
        oct_parent_locs_host=oct_p_locs,
        oct_child_locs_host=oct_c_locs,
    )
    self._hier_plans[parent_level] = hplan
    return hplan


def _get_m2l_level_plan_impl(self, level: int) -> LevelM2LPlan:
    """Build or retrieve cached :math:`2d`-cone M2L plan for *level*."""
    plan_lv = self._m2l_plans.get(level)
    if plan_lv is not None:
        return plan_lv
    b_l = self._root_extent * (0.5**level)
    ord_lv = self.order_for_level(level)
    mono_ops: MonomialLevelDeviceOps | None = None
    bessel_ops: BesselLevelDeviceOps | None = None
    svd_ops: SVDLevelDeviceOps | None = None
    if self.m2l_mode == "monomial_exp":
        if self.basis_kind in ("legendre", "recurrence"):
            bessel_ops = upload_bessel_level_ops(
                self.queue,
                ord_lv,
                self.parsed_kernel.kind,
                b_l,
                self.parsed_kernel.param,
                self.config.tol,
                self.work_dtype,
                self._bessel_ops_cache,
                dim=self.dim,
                use_so3=self._use_so3_basis,
                use_recurrence=(
                    self.basis_kind == "recurrence" and not self._use_so3_basis
                ),
            )
        else:
            mono_kind = (
                self._lifting_spec.base_kind
                if self._lifting_spec is not None
                else self.parsed_kernel.kind
            )
            mono_kap = (
                self._lifting_spec.kappa
                if self._lifting_spec is not None
                else self.parsed_kernel.param
            )
            mono_tol = (
                float(self.config.tol) * self._lifting_spec.effective_tol_factor
                if self._lifting_spec is not None
                else float(self.config.tol)
            )
            mono_ops = upload_monomial_level_ops(
                self.queue,
                ord_lv,
                mono_kind,
                b_l,
                mono_kap,
                mono_tol,
                self.work_dtype,
                self._mono_ops_cache,
                dim=self.dim,
                lifting_spec=self._lifting_spec,
            )
    else:
        svd_ops = upload_svd_level_ops(
            self.queue,
            ord_lv,
            self.parsed_kernel,
            b_l,
            self.config.tol,
            self.work_dtype,
            self._svd_ops_cache,
            basis_kind=self.basis_kind,
            pde_terms_phys=self._custom_pde_terms_key,
            use_so3=self._use_so3_basis,
        )

    lstarts_totp = self.traversal._structural_host[
        "level_start_target_or_target_parent_box_nrs"
    ]
    totp_all = self.traversal._structural_host["target_or_target_parent_boxes"]
    totp_lev = totp_all[int(lstarts_totp[level]) : int(lstarts_totp[level + 1])]
    if self._all_list2_pairs is None:
        self._all_list2_pairs = (
            self.native_plan.traversal_plan.query_list2_pairs(queue=None)
        )
    need_mono_const = (
        mono_ops is not None and abs(mono_ops.ops.monopole_const) > 0.0
    ) or (bessel_ops is not None and abs(bessel_ops.ops.monopole_const) > 0.0)
    plan_lv = build_level_m2l_plan(
        self.queue,
        level,
        self.geometry,
        self.native_plan.traversal_plan,
        self._level_start_box_nrs,
        totp_lev,
        monomial_ops=mono_ops,
        bessel_ops=bessel_ops,
        svd_ops=svd_ops,
        work_dtype=self.work_dtype,
        use_merge_shift=bool(self.config.use_merge_shift),
        need_all_cousins_csr=need_mono_const,
        all_list2_pairs=self._all_list2_pairs,
    )
    self._m2l_plans[level] = plan_lv
    return plan_lv
