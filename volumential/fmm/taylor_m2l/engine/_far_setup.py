# SPDX-License-Identifier: MIT
"""Initialization and hierarchy/M2L/leaf-gather planning for TaylorM2L."""

from __future__ import annotations

import math
from dataclasses import replace as dataclass_replace
from typing import TYPE_CHECKING, Any, cast

import numpy as np
from numpy.polynomial.legendre import leggauss

from volumential._runtime.device import _resolve_queue
from volumential._runtime.native_c_backend import SolverCalls
from volumential._runtime.precision import (
    DEFAULT_PRECISION_POLICY,
    auto_precision_tol_for_quad_order,
    check_geometry_fp32_safe,
    device_has_native_fp16,
    device_supports_fp16,
    resolve_precision,
)
from volumential.fmm.native_driver import (
    NativeFMMPlan,
    NativeTraversalAdapter,
    build_native_fmm_plan,
)
from volumential.fmm.pde_conforming.config import PDEConformingConfig
from volumential.fmm.pde_recurrence import detect_pde_symmetry
from volumential.fmm.taylor_m2l import (
    basis as _tb,
    legendre_basis as _lb,
    plans as _pl,
    recurrence_basis as _rb,
    rsr_m2m as _rsr,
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
from volumential.fmm.taylor_m2l.operators import select_taylor_m2l_order
from volumential.fmm.unequal_lists import UnequalLists


if TYPE_CHECKING:
    import pyopencl as cl


_EMPTY_DICTS = (
    "source_extra_kwargs", "_mono_ops_cache", "_bessel_ops_cache",
    "_svd_ops_cache", "_m2l_plans", "_hier_plans", "_leaf_gidx_cache",
    "_leaf_gidx_host_cache", "_p2m_mat_cache", "_p2m_mat_host_cache",
    "_l2p_mat_cache", "_l2p_mat_host_cache", "_leaf_mat_t_cache",
    "_list3_plan_cache", "_list4_plan_cache",
)


def _resolve_engine_precision_tier(
    self: Any, *, dim: int, near_field_table: Any,
    dtype_for_report: np.dtype[Any], is_complex: bool,
    supports_fp16_e2e: bool, tol_scale: float = 1.0,
) -> None:
    """Resolve precision tier, ``_use_fp16_e2e``, and ``work_dtype``."""
    pol = (
        DEFAULT_PRECISION_POLICY if self.config.precision_policy is None
        else self.config.precision_policy
    )
    req_tol, is_auto = float(self.config.tol), self.config.precision == "auto"
    eff_tol, tightened = (req_tol * tol_scale if is_auto else req_tol), False
    if is_auto:
        q_tol = auto_precision_tol_for_quad_order(
            eff_tol, quad_order=self.quad_order, dim=dim,
            pde_conforming=(
                near_field_table is not None
                and self.config.pde_conforming is not False
            ),
            fp64_max_tol=pol.fp64_max_tol, fp32_max_tol=pol.fp32_max_tol,
        )
        if q_tol < eff_tol:
            eff_tol, tightened = q_tol, True

    dev = getattr(self.queue, "device", None)
    dev_fp16 = (
        device_has_native_fp16(dev, backend=self.backend) if is_auto
        else device_supports_fp16(dev)
    )
    rep = resolve_precision(
        self.config.precision, eps=eff_tol,
        has_fp16=supports_fp16_e2e and dev_fp16,
        dtype=dtype_for_report, is_complex=is_complex, policy=pol,
    )
    if tightened and rep.resolved in ("fp64", "fp32"):
        rsn = (
            "high_order_fp32_conditioning" if rep.resolved == "fp64"
            else "high_order_fp16_conditioning"
        )
        rep = dataclass_replace(rep, eps=req_tol, fallback_reason=rsn)

    if rep.resolved in ("fp32", "fp16", "mixed"):
        lb = getattr(self.geometry, "_leaf_level_bounds", None)
        if lb is not None:
            min_ll, max_ll = lb
        else:
            lids = getattr(self.geometry, "leaf_box_ids", None)
            blevs = getattr(self.geometry, "box_levels", None)
            if lids is not None and blevs is not None and len(lids) > 0:
                la = np.asarray(blevs)[np.asarray(lids)]
                min_ll, max_ll = int(la.min()), int(la.max())
            else:
                min_ll, max_ll = 0, 0
        gchk = check_geometry_fp32_safe(
            self._root_extent, dim=dim, min_level=min_ll, max_level=max_ll,
            policy=pol,
        )
        if not gchk.fp32_safe:
            if not pol.allow_fallback:
                raise OverflowError(
                    f"Domain geometry scale ({gchk.reason}; "
                    f"root_extent={self._root_extent:.3e}, "
                    f"levels=[{min_ll}, {max_ll}]) cannot be represented safely "
                    f"in {rep.resolved}; use precision='fp64' or allow_fallback"
                )
            rep = dataclass_replace(
                resolve_precision(
                    "fp64", eps=req_tol, dtype=dtype_for_report,
                    is_complex=is_complex, policy=pol,
                ),
                requested=rep.requested, source="fallback_dynamic_range",
                dynamic_range_safety_margin=gchk.safety_margin,
                fallback_reason=gchk.reason or "geometry_scale_overflow",
            )

    self.precision_report = rep
    self._use_fp16_e2e = supports_fp16_e2e and rep.resolved == "fp16"
    if rep.resolved == "fp64":
        self.precision_mode, self.work_dtype = "fp64", np.dtype(np.float64)
    else:
        self.precision_mode = (
            "fp16_mixed" if self._use_fp16_e2e
            else ("mixed" if rep.resolved == "mixed" else "fp32")
        )
        self.work_dtype = np.dtype(np.float32)


def _init_engine_nearfield_and_pde(
    self: Any, *, near_field_table: Any, list1_extra_kwargs: dict | None,
    pde_engine_cls: type[Any], backend_label: str, dim: int,
) -> None:
    """Initialize List-1 near-field table and optional PDE-conforming engine."""
    self._has_near_field = near_field_table is not None
    self._pde_conforming_engine = None
    self._pde_conforming_arg = self.config.pde_conforming
    self._pde_conforming_auto = self.config.pde_conforming == "auto"
    self._pde_defer_list1_decode = False
    self._pde_driver_pass_active = False
    self._pde_canonical_src_weights = False
    if not self._has_near_field:
        self._init_list4_upsampling(self.config.list4_upsampling, dim)
        self._init_nearfield_caches(list1_extra_kwargs)
        return

    self._init_nearfield_and_list4(
        near_field_table=near_field_table, tree=self.tree, traversal=self.traversal,
        queue=self.queue, source_extra_kwargs=None,
        kernel_extra_kwargs=self.kernel_extra_kwargs,
        list1_extra_kwargs=list1_extra_kwargs,
        list4_upsampling=self.config.list4_upsampling, assemble_mixed_screened=False,
    )
    pa = self.config.pde_conforming
    if pa == "auto" or pa is True:
        pcfg: Any = PDEConformingConfig(
            precision=self.precision_mode, precision_tol=self.config.tol,
            precision_policy=self.config.precision_policy,
            transform=self.config.transform,
            traversal_mode=cast(Any, self.config.traversal_mode),
            orbit_resident_tables="auto", backend=self.backend,
        )
    elif isinstance(pa, dict):
        m = {
            "precision": self.precision_mode, "transform": self.config.transform,
            "traversal_mode": self.config.traversal_mode, "backend": self.backend,
            **pa,
        }
        if "precision" not in pa or pa["precision"] == "auto":
            m.setdefault("precision_tol", self.config.tol)
        pcfg = PDEConformingConfig(**m)
    elif isinstance(pa, PDEConformingConfig):
        pcfg = (
            dataclass_replace(pa, backend="loopty-c")
            if self._use_native_c and pa.effective_backend != "loopty-c" else pa
        )
    else:
        pcfg = pa
    self._init_pde_conforming(
        pcfg, pde_engine_cls, backend_label=backend_label, was_auto=(pa == "auto")
    )


def _gl_box_gidx_host(
    self: Any, box_ids_host: np.ndarray, *, dim: int, is_source: bool,
    lev_ext: float | None = None,
) -> np.ndarray:
    """Build canonical ``(n_boxes, q^d)`` GL gather/scatter index table."""
    q, n_q = self.quad_order, self.quad_order**dim
    st_arr = (
        self.tree.box_source_starts if is_source else self.tree.box_target_starts
    )
    b_st = np.asarray(to_host(self.queue, st_arr), dtype=np.int64)
    b_ctr = np.asarray(to_host(self.queue, self.tree.box_centers), dtype=np.float64)
    pts_a = self.tree.sources if is_source else self.tree.targets
    pts = np.asarray([to_host(self.queue, c) for c in pts_a], dtype=np.float64)
    levs = None if lev_ext is not None else self.geometry.box_levels
    xi_u = 0.5 * leggauss(q)[0]
    strides = np.array([q ** (dim - 1 - ax) for ax in range(dim)], dtype=np.int64)

    gidx = np.empty((int(box_ids_host.size), n_q), dtype=np.int32)
    for i_b, bid in enumerate(box_ids_host.tolist()):
        s0 = int(b_st[bid])
        if lev_ext is not None:
            ext = lev_ext
        else:
            assert levs is not None
            ext = self._root_extent * (0.5 ** int(levs[bid]))
        rel = (pts[:, s0 : s0 + n_q] - b_ctr[:, bid : bid + 1]) / ext
        cpos = sum(
            np.argmin(np.abs(rel[ax, :, None] - xi_u[None, :]), axis=1) * strides[ax]
            for ax in range(dim)
        )
        inv = np.empty(n_q, dtype=np.int32)
        inv[cpos] = np.arange(s0, s0 + n_q, dtype=np.int32)
        gidx[i_b] = inv
    return np.ascontiguousarray(gidx)


def _build_leaf_box_gidx_host(
    self: Any, lev: int, lev_boxes_host: np.ndarray, dim: int
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Build canonical GL-ordered ``(gidx, dst_ids, boxes)`` host arrays."""
    gidx = _gl_box_gidx_host(
        self, lev_boxes_host, dim=dim, is_source=True,
        lev_ext=self._root_extent * (0.5**lev),
    )
    dst = (lev_boxes_host - int(self._level_start_box_nrs[lev])).astype(np.int32)
    return (
        gidx, np.ascontiguousarray(dst),
        np.ascontiguousarray(lev_boxes_host, dtype=np.int32),
    )


def _pack_wh_l2l_tables(
    t_m2m_h: np.ndarray, pars_par: np.ndarray, pars_ch: np.ndarray,
    n_orth: int, work_dtype: np.dtype[Any],
) -> tuple[np.ndarray, np.ndarray]:
    """Pack Walsh--Hadamard L2L parity-sector value and row-index tables."""
    n_ch = int(pars_ch.size)
    pg = [np.flatnonzero(pars_par == kp).astype(np.int32) for kp in range(n_orth)]
    kmax = max(1, max((int(g.size) for g in pg), default=1))
    val = np.zeros((n_orth, kmax, n_ch), dtype=work_dtype)
    row = np.zeros((n_orth, kmax, n_ch), dtype=np.int32)
    for mu in range(n_ch):
        pm = int(pars_ch[mu])
        for k in range(n_orth):
            rows = pg[k ^ pm]
            if (nr := int(rows.size)) > 0:
                val[k, :nr, mu] = t_m2m_h[rows, mu].astype(work_dtype, copy=False)
                row[k, :nr, mu] = rows
    return np.ascontiguousarray(val), np.ascontiguousarray(row)


def _upload_m2l_ops_for_extent(
    self: Any, ord_lv: int, b_l: float
) -> tuple[
    _pl.MonomialLevelDeviceOps | None,
    _pl.BesselLevelDeviceOps | None,
    _pl.SVDLevelDeviceOps | None,
]:
    """Upload or fetch cached monomial, Bessel, or SVD ops for ``(ord_lv, b_l)``."""
    pk = self.parsed_kernel
    if self.m2l_mode == "monomial_exp":
        if self.basis_kind in ("legendre", "recurrence"):
            return (
                None,
                _pl.upload_bessel_level_ops(
                    self.queue, ord_lv, pk.kind, b_l, pk.param, self.config.tol,
                    self.work_dtype, self._bessel_ops_cache, dim=self.dim,
                    use_so3=self._use_so3_basis,
                    use_recurrence=(
                        self.basis_kind == "recurrence" and not self._use_so3_basis
                    ),
                ),
                None,
            )
        ls = self._lifting_spec
        mk = ls.base_kind if ls is not None else pk.kind
        mp = ls.kappa if ls is not None else pk.param
        mt = float(self.config.tol) * (ls.effective_tol_factor if ls else 1.0)
        return (
            _pl.upload_monomial_level_ops(
                self.queue, ord_lv, mk, b_l, mp, mt, self.work_dtype,
                self._mono_ops_cache, dim=self.dim, lifting_spec=ls,
            ),
            None, None,
        )
    return (
        None, None,
        _pl.upload_svd_level_ops(
            self.queue, ord_lv, pk, b_l, self.config.tol, self.work_dtype,
            self._svd_ops_cache, basis_kind=self.basis_kind,
            pde_terms_phys=self._custom_pde_terms_key, use_so3=self._use_so3_basis,
        ),
    )


def _init_far_field_engine_impl(
    self: Any, queue: cl.CommandQueue,
    tree_or_plan: NativeFMMPlan | NativeTraversalAdapter | Any, *, quad_order: int,
    near_field_table: Any = None, config: TaylorM2LConfig | None = None,
    dtype: Any = np.float64, kernel: Any = None,
    kernel_extra_kwargs: dict | None = None, list1_extra_kwargs: dict | None = None,
) -> None:
    """Initialize the Wave-11 Cartesian Taylor 6-cone FMM engine on *queue*."""
    self.queue = _resolve_queue(queue, tree_or_plan, None)
    self.config = TaylorM2LConfig() if config is None else config
    self.backend = self.config.effective_backend
    self._use_native_c = self.backend == "loopty-c"
    self.quad_order, self.potential_kind = int(quad_order), 1
    if self.queue is not None:
        cl, cla = _require_pyopencl()
        import pyopencl.tools as cl_tools

        self._mem_pool = cl_tools.MemoryPool(cl_tools.ImmediateAllocator(self.queue))
    else:
        cl = cla = self._mem_pool = None
    self._solver_calls = SolverCalls(enabled=self._use_native_c)
    self._nc_scratch = self._solver_calls.scratch

    self.native_plan = (
        tree_or_plan if isinstance(tree_or_plan, NativeFMMPlan)
        else build_native_fmm_plan(
            tree_or_plan, traversal_mode=cast(Any, self.config.traversal_mode),
            queue=self.queue, transform=self.config.transform,
        )
    )
    self.traversal = self.native_plan.traversal
    self.tree, self.geometry = self.traversal.tree, self.native_plan.geometry
    self.dim = int(self.geometry.dim)
    if self.dim not in (1, 2, 3):
        raise ValueError(
            f"TaylorM2LFarFieldEngine supports dim in (1, 2, 3), got dim={self.dim}"
        )
    self.n_orth = 1 << self.dim
    if not getattr(self.tree, "sources_are_targets", False):
        raise ValueError(
            "TaylorM2LFarFieldEngine requires tree.sources_are_targets=True"
        )
    self.nlevels = int(self.traversal.nlevels)
    self.nboxes = int(self.geometry.n_boxes)
    self._level_start_box_nrs = np.asarray(
        to_host(self.queue, self.tree.level_start_box_nrs), dtype=np.int64
    )
    self._root_extent = float(self.tree.root_extent)

    pk = _tb.parse_taylor_kernel(
        kernel=kernel, kernel_type=self.config.kernel_type, kappa=self.config.kappa,
        helmholtz_k=self.config.helmholtz_k,
        kernel_extra_kwargs=kernel_extra_kwargs, dim=self.dim,
    )
    self.parsed_kernel, self.kernel = pk, pk.kernel
    self.kernel_extra_kwargs = dict(pk.kernel_extra_kwargs)
    self.is_complex = pk.is_complex
    self.dtype = np.dtype(
        np.complex128 if (self.is_complex and np.dtype(dtype).kind != "c") else dtype
    )
    small_dt = (
        (self.dtype.itemsize <= 8 and self.is_complex)
        or (not self.is_complex and self.dtype.itemsize <= 4)
    )
    self.real_dtype = np.dtype(np.float32 if small_dt else np.float64)
    self.tree_indep = _TaylorTreeIndepProxy([self.kernel])

    from volumential.fmm.taylor_m2l._lifting import resolve_lifting_spec

    self._lifting_spec = resolve_lifting_spec(pk)
    self._custom_pde_terms_phys = self._custom_pde_terms_adj_phys = None
    self._custom_pde_terms_key = None
    if self.config.pde_terms is not None:
        self._custom_pde_terms_phys = _lb.normalize_pde_terms(
            self.config.pde_terms, dim=self.dim, box_extent=1.0
        )
    elif self.config.pde_expr is not None:
        self._custom_pde_terms_phys = _lb.parse_symbolic_pde(
            self.config.pde_expr, self.config.pde_diff_vars,
            box_extent=1.0, params=self.config.pde_params,
        )
        if self._custom_pde_terms_phys and (
            pdim := len(next(iter(self._custom_pde_terms_phys)))
        ) != self.dim:
            raise ValueError(
                f"pde_expr dimension {pdim} does not match tree dim={self.dim}"
            )
    if self._custom_pde_terms_phys is not None:
        if any(
            abs(complex(c).imag) > 0.0 for c in self._custom_pde_terms_phys.values()
        ):
            raise NotImplementedError(
                "Complex-coefficient custom pde_terms/pde_expr are not yet "
                "supported by TaylorM2LFarFieldEngine real P2M/L2P kernels."
            )
        self._custom_pde_terms_key = _lb._quantize_pde_terms(
            self._custom_pde_terms_phys, self.dim
        )
        if not _lb.is_self_adjoint_pde(self._custom_pde_terms_phys):
            self._custom_pde_terms_adj_phys = _lb.adjoint_pde_terms(
                self._custom_pde_terms_phys
            )
    self._effective_pde_order = (
        _lb.pde_order_from_terms(self._custom_pde_terms_phys)
        if self._custom_pde_terms_phys is not None else pk.pde_order
    )

    ref_lev = min(2, max(0, self.nlevels - 1))
    max_pb = pk.param_at_extent(self._root_extent * (0.5**ref_lev))
    from volumential.fmm.taylor_m2l._helmholtz_exp import (
        HELMHOLTZ_MONOMIAL_EXP_MAX_KB,
        helmholtz_supports_monomial_exp,
    )

    mono_kinds = {
        1: ("yukawa",), 2: ("laplace", "yukawa"),
        3: ("laplace", "yukawa", "biharmonic"),
    }[self.dim]
    helm_ok = pk.kind == "helmholtz" and helmholtz_supports_monomial_exp(
        self.dim, max_pb
    )
    supp_mono = self._custom_pde_terms_phys is None and (
        pk.kind in mono_kinds or self._lifting_spec is not None or helm_ok
    )
    if self.config.m2l_mode == "auto":
        self.m2l_mode = "monomial_exp" if supp_mono else "svd"
    elif self.config.m2l_mode == "monomial_exp" and not supp_mono:
        if (
            self._custom_pde_terms_phys is None
            and pk.kind == "helmholtz" and self.dim in (2, 3)
        ):
            raise ValueError(
                f"m2l_mode='monomial_exp' for {self.dim}D Helmholtz supports "
                f"kb <= {HELMHOLTZ_MONOMIAL_EXP_MAX_KB:g}, got kb={max_pb:.3g}; "
                "use m2l_mode='svd' or 'auto'"
            )
        raise ValueError(
            f"m2l_mode='monomial_exp' in {self.dim}D supports {mono_kinds}, "
            "lifted kernels, and 2D/3D Helmholtz for "
            f"kb <= {HELMHOLTZ_MONOMIAL_EXP_MAX_KB:g}; "
            f"use m2l_mode='svd' or 'auto' for {pk.kind!r}"
        )
    else:
        self.m2l_mode = self.config.m2l_mode

    ls = self._lifting_spec
    is_bih3 = self.dim == 3 and (
        pk.kind == "biharmonic" or (ls is not None and ls.base_kind == "biharmonic")
    )
    supp_fp16 = (
        not self.is_complex and self.m2l_mode == "monomial_exp"
        and ls is None and not (self.dim == 3 and pk.kind == "biharmonic")
    )
    _resolve_engine_precision_tier(
        self, dim=self.dim, near_field_table=near_field_table,
        dtype_for_report=self.real_dtype, is_complex=self.is_complex,
        supports_fp16_e2e=supp_fp16,
        tol_scale=1e-2 if (self.m2l_mode == "monomial_exp" and is_bih3) else 1.0,
    )

    if self.config.order is None:
        b_ord = select_taylor_m2l_order(
            self.config.tol, kind=pk.kind, param_b=max_pb, dim=self.dim
        )
        if ls is not None and ls.deriv_order > 0:
            do = ls.deriv_order
            b3 = 2 if do == 1 else (6 if ls.base_kind == "laplace" else 4)
            b_ord = min(24, b_ord + (b3 if self.dim == 3 else min(3, do)))
    else:
        b_ord = int(self.config.order)

    obl = self.config.order_by_level
    if obl == "auto":
        self._order_by_level = _lb.select_adaptive_orders_by_level(
            self.nlevels, self._root_extent, tol=self.config.tol,
            kind=pk.kind, param=pk.param, dim=self.dim,
        )
    elif isinstance(obl, dict):
        self._order_by_level = tuple(
            int(obl.get(lv, b_ord)) for lv in range(self.nlevels)
        )
    elif obl is not None:
        seq = tuple(int(x) for x in obl)
        if len(seq) != self.nlevels:
            raise ValueError(
                f"order_by_level length {len(seq)} != nlevels={self.nlevels}"
            )
        self._order_by_level = seq
    else:
        self._order_by_level = (b_ord,) * self.nlevels

    self._has_varying_orders = len(set(self._order_by_level)) > 1
    self.order = self._order_by_level[ref_lev]
    max_ord = max(self._order_by_level[min(2, self.nlevels - 1) :])
    if self.config.basis == "monomial":
        if self._has_varying_orders:
            raise ValueError(
                "varying order_by_level requires basis='legendre' or basis='auto'"
            )
        if self._custom_pde_terms_phys is not None:
            raise ValueError(
                "custom pde_terms/pde_expr requires basis='legendre' or basis='auto'"
            )

    sym_map: dict[str, tuple[Any, dict[str, Any]]] = {
        "laplace": ("laplace", {}), "biharmonic": ("biharmonic", {}),
        "yukawa": ("yukawa", {"kappa": float(pk.param)}),
        "helmholtz": ("helmholtz", {"k": float(pk.param)}),
        "modified_biharmonic": ("screened_biharmonic", {"kappa": float(pk.param)}),
    }
    pde_sym, sym_kw = (None, {})
    if self.dim in (2, 3) and ls is None:
        if self._custom_pde_terms_phys is not None:
            pde_sym = self._custom_pde_terms_phys
        elif pk.kind in sym_map:
            pde_sym, sym_kw = sym_map[pk.kind]
    self.pde_symmetry = (
        detect_pde_symmetry(pde_sym, dim=self.dim, **sym_kw)
        if pde_sym is not None else None
    )
    self.basis_kind = _lb.resolve_basis_kind(
        self.config.basis, max_order=max_ord, max_param_b=max_pb,
        tol=self.config.tol, has_adaptive_orders=self._has_varying_orders,
        has_custom_pde=self._custom_pde_terms_phys is not None,
        pde=pde_sym, dim=self.dim, pde_kwargs=sym_kw,
    )
    if self.basis_kind == "recurrence" and (
        self.dim not in (2, 3)
        or self.pde_symmetry is None or not self.pde_symmetry.has_recurrence
    ):
        rsn = (
            self.pde_symmetry.reason if self.pde_symmetry is not None
            else f"unsupported dim={self.dim} or kernel={pk.kind!r}"
        )
        raise ValueError(f"basis='recurrence' requires a symmetric 2D/3D PDE: {rsn}")
    if (
        self.basis_kind in ("legendre", "recurrence")
        and self.m2l_mode == "monomial_exp"
        and (pk.kind not in mono_kinds or ls is not None)
    ):
        keep_m = (
            self.config.basis == "auto"
            and (
                self.config.m2l_mode == "monomial_exp"
                or (
                    self.config.m2l_mode == "auto" and pk.kind == "helmholtz"
                    and max_ord < _lb.AUTO_LEGENDRE_ORDER_THRESHOLD
                    and max_pb < _lb.AUTO_LEGENDRE_KB_THRESHOLD
                    and float(self.config.tol) >= 1e-10
                )
            )
            and not self._has_varying_orders and self._custom_pde_terms_phys is None
        )
        if keep_m:
            self.basis_kind = "monomial"
        else:
            self.m2l_mode = "svd"

    is_gpu = (
        not self._use_native_c and cl is not None and self.queue is not None
        and bool(self.queue.device.type & cl.device_type.GPU)
    )
    max_rc = max(
        (
            abs(pk.param_at_extent(self._root_extent * (0.5**lv)))
            for lv in range(3, self.nlevels)
        ),
        default=0.0,
    )
    lmem = (
        int(getattr(self.queue.device, "local_mem_size", 0))
        if is_gpu and self.queue is not None else None
    )
    self.m2m_mode = _rsr.resolve_m2m_mode(
        self.config.m2m_mode, basis_kind=self.basis_kind, dim=self.dim,
        kernel_kind=pk.kind, max_order=max_ord,
        has_custom_pde=self._custom_pde_terms_phys is not None,
        device_kind="gpu" if is_gpu else "cpu", local_mem_size=lmem,
        work_dtype=self.work_dtype, param_child=max_rc,
    )
    self._use_so3_basis = self.m2m_mode == "rotate_shift_rotate" or (
        self.basis_kind == "recurrence" and self.dim == 3
        and self._custom_pde_terms_phys is None
        and pk.kind in _rsr.RSR_SUPPORTED_KINDS
    )

    def _mc(p: int) -> int:
        po, bc = self._effective_pde_order, math.comb(p + self.dim, self.dim)
        return bc if (po <= 0 or p < po) else bc - math.comb(
            p - po + self.dim, self.dim
        )

    self._ref_basis = self.basis_for_level(ref_lev)
    exp_mc = _mc(self._order_by_level[ref_lev])
    if self.basis_kind == "recurrence" and self._ref_basis.n_modes != exp_mc:
        if self.config.basis == "auto":
            self.basis_kind, self._use_so3_basis = "legendre", False
            self._ref_basis = self.basis_for_level(ref_lev)
        else:
            raise ValueError(
                f"Recurrence basis mode count mismatch at "
                f"order={self._order_by_level[ref_lev]} "
                f"(got {self._ref_basis.n_modes}, expected {exp_mc}); "
                "use basis='legendre' or basis='auto'."
            )
    self._n_modes_by_level = tuple(
        _mc(self._order_by_level[lv]) for lv in range(self.nlevels)
    )
    self.n_modes = self._ref_basis.n_modes

    wh_h = np.ascontiguousarray(
        _tb.walsh_hadamard(self.dim), dtype=self.work_dtype
    )
    self._wh_signs_host = wh_h
    self._wh_signs_dev = cla.to_device(self.queue, wh_h) if cla else None
    rp = self._ref_basis.parities
    px = np.ascontiguousarray(
        np.bitwise_xor(rp[:, None], rp[None, :]), dtype=np.int32
    )
    self._par_xor_host = px
    self._par_xor_dev = cla.to_device(self.queue, px) if cla else None
    for attr in _EMPTY_DICTS:
        setattr(self, attr, {})
    self._user_source_ids_host = self._sorted_target_ids_host = None
    self._all_list2_pairs = self._pde_accumulate_pot = None
    self._unequal_lists = UnequalLists(
        self, self.config.unequal_lists, backend=self.backend
    )
    self._nc_l3_inputs_cache = self._nc_l4_inputs_cache = None
    self._nc_l3_inputs_built = self._nc_l4_inputs_built = False
    self._driver_skip_empty_stage_alloc = self._last_stage_zero = False

    self._ref_mono_ops, self._ref_bessel_ops, self._ref_svd_ops = (
        _upload_m2l_ops_for_extent(
            self, self.order, self._root_extent * (0.5**ref_lev)
        )
    )
    _init_engine_nearfield_and_pde(
        self, near_field_table=near_field_table,
        list1_extra_kwargs=list1_extra_kwargs,
        pde_engine_cls=TaylorM2LPDEConformingEngine, backend_label="TaylorM2L",
        dim=self.dim,
    )


def _get_leaf_box_gather_and_mats_impl(
    self: Any, lev: int, lev_boxes_host: np.ndarray
) -> tuple[Any, Any, Any, Any]:
    """Build cached ``(box_gidx, dst_local_ids, p2m_mat, l2p_mat)`` for *lev*."""
    _, cla = _require_pyopencl()
    d, q = self.dim, self.quad_order
    if lev not in self._leaf_gidx_cache:
        gc, dc, bc = _build_leaf_box_gidx_host(self, lev, lev_boxes_host, d)
        self._leaf_gidx_host_cache[lev] = (gc, dc, bc)
        self._leaf_gidx_cache[lev] = tuple(
            cla.to_device(self.queue, a) for a in (gc, dc, bc)
        )
    if lev not in self._p2m_mat_cache:
        xi_u = 0.5 * leggauss(q)[0]
        grid = np.stack(
            [g.ravel() for g in np.meshgrid(*([xi_u] * d), indexing="ij")], axis=0
        )
        bt, bs = self.basis_for_level(lev), self.source_basis_for_level(lev)
        mt = _tb.eval_taylor_basis(bt, *(grid[ax] for ax in range(d)))
        ms = mt if bs is bt else _tb.eval_taylor_basis(
            bs, *(grid[ax] for ax in range(d))
        )
        p2m_h = np.ascontiguousarray(ms, dtype=self.work_dtype)
        l2p_h = np.ascontiguousarray(mt.T, dtype=self.work_dtype)
        self._p2m_mat_host_cache[lev], self._l2p_mat_host_cache[lev] = p2m_h, l2p_h
        self._p2m_mat_cache[lev] = cla.to_device(self.queue, p2m_h)
        self._l2p_mat_cache[lev] = cla.to_device(self.queue, l2p_h)

    gd, dd, _ = self._leaf_gidx_cache[lev]
    return gd, dd, self._p2m_mat_cache[lev], self._l2p_mat_cache[lev]


def _get_hierarchy_plan_impl(
    self: Any, parent_level: int
) -> _pl.LevelHierarchyPlan | None:
    """Build or retrieve cached :math:`2^d` orthant-butterfly M2M/L2L plan."""
    if parent_level in self._hier_plans:
        return self._hier_plans[parent_level]
    _, cla = _require_pyopencl()
    c_lv = parent_level + 1
    if c_lv >= self.nlevels:
        return None
    s = self._level_start_box_nrs
    ps, pe, cs, ce = (
        int(s[parent_level]), int(s[parent_level + 1]), int(s[c_lv]),
        int(s[c_lv + 1]),
    )
    if pe <= ps or ce <= cs:
        return None

    self.geometry.ensure_hierarchy()
    assert self.geometry.parent_box_ids is not None
    d, north = self.dim, self.n_orth
    cbx = np.arange(cs, ce, dtype=np.int32)
    cc = self.geometry.box_coords[cbx]
    cocts = np.zeros(int(cbx.size), dtype=np.int32)
    for ax in range(d):
        cocts |= (1 - (cc[:, ax] & 1)) << ax
    up, inv_p = np.unique(self.geometry.parent_box_ids[cbx], return_inverse=True)
    if (npar := int(up.size)) == 0:
        return None

    c_ids = np.zeros((npar, north), dtype=np.int32)
    c_val = np.zeros((npar, north), dtype=self.work_dtype)
    c_loc = (cbx - cs).astype(np.int32)
    c_ids[inv_p, cocts], c_val[inv_p, cocts] = c_loc, self.work_dtype.type(1.0)
    p_loc = (up - ps).astype(np.int32)

    def _dev(arr: np.ndarray, dt: Any = None) -> Any:
        return cla.to_device(
            self.queue, np.ascontiguousarray(arr, dtype=dt) if dt else arr
        )

    b_ch = self._root_extent * (0.5**c_lv)
    p_par, p_ch = self.order_for_level(parent_level), self.order_for_level(c_lv)
    bp, bc = self.basis_for_level(parent_level), self.basis_for_level(c_lv)
    sbp, sbc = (
        self.source_basis_for_level(parent_level), self.source_basis_for_level(c_lv)
    )
    cmn = {
        "parent_level": parent_level, "child_level": c_lv, "n_parents": npar,
        "n_active_children": int(cbx.size), "child_ids_dev": _dev(c_ids),
        "child_valid_dev": _dev(c_val), "parent_local_ids_dev": _dev(p_loc),
        "active_child_parent_dev": _dev(inv_p, np.int32),
        "active_child_oct_dev": _dev(cocts, np.int32),
        "active_child_dst_dev": _dev(c_loc, np.int32),
    }

    pk = self.parsed_kernel
    if self.m2m_mode == "rotate_shift_rotate":
        rsr = _rsr.build_rsr_m2m_operators(
            p_par, order_child=p_ch, kind=pk.kind,
            param_child=pk.param_at_extent(b_ch),
        )
        hp = _pl.LevelHierarchyPlan(
            **cmn,
            t_m2m_dev=_dev(np.zeros((1, 1), dtype=self.work_dtype)),
            t_l2l_val_dev=_dev(np.zeros((north, 1, 1), dtype=self.work_dtype)),
            t_l2l_row_dev=_dev(np.zeros((north, 1, 1), dtype=np.int32)),
            par_xor_dev=None, use_rsr_m2m=True, rsr_ops=rsr,
        )
        self._hier_plans[parent_level] = hp
        return hp

    use_gen = (
        isinstance(bp, (_lb.LegendreBasisSpec, _rb.RecurrenceBasisSpec))
        and isinstance(bc, (_lb.LegendreBasisSpec, _rb.RecurrenceBasisSpec))
        and (
            not bp.has_full_orthant_parity or not bc.has_full_orthant_parity
            or self._custom_pde_terms_adj_phys is not None
        )
    )
    t_m2m_o = t_l2l_o = op_l = oc_l = None
    if use_gen:
        is_rec = isinstance(bp, _rb.RecurrenceBasisSpec) and isinstance(
            bc, _rb.RecurrenceBasisSpec
        )
        bld = (
            _rb.build_recurrence_all_orthant_m2m if is_rec
            else _lb.build_legendre_all_orthant_m2m
        )
        t_m2m_o = np.ascontiguousarray(
            bld(cast(Any, sbp), cast(Any, sbc)), dtype=self.work_dtype
        )
        if self._custom_pde_terms_adj_phys is not None:
            t_l2l_o = np.ascontiguousarray(
                bld(cast(Any, bp), cast(Any, bc)), dtype=self.work_dtype
            )
        t_m2m_h = t_m2m_o[0]
        op_l = tuple(
            np.ascontiguousarray(p_loc[inv_p[cocts == o]], dtype=np.int32)
            for o in range(north)
        )
        oc_l = tuple(
            np.ascontiguousarray(c_loc[cocts == o], dtype=np.int32)
            for o in range(north)
        )
    elif self._use_so3_basis:
        t_m2m_h = _rsr.build_rsr_dense_octant_m2m(
            _rsr.build_rsr_m2m_operators(
                p_par, order_child=p_ch, kind=pk.kind,
                param_child=pk.param_at_extent(b_ch),
            )
        )
    elif self.basis_kind == "recurrence":
        assert isinstance(bp, _rb.RecurrenceBasisSpec)
        assert isinstance(bc, _rb.RecurrenceBasisSpec)
        t_m2m_h = _rb.build_recurrence_octant_m2m(bp, bc)
    elif self.basis_kind == "legendre":
        t_m2m_h = _lb.build_legendre_octant_m2m(
            p_par, order_child=p_ch, pde_order=pk.pde_order,
            sigma_child=pk.sigma_at_extent(b_ch),
            pde_terms_phys=self._custom_pde_terms_phys,
            box_extent_child=b_ch, dim=d,
        )
    else:
        t_m2m_h = _tb.build_taylor_octant_m2m(
            p_par, pde_order=pk.pde_order, sigma_child=pk.sigma_at_extent(b_ch),
            dim=d,
        )

    pp, pc = bp.parities, bc.parities
    lv_val, lv_row = _pack_wh_l2l_tables(t_m2m_h, pp, pc, north, self.work_dtype)
    px_d = (
        _dev(np.bitwise_xor(pc[:, None], pp[None, :]), np.int32)
        if (self._has_varying_orders or p_par != p_ch) else None
    )
    hp = _pl.LevelHierarchyPlan(
        **cmn, t_m2m_dev=_dev(t_m2m_h.T, self.work_dtype),
        t_l2l_val_dev=_dev(lv_val), t_l2l_row_dev=_dev(lv_row),
        par_xor_dev=px_d, use_general_m2m=use_gen, t_m2m_by_oct_host=t_m2m_o,
        t_l2l_by_oct_host=t_l2l_o, oct_parent_locs_host=op_l,
        oct_child_locs_host=oc_l,
    )
    self._hier_plans[parent_level] = hp
    return hp


def _get_m2l_level_plan_impl(self: Any, level: int) -> _pl.LevelM2LPlan:
    """Build or retrieve cached :math:`2d`-cone M2L plan for *level*."""
    if (plv := self._m2l_plans.get(level)) is not None:
        return plv
    mops, bops, sops = _upload_m2l_ops_for_extent(
        self, self.order_for_level(level), self._root_extent * (0.5**level)
    )
    st = self.traversal._structural_host
    ls = st["level_start_target_or_target_parent_box_nrs"]
    totp = st["target_or_target_parent_boxes"][int(ls[level]) : int(ls[level + 1])]
    if self._all_list2_pairs is None:
        self._all_list2_pairs = self.native_plan.traversal_plan.query_list2_pairs(
            queue=None
        )
    need_mc = (mops is not None and abs(mops.ops.monopole_const) > 0.0) or (
        bops is not None and abs(bops.ops.monopole_const) > 0.0
    )
    plv = _pl.build_level_m2l_plan(
        self.queue, level, self.geometry, self.native_plan.traversal_plan,
        self._level_start_box_nrs, totp, monomial_ops=mops, bessel_ops=bops,
        svd_ops=sops, work_dtype=self.work_dtype,
        use_merge_shift=bool(self.config.use_merge_shift),
        need_all_cousins_csr=need_mc, all_list2_pairs=self._all_list2_pairs,
    )
    self._m2l_plans[level] = plv
    return plv
