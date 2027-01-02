# SPDX-License-Identifier: MIT
"""Volume-integral List 1 bridge for :class:`~volumential.dmk.solver.DMKBoxTreeSolver`."""

from __future__ import annotations

import math
from collections.abc import Sequence
from typing import TYPE_CHECKING, Any

import numpy as np

from volumential._runtime.precision import (
    PrecisionPolicy,
    device_has_native_fp16,
    device_supports_fp16,
    resolve_precision,
)
from volumential.dmk.kernels import (
    DMKKernel,
    HelmholtzDMKKernel,
    LaplaceDMKKernel,
    YukawaDMKKernel,
)
from volumential.dmk.solver import DMKBoxTreeSolver, _resolve_plan_sigma
from volumential.dmk.splitting import DMKPlanSpec, select_dmk_parameters


if TYPE_CHECKING:
    import pyopencl as cl
    import pyopencl.array

    from volumential.tables.table import NearFieldInteractionTable


def _require_tables_opencl() -> tuple[Any, Any]:
    """Lazily import ``volumential.tables`` OpenCL helpers with an actionable error."""
    try:
        from volumential.tables import list1 as tables_list1, table as tables_table
    except ImportError as exc:
        raise ImportError(
            "Install volumential[gpu] for OpenCL support (required by VolumeDMKList1Evaluator near-field table helpers)."
        ) from exc
    return tables_list1, tables_table


def _validate_table_kernel_match(tables: list[NearFieldInteractionTable], dmk_kernel: DMKKernel) -> None:
    """Verify every table in *tables* represents the same operator as *dmk_kernel*."""
    exp_fam: str | None = None
    exp_prm: tuple[str, float] | None = None
    if isinstance(dmk_kernel, LaplaceDMKKernel):
        exp_fam = "Laplace"
    elif isinstance(dmk_kernel, YukawaDMKKernel):
        exp_fam, exp_prm = "Yukawa", ("lam", float(dmk_kernel.lam))
    elif isinstance(dmk_kernel, HelmholtzDMKKernel):
        exp_fam, exp_prm = "Helmholtz", ("k", float(dmk_kernel.k))
    for idx, tbl in enumerate(tables):
        tbl_dt = np.dtype(getattr(tbl, "dtype", np.float64))
        if dmk_kernel.is_complex != (tbl_dt.kind == "c"):
            raise ValueError(f"near_field_table[{idx}] has {'complex' if tbl_dt.kind == 'c' else 'real'} dtype {tbl_dt} for {'complex' if dmk_kernel.is_complex else 'real'} kernel {type(dmk_kernel).__name__}")
        if exp_fam is None:
            continue
        tbl_fam, tbl_prms = _require_tables_opencl()[1]._extract_table_kernel_provenance(tbl)
        if tbl_fam is None:
            raise ValueError(f"near_field_table[{idx}] does not carry kernel provenance metadata; cannot verify it matches {exp_fam}")
        if tbl_fam != exp_fam:
            raise ValueError(f"near_field_table[{idx}] kernel family {tbl_fam!r} does not match {type(dmk_kernel).__name__} (expected {exp_fam!r})")
        if exp_prm is not None:
            pname, pval = exp_prm
            if pname not in tbl_prms:
                raise ValueError(f"near_field_table[{idx}] does not record parameter {pname!r}; cannot verify it matches {type(dmk_kernel).__name__}({pname}={pval})")
            if abs(tbl_prms[pname] - pval) > 1e-12 * max(1.0, abs(pval)):
                raise ValueError(f"near_field_table[{idx}] parameter {pname}={tbl_prms[pname]} does not match {type(dmk_kernel).__name__}({pname}={pval})")


class VolumeDMKList1Evaluator:
    """Device-resident List 1 volume callback for :class:`~volumential.dmk.solver.DMKBoxTreeSolver`."""

    _supports_batch: bool = True

    def __init__(
        self, queue: cl.CommandQueue, tree: Any, trav: Any, dmk_kernel: DMKKernel, plan: Any,
        near_field_table: NearFieldInteractionTable | Sequence[NearFieldInteractionTable], *,
        quad_order: int | None = None, potential_kind: int = 1, transform: str = "auto",
        case_encoding_bias: float = 1e-4, dtype: np.dtype | type | None = None,
    ) -> None:
        if bool(getattr(plan, "periodic", False)):
            raise NotImplementedError(
                "VolumeDMKList1Evaluator does not yet support periodic plans."
            )
        if dmk_kernel.n_in != 1 or dmk_kernel.n_out != 1:
            raise ValueError(f"VolumeDMKList1Evaluator currently supports scalar isotropic DMK kernels (n_in=1, n_out=1); got n_in={dmk_kernel.n_in}, n_out={dmk_kernel.n_out}")
        if not hasattr(dmk_kernel, "eval_smooth"):
            raise TypeError(f"{type(dmk_kernel).__name__} must implement eval_smooth(dx, sigma)")
        if potential_kind not in (1, 2):
            raise ValueError(f"potential_kind must be 1 or 2, got {potential_kind!r}")
        if transform not in ("auto", "cpu", "gpu"):
            raise ValueError(f"unknown transform={transform!r}; expected 'auto', 'cpu', or 'gpu'")

        tables_list1, tables_table = _require_tables_opencl()
        tables, tbl_dim, q_order, table0_extent = tables_list1._validate_near_field_tables(
            near_field_table, quad_order=quad_order, potential_kind=potential_kind, caller="VolumeDMKList1Evaluator"
        )
        table0, dim = tables[0], int(dmk_kernel.dim)
        if tbl_dim != dim:
            raise ValueError(f"near_field_table dim ({tbl_dim}) != dmk_kernel dim ({dim})")
        _validate_table_kernel_match(tables, dmk_kernel)

        self.queue, self.dim, self.quad_order = queue, dim, q_order
        self.n_q, self.potential_kind, self.transform, self.dmk_kernel = int(table0.n_q_points), int(potential_kind), transform, dmk_kernel
        build_dtype = np.dtype(np.complex128 if dmk_kernel.is_complex else np.float64)
        if dtype is None:
            self.eval_dtype = build_dtype
        else:
            req_dt = np.dtype(dtype)
            if dmk_kernel.is_complex and req_dt in (np.dtype(np.float32), np.dtype(np.complex64)):
                self.eval_dtype = np.dtype(np.complex64)
            elif dmk_kernel.is_complex and req_dt in (np.dtype(np.float64), np.dtype(np.complex128)):
                self.eval_dtype = np.dtype(np.complex128)
            elif (not dmk_kernel.is_complex) and req_dt in (np.dtype(np.float32), np.dtype(np.float64)):
                self.eval_dtype = req_dt
            else:
                raise ValueError(f"unsupported {'complex' if dmk_kernel.is_complex else 'real'} dtype={dtype!r}")

        raw_orbit = tables_table._unpack_raw_orbit_matrices(tables, build_dtype)
        canon_cases = raw_orbit.canon_cases
        assert canon_cases is not None
        root_extent = float(tree.root_extent)
        th = tables_list1._extract_list1_tree_host(queue, tree, trav)
        max_tree_lev, min_src_lev, max_src_lev = th["max_tree_lev"], th["min_src_lev"], th["max_src_lev"]
        t0_lev = int(round(math.log2(root_extent / table0_extent)))
        sigma_levels = [_resolve_plan_sigma(plan, lev, root_extent * (0.5**lev)) for lev in range(max_tree_lev + 1)]
        y_s_ref, tgt_ref = np.asarray(table0.q_points, dtype=np.float64), np.asarray(table0._get_case_target_points(), dtype=np.float64)

        n_orbits = int(len(canon_cases))
        orbit_dlev = np.zeros(n_orbits, dtype=np.int32)
        for o_idx, c0_raw in enumerate(canon_cases.tolist()):
            cvec = np.asarray(table0.interaction_case_vecs[int(c0_raw)], dtype=np.float64)
            if int(np.max(np.abs(cvec))) > 0:
                ns = float(np.max(np.abs(cvec) - 2.0) / 2.0)
                orbit_dlev[o_idx] = 1 if abs(ns - 0.5) < 1e-9 else (-1 if abs(ns - 2.0) < 1e-9 else 0)

        n_active = max_src_lev - min_src_lev + 1
        fused_mats = np.empty((n_active, n_orbits, self.n_q, self.n_q), dtype=build_dtype)
        fused_mode_nmlz = np.empty((n_active, self.n_q), dtype=build_dtype)
        fused_ext_nmlz = np.zeros((n_active, self.n_q), dtype=build_dtype)
        is_laplace = isinstance(dmk_kernel, LaplaceDMKKernel)
        w_1d = 0.5 * np.polynomial.legendre.leggauss(q_order)[1]
        w_unit = np.prod(np.stack(np.meshgrid(*([w_1d] * dim), indexing="ij"), axis=0), axis=0).ravel().astype(np.float64)
        w_t0 = (table0_extent**dim) * w_unit

        for li, ell_s in enumerate(range(min_src_lev, max_src_lev + 1)):
            b_s = root_extent * (0.5**ell_s)
            ratio, w_s = b_s / table0_extent, (b_s**dim) * w_unit
            if len(tables) > 1:
                ti = ell_s - t0_lev
                if ti < 0 or ti >= len(tables):
                    raise ValueError(f"near_field_table covers levels [{t0_lev}, {t0_lev + len(tables) - 1}], missing active leaf level {ell_s}")
                if abs(float(tables[ti].source_box_extent) - b_s) > 1e-12 * b_s:
                    raise ValueError(f"near_field_table[{ti}] extent {tables[ti].source_box_extent} != box extent {b_s}")
                t_g, ext_s = raw_orbit.canonical_matrices[ti].astype(build_dtype, copy=True), raw_orbit.exterior_mode_nmlz[ti].astype(build_dtype, copy=True)
            elif is_laplace:
                t_g = raw_orbit.canonical_matrices[0].astype(build_dtype, copy=True) * (ratio**2)
                if dim == 2 and ratio != 1.0:
                    t_g = t_g + ((-0.5 / math.pi) * (ratio**2) * math.log(ratio)) * w_t0[None, :, None]
                ext_s = raw_orbit.exterior_mode_nmlz[0].astype(build_dtype, copy=True) * (ratio**2)
            else:
                if abs(ratio - 1.0) > 1e-12:
                    raise ValueError(
                        f"Single near_field_table for {type(dmk_kernel).__name__} "
                        f"was built at source_box_extent={table0_extent}, which does "
                        f"not match active leaf extent {b_s} (level {ell_s}); "
                        "pass a per-level list of tables."
                    )
                t_g, ext_s = raw_orbit.canonical_matrices[0].astype(build_dtype, copy=True), raw_orbit.exterior_mode_nmlz[0].astype(build_dtype, copy=True)
            fused_mode_nmlz[li] = w_s.astype(build_dtype)
            if self.potential_kind == 2:
                fused_ext_nmlz[li] = ext_s / w_s
            for oi, c0_raw in enumerate(canon_cases.tolist()):
                dx_st = (ratio * (tgt_ref[:, int(c0_raw), :].T[None, :, :] - y_s_ref[:, None, :])).transpose(2, 0, 1)
                sig = sigma_levels[min(ell_s + max(int(orbit_dlev[oi]), 0), max_tree_lev)]
                w_sm = np.asarray(dmk_kernel.eval_smooth(np.ascontiguousarray(dx_st.reshape(dim, -1)), sig), dtype=build_dtype).reshape(self.n_q, self.n_q)
                fused_mats[li, oi] = t_g[oi] / w_s[:, None] - w_sm

        if self.eval_dtype != build_dtype:
            fused_mats, fused_mode_nmlz, fused_ext_nmlz = (np.ascontiguousarray(a.astype(self.eval_dtype)) for a in (fused_mats, fused_mode_nmlz, fused_ext_nmlz))

        self.orbit_data, self.orbit_dev, self.list1_plan = tables_list1._finalize_fused_list1_orbit_plan(
            queue, tree, raw_orbit, th, fused_mats=fused_mats, fused_mode_nmlz=fused_mode_nmlz,
            fused_ext_nmlz=fused_ext_nmlz, n_q=self.n_q, dim=dim, root_extent=root_extent,
            potential_kind=self.potential_kind, case_encoding_bias=case_encoding_bias, caller="VolumeDMKList1Evaluator",
        )

    def _active_tf(self, solver: DMKBoxTreeSolver) -> str:
        """Resolve execution transform against *solver*."""
        active_tf = getattr(solver, "_active_transform", None)
        return self.transform if self.transform != "auto" else (solver.transform if active_tf is None else active_tf)

    def __call__(self, solver: DMKBoxTreeSolver, weighted_charges_dev: pyopencl.array.Array, out_pot_dev: pyopencl.array.Array, queue: cl.CommandQueue) -> cl.Event:
        """Accumulate the fused List 1 volume correction into *out_pot_dev* on device."""
        n_pts = int(solver.n_pts)
        _, evt = _require_tables_opencl()[0].execute_list1_loopy(
            wrangler=self, queue=queue, orbit_data=self.orbit_data, orbit_dev=self.orbit_dev, plan=self.list1_plan,
            mode_coefs=weighted_charges_dev.reshape(n_pts), out_pot=out_pot_dev.reshape(n_pts), transform=self._active_tf(solver), accumulate=True,
        )
        if evt not in out_pot_dev.events:
            out_pot_dev.add_event(evt)
        return evt

    def evaluate_batch(
        self, solver: DMKBoxTreeSolver, weighted_charges_dev: pyopencl.array.Array, out_pot_dev: pyopencl.array.Array,
        queue: cl.CommandQueue, *, wait_for: Sequence[cl.Event] | None = None,
    ) -> cl.Event:
        """Accumulate batched multi-RHS fused List 1 volume correction into *out_pot_dev*."""
        _ = wait_for
        _, evt = _require_tables_opencl()[0].execute_list1_loopy_batch(
            wrangler=self, queue=queue, orbit_data=self.orbit_data, orbit_dev=self.orbit_dev, plan=self.list1_plan,
            mode_coefs=weighted_charges_dev, out_pot=out_pot_dev, rhs_axis=0, transform=self._active_tf(solver), accumulate=True,
        )
        if evt not in out_pot_dev.events:
            out_pot_dev.add_event(evt)
        return evt


def make_volume_dmk_solver(
    queue: cl.CommandQueue, tree: Any, trav: Any, dmk_kernel: DMKKernel,
    near_field_table: NearFieldInteractionTable | Sequence[NearFieldInteractionTable], *,
    eps: float = 1e-9, plan: DMKPlanSpec | None = None, quad_order: int | None = None,
    potential_kind: int = 1, transform: str = "auto", dtype: Any = np.float64,
    precision: str | None = None, precision_policy: PrecisionPolicy | None = None,
    return_work_dtype: bool = False, trace_precision: bool = False,
    case_encoding_bias: float = 1e-4, max_workspace_bytes: int | None = None,
) -> DMKBoxTreeSolver:
    """Build a volume-integral :class:`~volumential.dmk.solver.DMKBoxTreeSolver` wired to *near_field_table*."""
    tables = _require_tables_opencl()[1]._normalize_table_list(near_field_table)
    q_order = int(tables[0].quad_order) if quad_order is None else int(quad_order)
    if plan is None:
        plan = select_dmk_parameters(dmk_kernel.dim, dmk_kernel, float(tree.root_extent), int(np.max(tree.box_levels.get(queue))), eps=eps)
    cl_dev = getattr(queue, "device", None)
    has_fp16 = device_has_native_fp16(cl_dev, backend="opencl") if precision == "auto" else device_supports_fp16(cl_dev)
    prec = resolve_precision(
        precision, eps=float(getattr(plan, "eps", eps)), has_fp16=has_fp16,
        dtype=dtype if precision is None else None, is_complex=bool(dmk_kernel.is_complex), policy=precision_policy,
    )
    local_dt = (np.complex128 if dmk_kernel.is_complex else np.float64) if prec.resolved in ("fp64", "mixed") else (np.complex64 if dmk_kernel.is_complex else np.float32)
    local_eval = VolumeDMKList1Evaluator(
        queue, tree, trav, dmk_kernel, plan, tables, quad_order=q_order, potential_kind=potential_kind,
        transform="auto", case_encoding_bias=case_encoding_bias, dtype=local_dt,
    )
    return DMKBoxTreeSolver(
        queue, tree, dmk_kernel, plan, trav=trav, q_order=q_order, dtype=dtype, precision=precision,
        precision_policy=precision_policy, return_work_dtype=return_work_dtype, trace_precision=trace_precision,
        transform=transform, local_evaluator=local_eval, max_workspace_bytes=max_workspace_bytes,
    )
