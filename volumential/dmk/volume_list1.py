# SPDX-License-Identifier: MIT
"""Volume-integral List 1 bridge for :class:`~volumential.dmk.solver.DMKBoxTreeSolver`.

Connects Volumential's precomputed symmetry-reduced
:class:`~volumential.tables.table.NearFieldInteractionTable` tables to
:class:`~volumential.dmk.solver.DMKBoxTreeSolver` via the portable transformed
Loopy canonical-orbit kernel in :mod:`volumential.tables.list1`.
"""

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
            "Install volumential[gpu] for OpenCL support "
            "(required by VolumeDMKList1Evaluator near-field table helpers)."
        ) from exc
    return tables_list1, tables_table


def _validate_table_kernel_match(
    tables: list[NearFieldInteractionTable], dmk_kernel: DMKKernel
) -> None:
    """Verify every table in *tables* represents the same operator as *dmk_kernel*."""
    expected_family: str | None = None
    expected_param: tuple[str, float] | None = None
    if isinstance(dmk_kernel, LaplaceDMKKernel):
        expected_family = "Laplace"
    elif isinstance(dmk_kernel, YukawaDMKKernel):
        expected_family, expected_param = "Yukawa", ("lam", float(dmk_kernel.lam))
    elif isinstance(dmk_kernel, HelmholtzDMKKernel):
        expected_family, expected_param = "Helmholtz", ("k", float(dmk_kernel.k))

    for idx, tbl in enumerate(tables):
        tbl_dtype = np.dtype(getattr(tbl, "dtype", np.float64))
        if dmk_kernel.is_complex != (tbl_dtype.kind == "c"):
            kind_str = "complex" if tbl_dtype.kind == "c" else "real"
            want_str = "complex" if dmk_kernel.is_complex else "real"
            raise ValueError(
                f"near_field_table[{idx}] has {kind_str} dtype {tbl_dtype} for "
                f"{want_str} kernel {type(dmk_kernel).__name__}"
            )
        if expected_family is None:
            continue

        _, tables_table = _require_tables_opencl()
        tbl_family, tbl_params = tables_table._extract_table_kernel_provenance(tbl)
        if tbl_family is None:
            raise ValueError(
                f"near_field_table[{idx}] does not carry kernel provenance metadata; "
                f"cannot verify it matches {expected_family}"
            )
        if tbl_family != expected_family:
            raise ValueError(
                f"near_field_table[{idx}] kernel family {tbl_family!r} does not "
                f"match {type(dmk_kernel).__name__} (expected {expected_family!r})"
            )
        if expected_param is not None:
            pname, pval = expected_param
            if pname not in tbl_params:
                raise ValueError(
                    f"near_field_table[{idx}] does not record parameter {pname!r}; "
                    f"cannot verify it matches {type(dmk_kernel).__name__}({pname}={pval})"
                )
            tval = tbl_params[pname]
            if abs(tval - pval) > 1e-12 * max(1.0, abs(pval)):
                raise ValueError(
                    f"near_field_table[{idx}] parameter {pname}={tval} does not "
                    f"match {type(dmk_kernel).__name__}({pname}={pval})"
                )


class VolumeDMKList1Evaluator:
    """Device-resident List 1 volume-quadrature callback for
    :class:`~volumential.dmk.solver.DMKBoxTreeSolver`.

    Precomputes fused canonical-orbit matrices ``T^(G) / w - W_sigma`` for every
    active source leaf level and uploads them once to the OpenCL device.
    """

    _supports_batch: bool = True

    def __init__(
        self,
        queue: cl.CommandQueue,
        tree: Any,
        trav: Any,
        dmk_kernel: DMKKernel,
        plan: Any,
        near_field_table: NearFieldInteractionTable | Sequence[NearFieldInteractionTable],
        *,
        quad_order: int | None = None,
        potential_kind: int = 1,
        transform: str = "auto",
        case_encoding_bias: float = 1e-4,
        dtype: np.dtype | type | None = None,
    ) -> None:
        if dmk_kernel.n_in != 1 or dmk_kernel.n_out != 1:
            raise ValueError(
                "VolumeDMKList1Evaluator currently supports scalar isotropic DMK "
                f"kernels (n_in=1, n_out=1); got n_in={dmk_kernel.n_in}, n_out={dmk_kernel.n_out}"
            )
        if not hasattr(dmk_kernel, "eval_smooth"):
            raise TypeError(f"{type(dmk_kernel).__name__} must implement eval_smooth(dx, sigma)")
        if potential_kind not in (1, 2):
            raise ValueError(f"potential_kind must be 1 or 2, got {potential_kind!r}")
        if transform not in ("auto", "cpu", "gpu"):
            raise ValueError(f"unknown transform={transform!r}; expected 'auto', 'cpu', or 'gpu'")

        tables_list1, tables_table = _require_tables_opencl()
        tables, tbl_dim, q_order, table0_extent = (
            tables_list1._validate_near_field_tables(
                near_field_table,
                quad_order=quad_order,
                potential_kind=potential_kind,
                caller="VolumeDMKList1Evaluator",
            )
        )
        table0 = tables[0]
        dim = int(dmk_kernel.dim)
        if tbl_dim != dim:
            raise ValueError(f"near_field_table dim ({tbl_dim}) != dmk_kernel dim ({dim})")
        _validate_table_kernel_match(tables, dmk_kernel)

        self.queue = queue
        self.dim = dim
        self.quad_order = q_order
        self.n_q = int(table0.n_q_points)
        self.potential_kind = int(potential_kind)
        self.transform = transform
        self.dmk_kernel = dmk_kernel
        build_dtype = np.dtype(np.complex128 if dmk_kernel.is_complex else np.float64)
        if dtype is None:
            self.eval_dtype = build_dtype
        else:
            req_dt = np.dtype(dtype)
            if dmk_kernel.is_complex:
                if req_dt in (np.dtype(np.float32), np.dtype(np.complex64)):
                    self.eval_dtype = np.dtype(np.complex64)
                elif req_dt in (np.dtype(np.float64), np.dtype(np.complex128)):
                    self.eval_dtype = np.dtype(np.complex128)
                else:
                    raise ValueError(f"unsupported complex dtype={dtype!r}")
            elif req_dt in (np.dtype(np.float32), np.dtype(np.float64)):
                self.eval_dtype = req_dt
            else:
                raise ValueError(f"unsupported real dtype={dtype!r}")

        raw_orbit = tables_table._unpack_raw_orbit_matrices(tables, build_dtype)
        canon_cases = raw_orbit.canon_cases
        assert canon_cases is not None

        root_extent = float(tree.root_extent)
        th = tables_list1._extract_list1_tree_host(queue, tree, trav)
        max_tree_lev, min_src_lev, max_src_lev = th["max_tree_lev"], th["min_src_lev"], th["max_src_lev"]
        table_starting_level = int(round(math.log2(root_extent / table0_extent)))
        sigma_levels = [
            _resolve_plan_sigma(plan, lev, root_extent * (0.5**lev))
            for lev in range(max_tree_lev + 1)
        ]

        y_s_ref = np.asarray(table0.q_points, dtype=np.float64)
        case_target_pts_ref = np.asarray(table0._get_case_target_points(), dtype=np.float64)

        n_orbits = int(len(canon_cases))
        orbit_delta_lev = np.zeros(n_orbits, dtype=np.int32)
        for o_idx, c0_raw in enumerate(canon_cases.tolist()):
            cvec = np.asarray(table0.interaction_case_vecs[int(c0_raw)], dtype=np.float64)
            if int(np.max(np.abs(cvec))) > 0:
                new_size = float(np.max(np.abs(cvec) - 2.0) / 2.0)
                if abs(new_size - 0.5) < 1e-9:
                    orbit_delta_lev[o_idx] = 1
                elif abs(new_size - 2.0) < 1e-9:
                    orbit_delta_lev[o_idx] = -1

        n_active_levs = max_src_lev - min_src_lev + 1
        fused_mats = np.empty((n_active_levs, n_orbits, self.n_q, self.n_q), dtype=build_dtype)
        fused_mode_nmlz = np.empty((n_active_levs, self.n_q), dtype=build_dtype)
        fused_ext_nmlz = np.zeros((n_active_levs, self.n_q), dtype=build_dtype)

        is_laplace = isinstance(dmk_kernel, LaplaceDMKKernel)
        w_1d_unit = 0.5 * np.polynomial.legendre.leggauss(q_order)[1]
        w_unit = (
            np.prod(np.stack(np.meshgrid(*([w_1d_unit] * dim), indexing="ij"), axis=0), axis=0)
            .ravel()
            .astype(np.float64)
        )
        w_table0_ref = (table0_extent**dim) * w_unit

        for lev_idx, ell_s in enumerate(range(min_src_lev, max_src_lev + 1)):
            b_s = root_extent * (0.5**ell_s)
            ratio = b_s / table0_extent
            w_s = (b_s**dim) * w_unit

            if len(tables) > 1:
                t_idx = ell_s - table_starting_level
                if t_idx < 0 or t_idx >= len(tables):
                    raise ValueError(
                        f"near_field_table covers levels [{table_starting_level}, "
                        f"{table_starting_level + len(tables) - 1}], missing active leaf level {ell_s}"
                    )
                if abs(float(tables[t_idx].source_box_extent) - b_s) > 1e-12 * b_s:
                    raise ValueError(
                        f"near_field_table[{t_idx}] extent {tables[t_idx].source_box_extent} != box extent {b_s}"
                    )
                t_g = raw_orbit.canonical_matrices[t_idx].astype(build_dtype, copy=True)
                ext_s = raw_orbit.exterior_mode_nmlz[t_idx].astype(build_dtype, copy=True)
            elif is_laplace:
                t_g = raw_orbit.canonical_matrices[0].astype(build_dtype, copy=True) * (ratio**2)
                if dim == 2 and ratio != 1.0:
                    t_g = t_g + ((-0.5 / math.pi) * (ratio**2) * math.log(ratio)) * w_table0_ref[None, :, None]
                ext_s = raw_orbit.exterior_mode_nmlz[0].astype(build_dtype, copy=True) * (ratio**2)
            else:
                if abs(ratio - 1.0) > 1e-12:
                    raise ValueError(
                        f"Single near_field_table for {type(dmk_kernel).__name__} was built at "
                        f"source_box_extent={table0_extent}, which does not match active leaf extent "
                        f"{b_s} (level {ell_s}). Pass a per-level list of tables covering all leaf levels."
                    )
                t_g = raw_orbit.canonical_matrices[0].astype(build_dtype, copy=True)
                ext_s = raw_orbit.exterior_mode_nmlz[0].astype(build_dtype, copy=True)

            fused_mode_nmlz[lev_idx] = w_s.astype(build_dtype)
            if self.potential_kind == 2:
                fused_ext_nmlz[lev_idx] = ext_s / w_s

            for o_idx, c0_raw in enumerate(canon_cases.tolist()):
                x_t_ref = case_target_pts_ref[:, int(c0_raw), :].T
                dx_st = (ratio * (x_t_ref[None, :, :] - y_s_ref[:, None, :])).transpose(2, 0, 1)
                sigma = sigma_levels[min(ell_s + max(int(orbit_delta_lev[o_idx]), 0), max_tree_lev)]
                w_smooth = np.asarray(
                    dmk_kernel.eval_smooth(np.ascontiguousarray(dx_st.reshape(dim, -1)), sigma),
                    dtype=build_dtype,
                ).reshape(self.n_q, self.n_q)
                fused_mats[lev_idx, o_idx] = t_g[o_idx] / w_s[:, None] - w_smooth

        if self.eval_dtype != build_dtype:
            fused_mats = np.ascontiguousarray(fused_mats.astype(self.eval_dtype))
            fused_mode_nmlz = np.ascontiguousarray(fused_mode_nmlz.astype(self.eval_dtype))
            fused_ext_nmlz = np.ascontiguousarray(fused_ext_nmlz.astype(self.eval_dtype))

        self.orbit_data, self.orbit_dev, self.list1_plan = (
            tables_list1._finalize_fused_list1_orbit_plan(
                queue,
                tree,
                raw_orbit,
                th,
                fused_mats=fused_mats,
                fused_mode_nmlz=fused_mode_nmlz,
                fused_ext_nmlz=fused_ext_nmlz,
                n_q=self.n_q,
                dim=dim,
                root_extent=root_extent,
                potential_kind=self.potential_kind,
                case_encoding_bias=case_encoding_bias,
                caller="VolumeDMKList1Evaluator",
            )
        )

    def __call__(
        self,
        solver: DMKBoxTreeSolver,
        weighted_charges_dev: pyopencl.array.Array,
        out_pot_dev: pyopencl.array.Array,
        queue: cl.CommandQueue,
    ) -> cl.Event:
        """Accumulate the fused List 1 volume correction into *out_pot_dev* on device."""
        active_tf = getattr(solver, "_active_transform", None)
        tf = self.transform if self.transform != "auto" else (solver.transform if active_tf is None else active_tf)
        n_pts = int(solver.n_pts)
        tables_list1, _ = _require_tables_opencl()
        _, evt = tables_list1.execute_list1_loopy(
            wrangler=self, queue=queue, orbit_data=self.orbit_data, orbit_dev=self.orbit_dev,
            plan=self.list1_plan, mode_coefs=weighted_charges_dev.reshape(n_pts),
            out_pot=out_pot_dev.reshape(n_pts), transform=tf, accumulate=True,
        )
        if evt not in out_pot_dev.events:
            out_pot_dev.add_event(evt)
        return evt

    def evaluate_batch(
        self,
        solver: DMKBoxTreeSolver,
        weighted_charges_dev: pyopencl.array.Array,
        out_pot_dev: pyopencl.array.Array,
        queue: cl.CommandQueue,
        *,
        wait_for: Sequence[cl.Event] | None = None,
    ) -> cl.Event:
        """Accumulate batched multi-RHS fused List 1 volume correction into *out_pot_dev*."""
        _ = wait_for
        active_tf = getattr(solver, "_active_transform", None)
        tf = self.transform if self.transform != "auto" else (solver.transform if active_tf is None else active_tf)
        tables_list1, _ = _require_tables_opencl()
        _, evt = tables_list1.execute_list1_loopy_batch(
            wrangler=self,
            queue=queue,
            orbit_data=self.orbit_data,
            orbit_dev=self.orbit_dev,
            plan=self.list1_plan,
            mode_coefs=weighted_charges_dev,
            out_pot=out_pot_dev,
            rhs_axis=0,
            transform=tf,
            accumulate=True,
        )
        if evt not in out_pot_dev.events:
            out_pot_dev.add_event(evt)
        return evt


def make_volume_dmk_solver(
    queue: cl.CommandQueue,
    tree: Any,
    trav: Any,
    dmk_kernel: DMKKernel,
    near_field_table: NearFieldInteractionTable | Sequence[NearFieldInteractionTable],
    *,
    eps: float = 1e-9,
    plan: DMKPlanSpec | None = None,
    quad_order: int | None = None,
    potential_kind: int = 1,
    transform: str = "auto",
    dtype: Any = np.float64,
    precision: str | None = None,
    precision_policy: PrecisionPolicy | None = None,
    return_work_dtype: bool = False,
    trace_precision: bool = False,
    case_encoding_bias: float = 1e-4,
    max_workspace_bytes: int | None = None,
) -> DMKBoxTreeSolver:
    """Build a volume-integral :class:`~volumential.dmk.solver.DMKBoxTreeSolver` wired to *near_field_table*."""
    _, tables_table = _require_tables_opencl()
    tables = tables_table._normalize_table_list(near_field_table)
    q_order = int(tables[0].quad_order) if quad_order is None else int(quad_order)
    if plan is None:
        max_lev = int(np.max(tree.box_levels.get(queue)))
        plan = select_dmk_parameters(dmk_kernel.dim, dmk_kernel, float(tree.root_extent), max_lev, eps=eps)
    cl_dev = getattr(queue, "device", None)
    has_fp16 = (
        device_has_native_fp16(cl_dev, backend="opencl")
        if precision == "auto"
        else device_supports_fp16(cl_dev)
    )
    prec_report = resolve_precision(
        precision,
        eps=float(getattr(plan, "eps", eps)),
        has_fp16=has_fp16,
        dtype=dtype if precision is None else None,
        is_complex=bool(dmk_kernel.is_complex),
        policy=precision_policy,
    )
    local_dtype = (
        (np.complex128 if dmk_kernel.is_complex else np.float64)
        if prec_report.resolved in ("fp64", "mixed")
        else (np.complex64 if dmk_kernel.is_complex else np.float32)
    )
    local_eval = VolumeDMKList1Evaluator(
        queue, tree, trav, dmk_kernel, plan, tables, quad_order=q_order,
        potential_kind=potential_kind, transform="auto", case_encoding_bias=case_encoding_bias,
        dtype=local_dtype,
    )
    return DMKBoxTreeSolver(
        queue, tree, dmk_kernel, plan, trav=trav, q_order=q_order, dtype=dtype,
        precision=precision, precision_policy=precision_policy,
        return_work_dtype=return_work_dtype, trace_precision=trace_precision,
        transform=transform, local_evaluator=local_eval, max_workspace_bytes=max_workspace_bytes,
    )
