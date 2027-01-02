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
    try:
        from volumential.tables import list1 as tables_list1, table as tables_table
    except ImportError as exc:
        raise ImportError("Install volumential[gpu] for OpenCL support (required by VolumeDMKList1Evaluator).") from exc
    return tables_list1, tables_table


def _validate_table_kernel_match(tables: list[NearFieldInteractionTable], dmk_kernel: DMKKernel) -> None:
    exp_fam: str | None = None
    exp_prm: tuple[str, float] | None = None
    if isinstance(dmk_kernel, LaplaceDMKKernel):
        exp_fam = "Laplace"
    elif isinstance(dmk_kernel, YukawaDMKKernel):
        exp_fam, exp_prm = "Yukawa", ("lam", float(dmk_kernel.lam))
    elif isinstance(dmk_kernel, HelmholtzDMKKernel):
        exp_fam, exp_prm = "Helmholtz", ("k", float(dmk_kernel.k))
    for idx, tbl in enumerate(tables):
        tdt = np.dtype(getattr(tbl, "dtype", np.float64))
        if dmk_kernel.is_complex != (tdt.kind == "c"):
            raise ValueError(f"near_field_table[{idx}] dtype {tdt} mismatches {type(dmk_kernel).__name__}")
        if exp_fam is None:
            continue
        tf, tp = _require_tables_opencl()[1]._extract_table_kernel_provenance(tbl)
        if tf != exp_fam:
            raise ValueError(
                f"near_field_table[{idx}] kernel family {tf!r} != {exp_fam!r}"
            )
        if exp_prm is not None:
            pn, pv = exp_prm
            if pn not in tp or abs(tp[pn] - pv) > 1e-12 * max(1.0, abs(pv)):
                raise ValueError(f"near_field_table[{idx}] parameter {pn} mismatch for {pv}")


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
            raise NotImplementedError("VolumeDMKList1Evaluator does not yet support periodic plans.")
        if dmk_kernel.n_in != 1 or dmk_kernel.n_out != 1 or potential_kind not in (1, 2):
            raise ValueError(
                "VolumeDMKList1Evaluator requires a scalar isotropic DMK kernel "
                "and potential_kind in (1, 2)"
            )
        if transform not in ("auto", "cpu", "gpu"):
            raise ValueError(
                f"unknown transform={transform!r}; expected 'auto', 'cpu', or 'gpu'"
            )
        if not hasattr(dmk_kernel, "eval_smooth"):
            raise TypeError(f"{type(dmk_kernel).__name__} must implement eval_smooth(dx, sigma)")

        tl1, tt = _require_tables_opencl()
        tbls, tdim, q_ord, t0_ext = tl1._validate_near_field_tables(near_field_table, quad_order=quad_order, potential_kind=potential_kind, caller="VolumeDMKList1Evaluator")
        tbl0, dim = tbls[0], int(dmk_kernel.dim)
        if tdim != dim:
            raise ValueError(f"near_field_table dim ({tdim}) != dmk_kernel dim ({dim})")
        _validate_table_kernel_match(tbls, dmk_kernel)

        self.queue, self.dim, self.quad_order = queue, dim, q_ord
        self.n_q, self.potential_kind, self.transform, self.dmk_kernel = int(tbl0.n_q_points), int(potential_kind), transform, dmk_kernel
        bdt = np.dtype(np.complex128 if dmk_kernel.is_complex else np.float64)
        if dtype is None:
            self.eval_dtype = bdt
        else:
            rdt = np.dtype(dtype)
            dmap = {(True, np.dtype(np.float32)): np.complex64, (True, np.dtype(np.complex64)): np.complex64, (True, np.dtype(np.float64)): np.complex128, (True, np.dtype(np.complex128)): np.complex128, (False, np.dtype(np.float32)): np.float32, (False, np.dtype(np.float64)): np.float64}
            if (bool(dmk_kernel.is_complex), rdt) not in dmap:
                raise ValueError(f"unsupported dtype={dtype!r} for {type(dmk_kernel).__name__}")
            self.eval_dtype = np.dtype(dmap[(bool(dmk_kernel.is_complex), rdt)])

        raw_o = tt._unpack_raw_orbit_matrices(tbls, bdt)
        ccases = raw_o.canon_cases
        assert ccases is not None
        r_ext, th = float(tree.root_extent), tl1._extract_list1_tree_host(queue, tree, trav)
        max_tl, min_sl, max_sl = th["max_tree_lev"], th["min_src_lev"], th["max_src_lev"]
        t0_lev = int(round(math.log2(r_ext / t0_ext)))
        sigs = [_resolve_plan_sigma(plan, lv, r_ext * (0.5**lv)) for lv in range(max_tl + 1)]
        ys_r, tg_r = np.asarray(tbl0.q_points, np.float64), np.asarray(tbl0._get_case_target_points(), np.float64)
        n_orb = len(ccases)
        odlev = np.zeros(n_orb, np.int32)
        for oi, c0 in enumerate(ccases.tolist()):
            cv = np.asarray(tbl0.interaction_case_vecs[int(c0)], np.float64)
            if int(np.max(np.abs(cv))) > 0:
                ns = float(np.max(np.abs(cv) - 2.0) / 2.0)
                odlev[oi] = 1 if abs(ns - 0.5) < 1e-9 else (-1 if abs(ns - 2.0) < 1e-9 else 0)

        n_act, is_lap = max_sl - min_sl + 1, isinstance(dmk_kernel, LaplaceDMKKernel)
        fm = np.empty((n_act, n_orb, self.n_q, self.n_q), bdt)
        fmn, fen = np.empty((n_act, self.n_q), bdt), np.zeros((n_act, self.n_q), bdt)
        w1 = 0.5 * np.polynomial.legendre.leggauss(q_ord)[1]
        wu = np.prod(np.stack(np.meshgrid(*([w1] * dim), indexing="ij"), 0), 0).ravel().astype(np.float64)
        wt0 = (t0_ext**dim) * wu
        for li, ls in enumerate(range(min_sl, max_sl + 1)):
            bs = r_ext * (0.5**ls)
            rat, ws = bs / t0_ext, (bs**dim) * wu
            if len(tbls) > 1:
                ti = ls - t0_lev
                if ti < 0 or ti >= len(tbls) or abs(float(tbls[ti].source_box_extent) - bs) > 1e-12 * bs:
                    raise ValueError(f"near_field_table mismatch for active leaf level {ls} (extent {bs})")
                tg, es = raw_o.canonical_matrices[ti].astype(bdt, copy=True), raw_o.exterior_mode_nmlz[ti].astype(bdt, copy=True)
            elif is_lap:
                tg = raw_o.canonical_matrices[0].astype(bdt, copy=True) * (rat**2)
                if dim == 2 and rat != 1.0:
                    tg = tg + ((-0.5 / math.pi) * (rat**2) * math.log(rat)) * wt0[None, :, None]
                es = raw_o.exterior_mode_nmlz[0].astype(bdt, copy=True) * (rat**2)
            else:
                if abs(rat - 1.0) > 1e-12:
                    raise ValueError(f"Single near_field_table extent {t0_ext} != active leaf extent {bs}; pass per-level list.")
                tg, es = raw_o.canonical_matrices[0].astype(bdt, copy=True), raw_o.exterior_mode_nmlz[0].astype(bdt, copy=True)
            fmn[li] = ws.astype(bdt)
            if self.potential_kind == 2:
                fen[li] = es / ws
            for oi, c0 in enumerate(ccases.tolist()):
                dx = (rat * (tg_r[:, int(c0), :].T[None, :, :] - ys_r[:, None, :])).transpose(2, 0, 1)
                sig = sigs[min(ls + max(int(odlev[oi]), 0), max_tl)]
                fm[li, oi] = tg[oi] / ws[:, None] - np.asarray(dmk_kernel.eval_smooth(np.ascontiguousarray(dx.reshape(dim, -1)), sig), bdt).reshape(self.n_q, self.n_q)
        if self.eval_dtype != bdt:
            fm, fmn, fen = (np.ascontiguousarray(a.astype(self.eval_dtype)) for a in (fm, fmn, fen))
        self.orbit_data, self.orbit_dev, self.list1_plan = tl1._finalize_fused_list1_orbit_plan(
            queue, tree, raw_o, th, fused_mats=fm, fused_mode_nmlz=fmn, fused_ext_nmlz=fen,
            n_q=self.n_q, dim=dim, root_extent=r_ext, potential_kind=self.potential_kind,
            case_encoding_bias=case_encoding_bias, caller="VolumeDMKList1Evaluator",
        )

    def _active_tf(self, solver: DMKBoxTreeSolver) -> str:
        atf = getattr(solver, "_active_transform", None)
        return self.transform if self.transform != "auto" else (solver.transform if atf is None else atf)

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
    tbls = _require_tables_opencl()[1]._normalize_table_list(near_field_table)
    q_ord = int(tbls[0].quad_order) if quad_order is None else int(quad_order)
    if plan is None:
        plan = select_dmk_parameters(dmk_kernel.dim, dmk_kernel, float(tree.root_extent), int(np.max(tree.box_levels.get(queue))), eps=eps)
    dev = getattr(queue, "device", None)
    hf16 = device_has_native_fp16(dev, backend="opencl") if precision == "auto" else device_supports_fp16(dev)
    prec = resolve_precision(precision, eps=float(getattr(plan, "eps", eps)), has_fp16=hf16, dtype=dtype if precision is None else None, is_complex=bool(dmk_kernel.is_complex), policy=precision_policy)
    ldt = (np.complex128 if dmk_kernel.is_complex else np.float64) if prec.resolved in ("fp64", "mixed") else (np.complex64 if dmk_kernel.is_complex else np.float32)
    le = VolumeDMKList1Evaluator(queue, tree, trav, dmk_kernel, plan, tbls, quad_order=q_ord, potential_kind=potential_kind, transform="auto", case_encoding_bias=case_encoding_bias, dtype=ldt)
    return DMKBoxTreeSolver(queue, tree, dmk_kernel, plan, trav=trav, q_order=q_ord, dtype=dtype, precision=precision, precision_policy=precision_policy, return_work_dtype=return_work_dtype, trace_precision=trace_precision, transform=transform, local_evaluator=le, max_workspace_bytes=max_workspace_bytes)
