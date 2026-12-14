# SPDX-License-Identifier: MIT
"""Volume-integral List 1 bridge for :class:`~volumential.dmk.solver.DMKBoxTreeSolver`.

Connects Volumential's precomputed symmetry-reduced
:class:`~volumential.nearfield_potential_table.NearFieldInteractionTable`
tables (single-level scale-invariant tables or per-level / windowed RKE tables)
to :class:`~volumential.dmk.solver.DMKBoxTreeSolver` via the portable transformed
Loopy canonical-orbit kernel in :mod:`volumential.wranglers.list1_gemm`.

For a volume potential

.. math::

    u(\\mathbf{x}) = \\int_\\Omega G(\\mathbf{x} - \\mathbf{y}) f(\\mathbf{y})
        \\, d\\mathbf{y},

the DMK smooth multilevel pass evaluates

.. math::

    u_{\\mathrm{smooth}}(\\mathbf{x}_t)
    = \\sum_{B_s \\notin \\mathrm{List1}(B_t)} \\sum_{s \\in B_s}
        G(\\mathbf{x}_t - \\mathbf{y}_s) w_s f_s
    + \\sum_{B_s \\in \\mathrm{List1}(B_t)} \\sum_{s \\in B_s}
        W_{\\sigma_{\\max(\\ell_t, \\ell_s)}}(\\mathbf{x}_t - \\mathbf{y}_s)
        w_s f_s.

On every List 1 pair :math:`(B_t, B_s)`, :class:`VolumeDMKList1Evaluator`
fuses the exact volume-quadrature table :math:`T^{(G)}` with the smooth
subtraction :math:`-W_\\sigma` into canonical-orbit matrices

.. math::

    \\tilde{M}^{\\mathrm{DMK}}_{\\ell_s, c_0}[s, t]
    = \\frac{T^{(G)}_{\\ell_s, c_0}[s, t]}{w_s}
      - W_{\\sigma_{\\max(\\ell_t, \\ell_s)}}(\\mathbf{x}_t - \\mathbf{y}_s),

and accumulates :math:`\\sum_s \\tilde{M}^{\\mathrm{DMK}}[s, t] (w_s f_s)`
directly into ``out_pot_dev`` on the OpenCL device in a single transformed
Loopy kernel launch (CPU or GPU).  Because Gauss-Legendre quadrature weights
and isotropic smooth kernels :math:`W_\\sigma` share the full hyperoctahedral
symmetry of :math:`T^{(G)}`, the fused correction preserves the exact
canonical-orbit structure of Volumential's near-field tables while cancelling
the discrete quadrature error of :math:`W_\\sigma` on List 1 identically.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from typing import Any

import numpy as np

import pyopencl as cl
import pyopencl.array as cla

from volumential.dmk.kernels import (
    DMKKernel,
    HelmholtzDMKKernel,
    LaplaceDMKKernel,
    YukawaDMKKernel,
)
from volumential.dmk.solver import DMKBoxTreeSolver, _resolve_plan_sigma
from volumential.dmk.splitting import DMKPlanSpec, select_dmk_parameters
from volumential.nearfield_potential_table import NearFieldInteractionTable
from volumential.wranglers.box_layout import _compute_box_local_ids
from volumential.wranglers.list1_gemm import (
    GroupedOrbitMatrices,
    build_grouped_orbit_matrices,
    build_list1_loopy_plan,
    execute_list1_loopy,
    upload_grouped_orbit_matrices,
)
from volumential.wranglers.table_data import _prepare_table_data_and_entry_map


def _normalize_table_list(
    near_field_table: NearFieldInteractionTable | Sequence[NearFieldInteractionTable],
) -> list[NearFieldInteractionTable]:
    """Normalize a single table or sequence of tables into a non-empty list."""
    if isinstance(near_field_table, NearFieldInteractionTable):
        return [near_field_table]
    tables = list(near_field_table)
    if not tables:
        raise ValueError("near_field_table cannot be empty")
    for tbl in tables:
        if not isinstance(tbl, NearFieldInteractionTable):
            raise TypeError(
                "near_field_table entries must be NearFieldInteractionTable instances, "
                f"got {type(tbl).__name__}"
            )
    return tables


def _unpack_raw_orbit_matrices(
    tables: list[NearFieldInteractionTable],
    eval_dtype: np.dtype,
) -> GroupedOrbitMatrices:
    """Unpack canonical-orbit matrices from *tables* into host arrays."""
    table0 = tables[0]
    distinct_numbers = {
        int(cvc) for vec in table0.interaction_case_vecs for cvc in vec
    }
    lo = min(distinct_numbers)
    hi = max(distinct_numbers)
    base = hi - lo + 1
    shift = -lo

    (
        table_data_combined,
        mode_nmlz_combined,
        exterior_mode_nmlz_combined,
        table_entry_ids,
        table_entry_scales,
        reconstruction_info,
    ) = _prepare_table_data_and_entry_map(tables)

    if table_data_combined.dtype != eval_dtype:
        table_data_combined = table_data_combined.astype(eval_dtype)
    if mode_nmlz_combined.dtype != eval_dtype:
        mode_nmlz_combined = mode_nmlz_combined.astype(eval_dtype)
    if exterior_mode_nmlz_combined.dtype != eval_dtype:
        exterior_mode_nmlz_combined = exterior_mode_nmlz_combined.astype(eval_dtype)

    symmetry_maps = None
    if reconstruction_info["kind"] == "dense":
        raw_sym = table0._get_online_symmetry_maps()
        mode_case_scale = raw_sym.get("mode_case_scale")
        if mode_case_scale is None:
            mode_case_scale = np.ones(
                (table0.n_q_points, table0.n_cases), dtype=eval_dtype
            )
        elif mode_case_scale.dtype != eval_dtype:
            mode_case_scale = mode_case_scale.astype(eval_dtype)
        if table_entry_scales.dtype != eval_dtype:
            table_entry_scales = table_entry_scales.astype(eval_dtype)
        symmetry_maps = {
            "mode_qpoint_map": np.asarray(raw_sym["mode_qpoint_map"], dtype=np.int32),
            "mode_case_map": np.asarray(raw_sym["mode_case_map"], dtype=np.int32),
            "mode_case_scale": np.asarray(mode_case_scale, dtype=eval_dtype),
        }

    return build_grouped_orbit_matrices(
        table0=table0,
        table_data_combined=table_data_combined,
        mode_nmlz_combined=mode_nmlz_combined,
        exterior_mode_nmlz_combined=exterior_mode_nmlz_combined,
        reconstruction_info=reconstruction_info,
        table_entry_ids=table_entry_ids,
        table_entry_scales=table_entry_scales,
        symmetry_maps=symmetry_maps,
        base=base,
        shift=shift,
    )


def _extract_table_kernel_provenance(
    table: NearFieldInteractionTable,
) -> tuple[str | None, dict[str, float]]:
    """Extract ``(kernel_family, param_dict)`` provenance from *table*."""
    family = getattr(table, "_table_cache_request_kernel_type", None)
    params: dict[str, float] = {}

    raw_params = getattr(table, "_table_kernel_parameters", None)
    if isinstance(raw_params, dict):
        for key, val in raw_params.items():
            params[str(key)] = float(val)

    kfunc = getattr(table, "kernel_func", None)
    if kfunc is not None:
        if family is None:
            sknl = getattr(kfunc, "_sumpy_knl", None)
            if sknl is not None:
                cname = type(sknl).__name__
                if cname.endswith("Kernel"):
                    family = cname[: -len("Kernel")]
        kf_params = getattr(kfunc, "_parameter_values", None)
        if isinstance(kf_params, dict):
            for key, val in kf_params.items():
                params.setdefault(str(key), float(val))

    return (str(family) if family is not None else None), params


def _validate_table_kernel_match(
    tables: list[NearFieldInteractionTable],
    dmk_kernel: DMKKernel,
) -> None:
    """Verify every table in *tables* represents the same operator as *dmk_kernel*."""
    expected_family: str | None = None
    expected_param: tuple[str, float] | None = None
    if isinstance(dmk_kernel, LaplaceDMKKernel):
        expected_family = "Laplace"
    elif isinstance(dmk_kernel, YukawaDMKKernel):
        expected_family = "Yukawa"
        expected_param = ("lam", float(dmk_kernel.lam))
    elif isinstance(dmk_kernel, HelmholtzDMKKernel):
        expected_family = "Helmholtz"
        expected_param = ("k", float(dmk_kernel.k))

    for idx, tbl in enumerate(tables):
        tbl_dtype = np.dtype(getattr(tbl, "dtype", np.float64))
        if dmk_kernel.is_complex and tbl_dtype.kind != "c":
            raise ValueError(
                f"near_field_table[{idx}] has real dtype {tbl_dtype} for "
                f"complex kernel {type(dmk_kernel).__name__}"
            )
        if not dmk_kernel.is_complex and tbl_dtype.kind == "c":
            raise ValueError(
                f"near_field_table[{idx}] has complex dtype {tbl_dtype} for "
                f"real kernel {type(dmk_kernel).__name__}"
            )

        if expected_family is None:
            continue

        tbl_family, tbl_params = _extract_table_kernel_provenance(tbl)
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
    active source leaf level and uploads them once to the OpenCL device.  During
    :meth:`~volumential.dmk.solver.DMKBoxTreeSolver.evaluate`, calling this object
    executes a single transformed Loopy canonical-orbit pass (CPU or GPU) that
    replaces the smooth DMK point sum on List 1 with the exact precomputed volume
    integral.

    Parameters
    ----------
    queue:
        PyOpenCL command queue.
    tree:
        Device :class:`boxtree.Tree` whose leaf boxes coincide with the volume
        quadrature cells.
    trav:
        :class:`boxtree.traversal.FMMTraversalInfo` for *tree*.
    dmk_kernel:
        Scalar isotropic :class:`~volumential.dmk.kernels.DMKKernel` (e.g.,
        :class:`~volumential.dmk.kernels.LaplaceDMKKernel`,
        :class:`~volumential.dmk.kernels.YukawaDMKKernel`, or
        :class:`~volumential.dmk.kernels.HelmholtzDMKKernel`).
    plan:
        :class:`~volumential.dmk.splitting.DMKPlanSpec` matching the parent
        :class:`~volumential.dmk.solver.DMKBoxTreeSolver`.
    near_field_table:
        Single built
        :class:`~volumential.nearfield_potential_table.NearFieldInteractionTable`
        (scale-invariant Laplace, or uniform-level parameterized kernel) or
        coarsest-first list of per-level tables.
    quad_order:
        Optional quadrature order per axis; inferred from *near_field_table*
        when omitted.
    potential_kind:
        ``1`` (default) for standard volume potentials or ``2`` for exterior-
        normalized potentials.
    transform:
        Loopy transform kind: ``"auto"`` (inherit solver's active transform),
        ``"cpu"``, or ``"gpu"``.
    case_encoding_bias:
        Rounding bias matching Volumential's List 1 case encoder.
    """

    def __init__(
        self,
        queue: cl.CommandQueue,
        tree: Any,
        trav: Any,
        dmk_kernel: DMKKernel,
        plan: Any,
        near_field_table: (
            NearFieldInteractionTable | Sequence[NearFieldInteractionTable]
        ),
        *,
        quad_order: int | None = None,
        potential_kind: int = 1,
        transform: str = "auto",
        case_encoding_bias: float = 1e-4,
    ) -> None:
        if dmk_kernel.n_in != 1 or dmk_kernel.n_out != 1:
            raise ValueError(
                "VolumeDMKList1Evaluator currently supports scalar isotropic DMK "
                f"kernels (n_in=1, n_out=1); got n_in={dmk_kernel.n_in}, "
                f"n_out={dmk_kernel.n_out}"
            )
        if not hasattr(dmk_kernel, "eval_smooth"):
            raise TypeError(
                f"{type(dmk_kernel).__name__} must implement eval_smooth(dx, sigma)"
            )
        if potential_kind not in (1, 2):
            raise ValueError(
                f"potential_kind must be 1 or 2, got {potential_kind!r}"
            )
        if transform not in ("auto", "cpu", "gpu"):
            raise ValueError(
                f"unknown transform={transform!r}; expected 'auto', 'cpu', or 'gpu'"
            )

        tables = _normalize_table_list(near_field_table)
        table0 = tables[0]
        dim = int(dmk_kernel.dim)
        if int(table0.dim) != dim:
            raise ValueError(
                f"near_field_table dim ({table0.dim}) != dmk_kernel dim ({dim})"
            )
        q_order = int(table0.quad_order) if quad_order is None else int(quad_order)
        table0_extent = float(table0.source_box_extent)
        for idx, tbl in enumerate(tables):
            if not tbl.is_built:
                raise RuntimeError(
                    "NearFieldInteractionTable must be built before passing to "
                    "VolumeDMKList1Evaluator"
                )
            if int(tbl.dim) != dim or int(tbl.quad_order) != q_order:
                raise ValueError(
                    f"near_field_table[{idx}] has dim={tbl.dim}, "
                    f"quad_order={tbl.quad_order}; expected dim={dim}, "
                    f"quad_order={q_order}"
                )
            expected_ext = table0_extent * (0.5**idx)
            if abs(float(tbl.source_box_extent) - expected_ext) > 1e-12 * max(
                expected_ext, 1.0
            ):
                raise ValueError(
                    f"near_field_table[{idx}] extent {tbl.source_box_extent} != "
                    f"expected dyadic extent {expected_ext}"
                )

        _validate_table_kernel_match(tables, dmk_kernel)

        if potential_kind == 2:
            for idx, tbl in enumerate(tables):
                ext_vals = np.asarray(tbl.kernel_exterior_normalizers)
                if (
                    ext_vals.shape != (tbl.n_q_points,)
                    or not np.all(np.isfinite(ext_vals))
                    or np.any(ext_vals.imag != 0)
                    or np.any(ext_vals.real <= 0)
                ):
                    raise ValueError(
                        f"near_field_table[{idx}] requires finite, real, positive "
                        "kernel_exterior_normalizers at every target for "
                        "potential_kind=2; call build_kernel_exterior_normalizer_table"
                    )

        self.queue = queue
        self.dim = dim
        self.quad_order = q_order
        self.n_q = int(table0.n_q_points)
        self.potential_kind = int(potential_kind)
        self.transform = transform
        self.dmk_kernel = dmk_kernel
        self.eval_dtype = np.dtype(
            np.complex128 if dmk_kernel.is_complex else np.float64
        )

        # Unpack canonical orbits from the precomputed tables
        raw_orbit = _unpack_raw_orbit_matrices(tables, self.eval_dtype)
        canon_cases = raw_orbit.canon_cases
        assert canon_cases is not None

        # Extract tree/traversal arrays on host once at setup
        root_extent = float(tree.root_extent)
        box_levels = np.asarray(tree.box_levels.get(queue), dtype=np.int32)
        box_centers = np.asarray(tree.box_centers.get(queue), dtype=np.float64)
        box_target_starts = np.asarray(
            tree.box_target_starts.get(queue), dtype=np.int64
        )
        raw_counts = np.asarray(
            tree.box_target_counts_nonchild.get(queue), dtype=np.int32
        )
        aligned_nboxes = int(box_centers.shape[1])
        counts_nonchild = np.zeros(aligned_nboxes, dtype=np.int32)
        counts_nonchild[: len(raw_counts)] = raw_counts

        target_boxes = np.asarray(trav.target_boxes.get(queue), dtype=np.int32)
        starts = np.asarray(
            trav.neighbor_source_boxes_starts.get(queue), dtype=np.int64
        )
        lists = np.asarray(trav.neighbor_source_boxes_lists.get(queue), dtype=np.int32)

        # Identify active source leaf level range
        active_src_boxes = (
            lists[counts_nonchild[lists] > 0]
            if lists.size
            else target_boxes[counts_nonchild[target_boxes] > 0]
        )
        max_tree_lev = int(np.max(box_levels)) if box_levels.size else 0
        if active_src_boxes.size:
            min_src_lev = int(np.min(box_levels[active_src_boxes]))
            max_src_lev = int(np.max(box_levels[active_src_boxes]))
        else:
            min_src_lev = max_tree_lev
            max_src_lev = max_tree_lev

        table_starting_level = int(
            round(math.log2(root_extent / table0_extent))
        )
        sigma_levels = [
            _resolve_plan_sigma(plan, lev, root_extent * (0.5**lev))
            for lev in range(max_tree_lev + 1)
        ]

        # Canonical reference source & target coordinates at table0_extent
        y_s_ref = np.asarray(table0.q_points, dtype=np.float64)  # (n_q, dim)
        case_target_pts_ref = np.asarray(
            table0._get_case_target_points(), dtype=np.float64
        )  # (dim, n_cases, n_q)

        # Level offset Delta_ell = ell_t - ell_s for every canonical orbit
        n_orbits = int(len(canon_cases))
        orbit_delta_lev = np.empty(n_orbits, dtype=np.int32)
        for o_idx, c0_raw in enumerate(canon_cases.tolist()):
            cvec = np.asarray(table0.interaction_case_vecs[int(c0_raw)], dtype=np.float64)
            if int(np.max(np.abs(cvec))) == 0:
                new_size = 1.0
            else:
                new_size = float(np.max(np.abs(cvec) - 2.0) / 2.0)
            if abs(new_size - 0.5) < 1e-9:
                orbit_delta_lev[o_idx] = 1
            elif abs(new_size - 2.0) < 1e-9:
                orbit_delta_lev[o_idx] = -1
            else:
                orbit_delta_lev[o_idx] = 0

        # Build fused DMK canonical matrices per active source leaf level
        n_active_levs = max_src_lev - min_src_lev + 1
        fused_mats = np.empty(
            (n_active_levs, n_orbits, self.n_q, self.n_q), dtype=self.eval_dtype
        )
        fused_mode_nmlz = np.empty(
            (n_active_levs, self.n_q), dtype=self.eval_dtype
        )
        fused_ext_nmlz = np.zeros(
            (n_active_levs, self.n_q), dtype=self.eval_dtype
        )

        is_laplace = isinstance(dmk_kernel, LaplaceDMKKernel)
        # Exact tensor-product Gauss-Legendre weights on the unit box [-0.5, 0.5]^dim
        # matching table0.q_points (indexing="ij"). NearFieldInteractionTable only
        # populates mode_normalizers in 2D, so computing from leggauss works in 2D/3D.
        _, gl_w = np.polynomial.legendre.leggauss(q_order)
        w_1d_unit = 0.5 * gl_w
        w_unit = np.prod(
            np.stack(np.meshgrid(*([w_1d_unit] * dim), indexing="ij"), axis=0),
            axis=0,
        ).ravel().astype(np.float64)
        w_table0_ref = (table0_extent**dim) * w_unit

        for lev_idx, ell_s in enumerate(range(min_src_lev, max_src_lev + 1)):
            b_s = root_extent * (0.5**ell_s)
            ratio = b_s / table0_extent
            w_s = (b_s**dim) * w_unit

            if len(tables) > 1:
                t_idx = ell_s - table_starting_level
                if t_idx < 0 or t_idx >= len(tables):
                    raise ValueError(
                        f"near_field_table covers levels "
                        f"[{table_starting_level}, {table_starting_level + len(tables) - 1}], "
                        f"missing active leaf level {ell_s}"
                    )
                if abs(float(tables[t_idx].source_box_extent) - b_s) > 1e-12 * b_s:
                    raise ValueError(
                        f"near_field_table[{t_idx}] extent "
                        f"{tables[t_idx].source_box_extent} != box extent {b_s}"
                    )
                t_g = raw_orbit.canonical_matrices[t_idx].astype(
                    self.eval_dtype, copy=True
                )
                ext_s = raw_orbit.exterior_mode_nmlz[t_idx].astype(
                    self.eval_dtype, copy=True
                )
            else:
                if is_laplace:
                    t_g = raw_orbit.canonical_matrices[0].astype(
                        self.eval_dtype, copy=True
                    ) * (ratio**2)
                    if dim == 2 and ratio != 1.0:
                        disp = (-0.5 / math.pi) * (ratio**2) * math.log(ratio)
                        t_g = t_g + disp * w_table0_ref[None, :, None]
                    ext_s = raw_orbit.exterior_mode_nmlz[0].astype(
                        self.eval_dtype, copy=True
                    ) * (ratio**2)
                else:
                    if abs(ratio - 1.0) > 1e-12:
                        raise ValueError(
                            f"Single near_field_table for {type(dmk_kernel).__name__} "
                            f"was built at source_box_extent={table0_extent}, which "
                            f"does not match active leaf extent {b_s} (level {ell_s}). "
                            "Pass a per-level list of tables covering all leaf levels."
                        )
                    t_g = raw_orbit.canonical_matrices[0].astype(
                        self.eval_dtype, copy=True
                    )
                    ext_s = raw_orbit.exterior_mode_nmlz[0].astype(
                        self.eval_dtype, copy=True
                    )

            fused_mode_nmlz[lev_idx] = w_s.astype(self.eval_dtype)
            if self.potential_kind == 2:
                fused_ext_nmlz[lev_idx] = ext_s / w_s

            for o_idx, c0_raw in enumerate(canon_cases.tolist()):
                c0 = int(c0_raw)
                # (n_q, dim) target nodes for canonical case c0 at table0_extent
                x_t_ref = case_target_pts_ref[:, c0, :].T
                # Displacements (dim, s, t) scaled to level ell_s
                dx_st = (
                    ratio * (x_t_ref[None, :, :] - y_s_ref[:, None, :])
                ).transpose(2, 0, 1)
                ell_max = min(
                    ell_s + max(int(orbit_delta_lev[o_idx]), 0), max_tree_lev
                )
                sigma = sigma_levels[ell_max]
                w_smooth = np.asarray(
                    dmk_kernel.eval_smooth(
                        np.ascontiguousarray(dx_st.reshape(dim, -1)), sigma
                    ),
                    dtype=self.eval_dtype,
                ).reshape(self.n_q, self.n_q)
                fused_mats[lev_idx, o_idx] = t_g[o_idx] / w_s[:, None] - w_smooth

        self.orbit_data = GroupedOrbitMatrices(
            canonical_matrices=np.ascontiguousarray(fused_mats),
            case_to_orbit=raw_orbit.case_to_orbit,
            case_fwd_perm=raw_orbit.case_fwd_perm,
            case_inv_perm=raw_orbit.case_inv_perm,
            case_sign=raw_orbit.case_sign,
            mode_nmlz=np.ascontiguousarray(fused_mode_nmlz),
            exterior_mode_nmlz=np.ascontiguousarray(fused_ext_nmlz),
            case_indices=raw_orbit.case_indices,
            encoding_base=raw_orbit.encoding_base,
            encoding_shift=raw_orbit.encoding_shift,
            n_q_points=self.n_q,
            n_tables=n_active_levs,
            dim=dim,
            canon_cases=canon_cases,
        )
        self.orbit_dev = upload_grouped_orbit_matrices(queue, self.orbit_data)

        particle_local_ids = _compute_box_local_ids(queue, tree, self.n_q)
        list1_plan = build_list1_loopy_plan(
            queue=queue,
            orbit_data=self.orbit_data,
            box_centers=box_centers,
            box_levels=box_levels,
            box_target_starts=box_target_starts,
            box_target_counts=counts_nonchild,
            particle_local_ids=np.asarray(
                particle_local_ids.get(queue), dtype=np.int32
            ),
            target_boxes=target_boxes,
            neighbor_source_boxes_starts=starts,
            neighbor_source_boxes_lists=lists,
            root_extent=root_extent,
            table_root_extent=root_extent * (0.5**min_src_lev),
            table_starting_level=min_src_lev,
            case_encoding_bias=float(case_encoding_bias),
            scaling_power=0,
            has_log_disp=False,
            per_level_tables=True,
            potential_kind=self.potential_kind,
        )
        if list1_plan is None:
            raise ValueError(
                "VolumeDMKList1Evaluator requires every non-empty leaf box to hold "
                f"exactly {self.n_q} quadrature nodes"
            )
        self.list1_plan = list1_plan

    def __call__(
        self,
        solver: DMKBoxTreeSolver,
        weighted_charges_dev: cla.Array,
        out_pot_dev: cla.Array,
        queue: cl.CommandQueue,
    ) -> cl.Event:
        """Accumulate the fused List 1 volume correction into *out_pot_dev* on device."""
        active_tf = getattr(solver, "_active_transform", None)
        tf = (
            self.transform
            if self.transform != "auto"
            else (solver.transform if active_tf is None else active_tf)
        )
        n_pts = int(solver.n_pts)
        q_1d = weighted_charges_dev.reshape(n_pts)
        out_1d = out_pot_dev.reshape(n_pts)
        _, evt = execute_list1_loopy(
            wrangler=self,
            queue=queue,
            orbit_data=self.orbit_data,
            orbit_dev=self.orbit_dev,
            plan=self.list1_plan,
            mode_coefs=q_1d,
            out_pot=out_1d,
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
    near_field_table: (
        NearFieldInteractionTable | Sequence[NearFieldInteractionTable]
    ),
    *,
    eps: float = 1e-9,
    plan: DMKPlanSpec | None = None,
    quad_order: int | None = None,
    potential_kind: int = 1,
    transform: str = "auto",
    dtype: Any = np.float64,
    case_encoding_bias: float = 1e-4,
    max_workspace_bytes: int = 256 << 20,
) -> DMKBoxTreeSolver:
    """Build a volume-integral :class:`~volumential.dmk.solver.DMKBoxTreeSolver`
    wired to *near_field_table*.

    Selects multilevel DMK parameters via
    :func:`~volumential.dmk.splitting.select_dmk_parameters` when *plan* is not
    supplied, attaches a :class:`VolumeDMKList1Evaluator`, and returns a
    ready-to-evaluate :class:`~volumential.dmk.solver.DMKBoxTreeSolver`.

    Parameters
    ----------
    queue:
        PyOpenCL command queue.
    tree:
        Device :class:`boxtree.Tree` built from the volume mesh.
    trav:
        :class:`boxtree.traversal.FMMTraversalInfo` for *tree*.
    dmk_kernel:
        Scalar isotropic :class:`~volumential.dmk.kernels.DMKKernel`.
    near_field_table:
        Single built
        :class:`~volumential.nearfield_potential_table.NearFieldInteractionTable`
        or coarsest-first list of per-level tables.
    eps:
        Target DMK tolerance used when *plan* is ``None``.
    plan:
        Optional pre-selected :class:`~volumential.dmk.splitting.DMKPlanSpec`.
    quad_order:
        Optional quadrature order per axis; inferred from *near_field_table*.
    potential_kind:
        ``1`` (default) for standard volume potentials or ``2`` for exterior-
        normalized potentials.
    transform:
        Loopy transform kind (``"auto"``, ``"cpu"``, or ``"gpu"``).
    dtype:
        Base real precision (``np.float64`` or ``np.float32``).
    case_encoding_bias:
        Rounding bias for Volumential's List 1 case encoder.
    max_workspace_bytes:
        Soft cap (bytes, default 256 MiB) for temporary leaf-streaming chunks
        and plane-wave slab/chunk buffers on device.

    Returns
    -------
    DMKBoxTreeSolver
        Configured volume-potential DMK solver.
    """
    tables = _normalize_table_list(near_field_table)
    q_order = int(tables[0].quad_order) if quad_order is None else int(quad_order)
    if plan is None:
        max_lev = int(np.max(tree.box_levels.get(queue)))
        plan = select_dmk_parameters(
            dmk_kernel.dim,
            dmk_kernel,
            float(tree.root_extent),
            max_lev,
            eps=eps,
        )
    local_eval = VolumeDMKList1Evaluator(
        queue,
        tree,
        trav,
        dmk_kernel,
        plan,
        tables,
        quad_order=q_order,
        potential_kind=potential_kind,
        transform="auto",
        case_encoding_bias=case_encoding_bias,
    )
    return DMKBoxTreeSolver(
        queue,
        tree,
        dmk_kernel,
        plan,
        trav=trav,
        q_order=q_order,
        dtype=dtype,
        transform=transform,
        local_evaluator=local_eval,
        max_workspace_bytes=max_workspace_bytes,
    )
