# SPDX-License-Identifier: MIT
"""Fused point-quadrature List 1 correction operator for hybrid FMM/DMK engines.

Validates near-field table lists, extracts host tree metadata once per traversal,
finalizes fused canonical-orbit plans, and implements
:class:`FusedPointQuadList1Correction`.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Sequence
from typing import TYPE_CHECKING, Any

import numpy as np

from volumential._runtime.device import to_host
from volumential.tables.list1._execute import (
    build_list1_loopy_plan,
    execute_list1_loopy,
)
from volumential.tables.list1._orbits import (
    GroupedOrbitDeviceData,
    GroupedOrbitMatrices,
    List1CanonicalCSRPlan,
    upload_grouped_orbit_matrices,
)
from volumential.tables.table import (
    NearFieldInteractionTable,
    _normalize_table_list,
    _unpack_raw_orbit_matrices,
)


if TYPE_CHECKING:
    import pyopencl as cl
    import pyopencl.array


# {{{ Fused point-quadrature List 1 correction


def _validate_near_field_tables(
    near_field_table: NearFieldInteractionTable | Sequence[NearFieldInteractionTable],
    *,
    quad_order: int | None,
    potential_kind: int,
    caller: str,
) -> tuple[list[NearFieldInteractionTable], int, int, float]:
    """Validate normalized near-field tables and return ``(tables, dim, q_order, ext0)``."""
    tables = _normalize_table_list(near_field_table)
    table0 = tables[0]
    dim = int(table0.dim)
    q_order = int(table0.quad_order) if quad_order is None else int(quad_order)
    table0_extent = float(table0.source_box_extent)
    for idx, tbl in enumerate(tables):
        if not tbl.is_built:
            raise RuntimeError(
                f"NearFieldInteractionTable must be built before passing to {caller}"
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
    return tables, dim, q_order, table0_extent


def _extract_list1_tree_host(
    queue: cl.CommandQueue, tree: Any, trav: Any
) -> dict[str, Any]:
    """Extract List 1 tree/traversal host arrays and active source level bounds."""
    box_levels = to_host(queue, tree.box_levels).astype(np.int32)
    box_centers = to_host(queue, tree.box_centers).astype(np.float64)
    box_target_starts = to_host(queue, tree.box_target_starts).astype(np.int64)
    raw_counts = to_host(queue, tree.box_target_counts_nonchild).astype(np.int32)
    counts_nonchild = np.zeros(int(box_centers.shape[1]), dtype=np.int32)
    counts_nonchild[: len(raw_counts)] = raw_counts

    target_boxes = to_host(queue, trav.target_boxes).astype(np.int32)
    starts = to_host(queue, trav.neighbor_source_boxes_starts).astype(np.int64)
    lists = to_host(queue, trav.neighbor_source_boxes_lists).astype(np.int32)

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
    return {
        "box_levels": box_levels,
        "box_centers": box_centers,
        "box_target_starts": box_target_starts,
        "raw_counts": raw_counts,
        "counts_nonchild": counts_nonchild,
        "target_boxes": target_boxes,
        "starts": starts,
        "lists": lists,
        "max_tree_lev": max_tree_lev,
        "min_src_lev": min_src_lev,
        "max_src_lev": max_src_lev,
    }


def _finalize_fused_list1_orbit_plan(
    queue: cl.CommandQueue,
    tree: Any,
    raw_orbit: GroupedOrbitMatrices,
    th: dict[str, Any],
    *,
    fused_mats: np.ndarray,
    fused_mode_nmlz: np.ndarray,
    fused_ext_nmlz: np.ndarray,
    n_q: int,
    dim: int,
    root_extent: float,
    potential_kind: int,
    case_encoding_bias: float,
    caller: str,
) -> tuple[GroupedOrbitMatrices, GroupedOrbitDeviceData, List1CanonicalCSRPlan]:
    """Pack fused per-level canonical matrices, upload to device, and build the CSR plan."""
    min_src_lev = int(th["min_src_lev"])
    orbit_data = GroupedOrbitMatrices(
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
        n_q_points=n_q,
        n_tables=int(fused_mats.shape[0]),
        dim=dim,
        canon_cases=raw_orbit.canon_cases,
    )
    from volumential.mesh.meshgen import _compute_box_local_ids

    orbit_dev = upload_grouped_orbit_matrices(queue, orbit_data)
    particle_local_ids = _compute_box_local_ids(queue, tree, n_q)
    list1_plan = build_list1_loopy_plan(
        queue=queue,
        orbit_data=orbit_data,
        box_centers=th["box_centers"],
        box_levels=th["box_levels"],
        box_target_starts=th["box_target_starts"],
        box_target_counts=th["counts_nonchild"],
        particle_local_ids=np.asarray(particle_local_ids.get(queue), dtype=np.int32),
        target_boxes=th["target_boxes"],
        neighbor_source_boxes_starts=th["starts"],
        neighbor_source_boxes_lists=th["lists"],
        root_extent=root_extent,
        table_root_extent=root_extent * (0.5**min_src_lev),
        table_starting_level=min_src_lev,
        case_encoding_bias=float(case_encoding_bias),
        scaling_power=0,
        has_log_disp=False,
        per_level_tables=True,
        potential_kind=potential_kind,
    )
    if list1_plan is None:
        raise ValueError(
            f"{caller} requires every non-empty leaf box to hold "
            f"exactly {n_q} quadrature nodes"
        )
    return orbit_data, orbit_dev, list1_plan


class FusedPointQuadList1Correction:
    """Portable device-resident fused ``(M_vol - M_pt_quad)`` Loopy List 1 corrector.

    Shared by :class:`~volumential.fmm.flatiron.FlatironFMMVolumeSolver` and
    :class:`~volumential.dmk.pydmk_backend.PyDMKVolumeSolver`.  Precomputes, for
    every active source leaf level and every canonical List 1 orbit, the exact
    difference between Volumential's singular volume integral matrix and the
    punctured Gauss--Legendre point-quadrature matrix:

    .. math::

        M^{\\mathrm{corr}}_{\\ell_s, c_0}[s, t]
        = T^{(G)}_{\\ell_s, c_0}[s, t]
          - \\begin{cases}
              0 & \\text{self box and } s = t, \\\\
              G(\\mathbf{x}_t - \\mathbf{y}_s) w_s & \\text{otherwise},
            \\end{cases}

    and applies it on device in a single transformed Loopy pass via
    :func:`execute_list1_loopy`.
    """

    def __init__(
        self,
        queue: cl.CommandQueue,
        tree: Any,
        trav: Any,
        near_field_table: (
            NearFieldInteractionTable | Sequence[NearFieldInteractionTable]
        ),
        eval_kernel_fn: Callable[[np.ndarray], np.ndarray],
        *,
        eval_dtype: np.dtype,
        scale_rule: str = "none",
        scaling_power: float = 2.0,
        log_coeff: float = 0.0,
        quad_order: int | None = None,
        potential_kind: int = 1,
        transform: str = "auto",
        case_encoding_bias: float = 1e-4,
    ) -> None:
        if potential_kind not in (1, 2):
            raise ValueError(f"potential_kind must be 1 or 2, got {potential_kind!r}")
        if transform not in ("auto", "cpu", "gpu"):
            raise ValueError(
                f"unknown transform={transform!r}; expected 'auto', 'cpu', or 'gpu'"
            )
        if scale_rule not in ("none", "homogeneous", "log_const", "biharmonic_2d"):
            raise ValueError(f"unknown scale_rule={scale_rule!r}")

        tables, dim, q_order, table0_extent = _validate_near_field_tables(
            near_field_table,
            quad_order=quad_order,
            potential_kind=potential_kind,
            caller="FusedPointQuadList1Correction",
        )
        table0 = tables[0]

        self.queue = queue
        self.dim = dim
        self.quad_order = q_order
        self.n_q = int(table0.n_q_points)
        self.potential_kind = int(potential_kind)
        self.transform = transform
        self.eval_dtype = np.dtype(eval_dtype)

        raw_orbit = _unpack_raw_orbit_matrices(tables, self.eval_dtype)
        canon_cases = raw_orbit.canon_cases
        assert canon_cases is not None

        root_extent = float(tree.root_extent)
        th = _extract_list1_tree_host(queue, tree, trav)
        box_levels = th["box_levels"]
        raw_counts = th["raw_counts"]
        min_src_lev = th["min_src_lev"]
        max_src_lev = th["max_src_lev"]

        table_starting_level = int(round(math.log2(root_extent / table0_extent)))

        # Canonical source & target coordinates at table0_extent
        y_s_ref = np.asarray(table0.q_points, dtype=np.float64)  # (n_q, dim)
        case_target_pts_ref = np.asarray(
            table0._get_case_target_points(), dtype=np.float64
        )  # (dim, n_cases, n_q)

        # Match tensor-product Gauss-Legendre weights to table0.q_points ordering
        gl_x, gl_w = np.polynomial.legendre.leggauss(q_order)
        xi_1d = 0.5 * gl_x
        w_1d = 0.5 * gl_w
        pts_tbl_unit = y_s_ref / table0_extent - 0.5
        w_tbl_unit = np.ones(self.n_q, dtype=np.float64)
        for ax in range(dim):
            idx_ax = np.argmin(
                np.abs(pts_tbl_unit[:, ax : ax + 1] - xi_1d[None, :]), axis=1
            )
            w_tbl_unit *= w_1d[idx_ax]
        w_table0_ref = (table0_extent**dim) * w_tbl_unit

        n_orbits = int(len(canon_cases))
        self_orbits = {
            o_idx
            for o_idx, c0_raw in enumerate(canon_cases.tolist())
            if all(int(v) == 0 for v in table0.interaction_case_vecs[int(c0_raw)])
        }
        self.self_orbit_indices = frozenset(self_orbits)
        self.min_src_lev = min_src_lev
        self.max_src_lev = max_src_lev

        n_active_levs = max_src_lev - min_src_lev + 1
        vol_mats = np.empty(
            (n_active_levs, n_orbits, self.n_q, self.n_q), dtype=self.eval_dtype
        )
        pt_quad_mats = np.empty(
            (n_active_levs, n_orbits, self.n_q, self.n_q), dtype=self.eval_dtype
        )
        fused_mats = np.empty(
            (n_active_levs, n_orbits, self.n_q, self.n_q), dtype=self.eval_dtype
        )
        fused_mode_nmlz = np.empty((n_active_levs, self.n_q), dtype=self.eval_dtype)
        fused_ext_nmlz = np.zeros((n_active_levs, self.n_q), dtype=self.eval_dtype)

        off_diag = ~np.eye(self.n_q, dtype=bool)

        for lev_idx, ell_s in enumerate(range(min_src_lev, max_src_lev + 1)):
            b_s = root_extent * (0.5**ell_s)
            ratio = b_s / table0_extent
            w_s = (b_s**dim) * w_tbl_unit

            if len(tables) > 1:
                t_idx = ell_s - table_starting_level
                if not (0 <= t_idx < len(tables)):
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
                t_g = raw_orbit.canonical_matrices[t_idx].astype(self.eval_dtype, copy=True)
                ext_s = raw_orbit.exterior_mode_nmlz[t_idx].astype(self.eval_dtype, copy=True)
            else:
                if scale_rule == "none" and abs(ratio - 1.0) > 1e-12:
                    raise ValueError(
                        f"Single near_field_table was built at "
                        f"source_box_extent={table0_extent}, which does not "
                        f"match active leaf extent {b_s} (level {ell_s}). "
                        "Pass a per-level list of tables covering all leaf levels."
                    )
                scale = (
                    1.0 if scale_rule == "none"
                    else (ratio**4 if scale_rule == "biharmonic_2d" else ratio**scaling_power)
                )
                t_g = raw_orbit.canonical_matrices[0].astype(self.eval_dtype, copy=True)
                ext_s = raw_orbit.exterior_mode_nmlz[0].astype(self.eval_dtype, copy=True)
                if scale != 1.0:
                    t_g = t_g * scale
                    ext_s = ext_s * scale
                if scale_rule == "log_const" and ratio != 1.0 and log_coeff != 0.0:
                    t_g = t_g + (log_coeff * scale * math.log(ratio)) * w_table0_ref[None, :, None]
                elif scale_rule == "biharmonic_2d" and ratio != 1.0:
                    # 2D Biharmonic: G(alpha r) = alpha^2 G(r) + alpha^2 log(alpha) r^2 / (8*pi)
                    disp_coeff = (0.125 / math.pi) * scale * math.log(ratio)
                    q1_extra = (dim * (table0_extent**2) / 12.0) if q_order == 1 else 0.0
                    for o_idx, c0_raw in enumerate(canon_cases.tolist()):
                        x_t_ref = case_target_pts_ref[:, int(c0_raw), :].T
                        dx_ref = x_t_ref[None, :, :] - y_s_ref[:, None, :]
                        r2_ref = np.sum(dx_ref * dx_ref, axis=2) + q1_extra
                        t_g[o_idx] = t_g[o_idx] + disp_coeff * r2_ref * w_table0_ref[:, None]

            fused_mode_nmlz[lev_idx] = w_s.astype(self.eval_dtype)
            if self.potential_kind == 2:
                fused_ext_nmlz[lev_idx] = ext_s

            for o_idx, c0_raw in enumerate(canon_cases.tolist()):
                c0 = int(c0_raw)
                x_t_ref = case_target_pts_ref[:, c0, :].T  # (n_q, dim)
                dx_st = (
                    ratio * (x_t_ref[None, :, :] - y_s_ref[:, None, :])
                ).transpose(2, 0, 1)  # (dim, n_q, n_q)

                if o_idx in self_orbits:
                    g_vals = np.zeros((self.n_q, self.n_q), dtype=self.eval_dtype)
                    g_vals[off_diag] = np.asarray(
                        eval_kernel_fn(np.ascontiguousarray(dx_st[:, off_diag])),
                        dtype=self.eval_dtype,
                    )
                else:
                    g_vals = np.asarray(
                        eval_kernel_fn(np.ascontiguousarray(dx_st.reshape(dim, -1))),
                        dtype=self.eval_dtype,
                    ).reshape(self.n_q, self.n_q)

                m_pt = g_vals * w_s[:, None]
                vol_mats[lev_idx, o_idx] = t_g[o_idx]
                pt_quad_mats[lev_idx, o_idx] = m_pt
                fused_mats[lev_idx, o_idx] = t_g[o_idx] - m_pt

        self.canonical_vol_matrices = vol_mats
        self.canonical_pt_quad_matrices = pt_quad_mats
        self.canonical_corr_matrices = fused_mats

        self.orbit_data, self.orbit_dev, list1_plan = _finalize_fused_list1_orbit_plan(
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
            caller="FusedPointQuadList1Correction",
        )
        self.list1_plan = list1_plan

        # Exact tree-order quadrature weights derived from box extents & table0.q_points
        n_pts_val = int(tree.nsources)
        q_w_tree = np.zeros(n_pts_val, dtype=np.float64)
        box_gidx = np.asarray(list1_plan.box_gather_idx_dev.get(queue), dtype=np.int64)
        box_source_starts = to_host(queue, tree.box_source_starts).astype(np.int64)
        full_bids = np.flatnonzero(np.asarray(raw_counts) == self.n_q)
        if full_bids.size > 0 and list1_plan.n_active_boxes > 0:
            act_mins = np.min(box_gidx, axis=1)
            act_order = np.argsort(act_mins)
            act_sorted = act_mins[act_order]
            src_starts_full = box_source_starts[full_bids]
            pos = np.searchsorted(act_sorted, src_starts_full)
            in_b = pos < act_sorted.size
            matched = np.zeros(full_bids.size, dtype=bool)
            matched[in_b] = act_sorted[pos[in_b]] == src_starts_full[in_b]
            m_bids = full_bids[matched]
            if m_bids.size > 0:
                ai_arr = act_order[pos[matched]]
                b_l_arr = root_extent * (
                    0.5 ** box_levels[m_bids].astype(np.float64)
                )
                q_w_tree[box_gidx[ai_arr]] = (b_l_arr**dim)[:, None] * w_tbl_unit[None, :]
        self.q_weights_tree = q_w_tree

    def accumulate(
        self,
        density_tree_dev: pyopencl.array.Array,
        out_pot_dev: pyopencl.array.Array,
        *,
        queue: cl.CommandQueue | None = None,
        transform: str | None = None,
    ) -> cl.Event:
        """Accumulate the fused ``(M_vol - M_pt_quad) @ density`` correction into *out_pot_dev*."""
        q = self.queue if queue is None else queue
        tf = self.transform if transform is None else transform
        _, evt = execute_list1_loopy(
            wrangler=self,
            queue=q,
            orbit_data=self.orbit_data,
            orbit_dev=self.orbit_dev,
            plan=self.list1_plan,
            mode_coefs=density_tree_dev.reshape(int(density_tree_dev.size)),
            out_pot=out_pot_dev.reshape(int(out_pot_dev.size)),
            transform=tf,
            accumulate=True,
        )
        if evt not in out_pot_dev.events:
            out_pot_dev.add_event(evt)
        return evt


# }}}
