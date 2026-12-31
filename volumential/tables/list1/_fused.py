# SPDX-License-Identifier: MIT
"""Fused point-quadrature List 1 correction operator for hybrid FMM/DMK engines."""

from __future__ import annotations

import math
from collections.abc import Callable, Sequence
from typing import TYPE_CHECKING, Any

import numpy as np

from volumential._runtime.device import to_host
from volumential.tables import table as _tbl
from volumential.tables.list1 import _execute as _ex, _orbits as _o
from volumential.tables.table import NearFieldInteractionTable


if TYPE_CHECKING:
    import pyopencl as cl
    import pyopencl.array


def _validate_near_field_tables(
    near_field_table: NearFieldInteractionTable | Sequence[NearFieldInteractionTable],
    *, quad_order: int | None, potential_kind: int, caller: str,
) -> tuple[list[NearFieldInteractionTable], int, int, float]:
    """Validate normalized near-field tables and return ``(tables, dim, q_order, ext0)``."""
    tables = _tbl._normalize_table_list(near_field_table)
    t0 = tables[0]
    dim, q_order, ext0 = int(t0.dim), int(t0.quad_order) if quad_order is None else int(quad_order), float(t0.source_box_extent)
    for idx, tbl in enumerate(tables):
        if not tbl.is_built:
            raise RuntimeError(f"NearFieldInteractionTable must be built before passing to {caller}")
        if int(tbl.dim) != dim or int(tbl.quad_order) != q_order:
            raise ValueError(f"near_field_table[{idx}] has dim={tbl.dim}, quad_order={tbl.quad_order}; expected dim={dim}, quad_order={q_order}")
        exp_ext = ext0 * (0.5**idx)
        if abs(float(tbl.source_box_extent) - exp_ext) > 1e-12 * max(exp_ext, 1.0):
            raise ValueError(f"near_field_table[{idx}] extent {tbl.source_box_extent} != expected dyadic extent {exp_ext}")
        if potential_kind == 2:
            ev = np.asarray(tbl.kernel_exterior_normalizers)
            if ev.shape != (tbl.n_q_points,) or not np.all(np.isfinite(ev)) or np.any(ev.imag != 0) or np.any(ev.real <= 0):
                raise ValueError(
                    f"near_field_table[{idx}] requires finite, real, positive kernel_exterior_normalizers "
                    "at every target for potential_kind=2; call build_kernel_exterior_normalizer_table"
                )
    return tables, dim, q_order, ext0


def _extract_list1_tree_host(queue: cl.CommandQueue, tree: Any, trav: Any) -> dict[str, Any]:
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
    active_src = lists[counts_nonchild[lists] > 0] if lists.size else target_boxes[counts_nonchild[target_boxes] > 0]
    max_tree_lev = int(np.max(box_levels)) if box_levels.size else 0
    return {
        "box_levels": box_levels, "box_centers": box_centers, "box_target_starts": box_target_starts,
        "raw_counts": raw_counts, "counts_nonchild": counts_nonchild, "target_boxes": target_boxes,
        "starts": starts, "lists": lists, "max_tree_lev": max_tree_lev,
        "min_src_lev": int(np.min(box_levels[active_src])) if active_src.size else max_tree_lev,
        "max_src_lev": int(np.max(box_levels[active_src])) if active_src.size else max_tree_lev,
    }


def _finalize_fused_list1_orbit_plan(
    queue: cl.CommandQueue, tree: Any, raw_orbit: _o.GroupedOrbitMatrices, th: dict[str, Any], *,
    fused_mats: np.ndarray, fused_mode_nmlz: np.ndarray, fused_ext_nmlz: np.ndarray,
    n_q: int, dim: int, root_extent: float, potential_kind: int, case_encoding_bias: float, caller: str,
) -> tuple[_o.GroupedOrbitMatrices, _o.GroupedOrbitDeviceData, _o.List1CanonicalCSRPlan]:
    """Pack fused per-level canonical matrices, upload to device, and build the CSR plan."""
    min_src_lev = int(th["min_src_lev"])
    orbit_data = _o.GroupedOrbitMatrices(
        canonical_matrices=np.ascontiguousarray(fused_mats), case_to_orbit=raw_orbit.case_to_orbit,
        case_fwd_perm=raw_orbit.case_fwd_perm, case_inv_perm=raw_orbit.case_inv_perm, case_sign=raw_orbit.case_sign,
        mode_nmlz=np.ascontiguousarray(fused_mode_nmlz), exterior_mode_nmlz=np.ascontiguousarray(fused_ext_nmlz),
        case_indices=raw_orbit.case_indices, encoding_base=raw_orbit.encoding_base, encoding_shift=raw_orbit.encoding_shift,
        n_q_points=n_q, n_tables=int(fused_mats.shape[0]), dim=dim, canon_cases=raw_orbit.canon_cases,
    )
    from volumential.mesh.meshgen import _compute_box_local_ids

    orbit_dev = _o.upload_grouped_orbit_matrices(queue, orbit_data)
    lids = np.asarray(_compute_box_local_ids(queue, tree, n_q).get(queue), dtype=np.int32)
    list1_plan = _ex.build_list1_loopy_plan(
        queue=queue, orbit_data=orbit_data, box_centers=th["box_centers"], box_levels=th["box_levels"],
        box_target_starts=th["box_target_starts"], box_target_counts=th["counts_nonchild"],
        particle_local_ids=lids, target_boxes=th["target_boxes"], neighbor_source_boxes_starts=th["starts"],
        neighbor_source_boxes_lists=th["lists"], root_extent=root_extent,
        table_root_extent=root_extent * (0.5**min_src_lev), table_starting_level=min_src_lev,
        case_encoding_bias=float(case_encoding_bias), scaling_power=0, has_log_disp=False,
        per_level_tables=True, potential_kind=potential_kind,
    )
    if list1_plan is None:
        raise ValueError(f"{caller} requires every non-empty leaf box to hold exactly {n_q} quadrature nodes")
    return orbit_data, orbit_dev, list1_plan


class FusedPointQuadList1Correction:
    """Portable device-resident fused ``(M_vol - M_pt_quad)`` Loopy List 1 corrector."""

    def __init__(
        self, queue: cl.CommandQueue, tree: Any, trav: Any,
        near_field_table: NearFieldInteractionTable | Sequence[NearFieldInteractionTable],
        eval_kernel_fn: Callable[[np.ndarray], np.ndarray], *, eval_dtype: np.dtype,
        scale_rule: str = "none", scaling_power: float = 2.0, log_coeff: float = 0.0,
        quad_order: int | None = None, potential_kind: int = 1, transform: str = "auto",
        case_encoding_bias: float = 1e-4,
    ) -> None:
        if potential_kind not in (1, 2):
            raise ValueError(f"potential_kind must be 1 or 2, got {potential_kind!r}")
        if transform not in ("auto", "cpu", "gpu"):
            raise ValueError(f"unknown transform={transform!r}; expected 'auto', 'cpu', or 'gpu'")
        if scale_rule not in ("none", "homogeneous", "log_const", "biharmonic_2d"):
            raise ValueError(f"unknown scale_rule={scale_rule!r}")

        tables, dim, q_order, ext0 = _validate_near_field_tables(
            near_field_table, quad_order=quad_order, potential_kind=potential_kind, caller="FusedPointQuadList1Correction"
        )
        t0 = tables[0]
        self.queue, self.dim, self.quad_order, self.n_q = queue, dim, q_order, int(t0.n_q_points)
        self.potential_kind, self.transform, self.eval_dtype = int(potential_kind), transform, np.dtype(eval_dtype)
        raw_orbit = _tbl._unpack_raw_orbit_matrices(tables, self.eval_dtype)
        canon_cases = raw_orbit.canon_cases
        assert canon_cases is not None

        root_extent = float(tree.root_extent)
        th = _extract_list1_tree_host(queue, tree, trav)
        box_levels, raw_counts, min_lev, max_lev = th["box_levels"], th["raw_counts"], th["min_src_lev"], th["max_src_lev"]
        t_start_lev = round(math.log2(root_extent / ext0))

        y_s_ref = np.asarray(t0.q_points, dtype=np.float64)
        case_tpts_ref = np.asarray(t0._get_case_target_points(), dtype=np.float64)
        gl_x, gl_w = np.polynomial.legendre.leggauss(q_order)
        xi_1d, w_1d, pts_unit = 0.5 * gl_x, 0.5 * gl_w, y_s_ref / ext0 - 0.5
        w_unit = np.ones(self.n_q, dtype=np.float64)
        for ax in range(dim):
            w_unit *= w_1d[np.argmin(np.abs(pts_unit[:, ax : ax + 1] - xi_1d[None, :]), axis=1)]
        w_ref0 = (ext0**dim) * w_unit

        self_orbits = {o for o, c0 in enumerate(canon_cases.tolist()) if all(int(v) == 0 for v in t0.interaction_case_vecs[int(c0)])}
        self.self_orbit_indices, self.min_src_lev, self.max_src_lev = frozenset(self_orbits), min_lev, max_lev
        n_levs = max_lev - min_lev + 1
        vol_mats = np.empty((n_levs, len(canon_cases), self.n_q, self.n_q), dtype=self.eval_dtype)
        pt_mats, fused_mats = np.empty_like(vol_mats), np.empty_like(vol_mats)
        fused_nmlz = np.empty((n_levs, self.n_q), dtype=self.eval_dtype)
        fused_ext = np.zeros((n_levs, self.n_q), dtype=self.eval_dtype)
        off_diag = ~np.eye(self.n_q, dtype=bool)

        for li, ell_s in enumerate(range(min_lev, max_lev + 1)):
            b_s = root_extent * (0.5**ell_s)
            ratio, w_s = b_s / ext0, (b_s**dim) * w_unit
            if len(tables) > 1:
                ti = ell_s - t_start_lev
                if not (0 <= ti < len(tables)):
                    raise ValueError(f"near_field_table covers levels [{t_start_lev}, {t_start_lev + len(tables) - 1}], missing active leaf level {ell_s}")
                if abs(float(tables[ti].source_box_extent) - b_s) > 1e-12 * b_s:
                    raise ValueError(f"near_field_table[{ti}] extent {tables[ti].source_box_extent} != box extent {b_s}")
                t_g = raw_orbit.canonical_matrices[ti].astype(self.eval_dtype, copy=True)
                ext_s = raw_orbit.exterior_mode_nmlz[ti].astype(self.eval_dtype, copy=True)
            else:
                if scale_rule == "none" and abs(ratio - 1.0) > 1e-12:
                    raise ValueError(f"Single near_field_table was built at source_box_extent={ext0}, which does not match active leaf extent {b_s} (level {ell_s}). Pass a per-level list of tables covering all leaf levels.")
                sc = 1.0 if scale_rule == "none" else (ratio**4 if scale_rule == "biharmonic_2d" else ratio**scaling_power)
                t_g = raw_orbit.canonical_matrices[0].astype(self.eval_dtype, copy=True) * sc
                ext_s = raw_orbit.exterior_mode_nmlz[0].astype(self.eval_dtype, copy=True) * sc
                if scale_rule == "log_const" and ratio != 1.0 and log_coeff != 0.0:
                    t_g = t_g + (log_coeff * sc * math.log(ratio)) * w_ref0[None, :, None]
                elif scale_rule == "biharmonic_2d" and ratio != 1.0:
                    dc = (0.125 / math.pi) * sc * math.log(ratio)
                    q1e = (dim * (ext0**2) / 12.0) if q_order == 1 else 0.0
                    for oi, c0 in enumerate(canon_cases.tolist()):
                        dx_r = case_tpts_ref[:, int(c0), :].T[None, :, :] - y_s_ref[:, None, :]
                        t_g[oi] = t_g[oi] + dc * (np.sum(dx_r * dx_r, axis=2) + q1e) * w_ref0[:, None]
            fused_nmlz[li] = w_s.astype(self.eval_dtype)
            if self.potential_kind == 2:
                fused_ext[li] = ext_s
            for oi, c0 in enumerate(canon_cases.tolist()):
                dx_st = (ratio * (case_tpts_ref[:, int(c0), :].T[None, :, :] - y_s_ref[:, None, :])).transpose(2, 0, 1)
                if oi in self_orbits:
                    gv = np.zeros((self.n_q, self.n_q), dtype=self.eval_dtype)
                    gv[off_diag] = np.asarray(eval_kernel_fn(np.ascontiguousarray(dx_st[:, off_diag])), dtype=self.eval_dtype)
                else:
                    gv = np.asarray(eval_kernel_fn(np.ascontiguousarray(dx_st.reshape(dim, -1))), dtype=self.eval_dtype).reshape(self.n_q, self.n_q)
                m_pt = gv * w_s[:, None]
                vol_mats[li, oi], pt_mats[li, oi], fused_mats[li, oi] = t_g[oi], m_pt, t_g[oi] - m_pt

        self.canonical_vol_matrices, self.canonical_pt_quad_matrices, self.canonical_corr_matrices = vol_mats, pt_mats, fused_mats
        self.orbit_data, self.orbit_dev, self.list1_plan = _finalize_fused_list1_orbit_plan(
            queue, tree, raw_orbit, th, fused_mats=fused_mats, fused_mode_nmlz=fused_nmlz, fused_ext_nmlz=fused_ext,
            n_q=self.n_q, dim=dim, root_extent=root_extent, potential_kind=self.potential_kind,
            case_encoding_bias=case_encoding_bias, caller="FusedPointQuadList1Correction",
        )
        q_w_tree = np.zeros(int(tree.nsources), dtype=np.float64)
        box_gidx = np.asarray(self.list1_plan.box_gather_idx_dev.get(queue), dtype=np.int64)
        full_bids = np.flatnonzero(np.asarray(raw_counts) == self.n_q)
        if full_bids.size > 0 and self.list1_plan.n_active_boxes > 0:
            act_mins = np.min(box_gidx, axis=1)
            act_ord = np.argsort(act_mins)
            act_sorted, src_starts = act_mins[act_ord], to_host(queue, tree.box_source_starts).astype(np.int64)[full_bids]
            pos = np.searchsorted(act_sorted, src_starts)
            in_b = pos < act_sorted.size
            matched = np.zeros(full_bids.size, dtype=bool)
            matched[in_b] = act_sorted[pos[in_b]] == src_starts[in_b]
            if np.any(matched):
                b_l = root_extent * (0.5 ** box_levels[full_bids[matched]].astype(np.float64))
                q_w_tree[box_gidx[act_ord[pos[matched]]]] = (b_l**dim)[:, None] * w_unit[None, :]
        self.q_weights_tree = q_w_tree

    def accumulate(
        self, density_tree_dev: pyopencl.array.Array, out_pot_dev: pyopencl.array.Array,
        *, queue: cl.CommandQueue | None = None, transform: str | None = None,
    ) -> cl.Event:
        """Accumulate the fused ``(M_vol - M_pt_quad) @ density`` correction into *out_pot_dev*."""
        _, evt = _ex.execute_list1_loopy(
            wrangler=self, queue=self.queue if queue is None else queue, orbit_data=self.orbit_data,
            orbit_dev=self.orbit_dev, plan=self.list1_plan,
            mode_coefs=density_tree_dev.reshape(int(density_tree_dev.size)),
            out_pot=out_pot_dev.reshape(int(out_pot_dev.size)),
            transform=self.transform if transform is None else transform, accumulate=True,
        )
        if evt not in out_pot_dev.events:
            out_pot_dev.add_event(evt)
        return evt
