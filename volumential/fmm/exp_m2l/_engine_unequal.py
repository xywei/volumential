# SPDX-License-Identifier: MIT
"""Adaptive unequal-level List-3 (M2P) and List-4 (P2L) helpers for ExpM2L."""

from __future__ import annotations

import logging
import math
import time
from typing import Any

import numpy as np
from loopty import Rows
from numpy.polynomial.legendre import leggauss

from pytools.obj_array import new_1d as obj_array_1d

from volumential._runtime.device import SumpyTimingFuture, to_host
from volumential.fmm.driver import BoxIndexArray, FMMArray, StageResult
from volumential.fmm.exp_m2l.harmonics import (
    eval_singular_solid_harmonics,
)
from volumential.fmm.exp_m2l.kernels import (
    _exp_list34_csr_acc_schedule,
    _exp_list34_csr_overwrite_schedule,
    _is_cl_array,
    _launch_2d,
    _require_pyopencl,
)
from volumential.fmm.exp_m2l.plans import _HostTimingFuture, _List34LevelPlan
from volumential.fmm.list4 import (
    list4_upsampled_q_order,
    list4_upsampling_matrix,
)


logger = logging.getLogger("volumential.fmm.exp_m2l")


def _stored_unequal_lists_bytes_impl(self) -> dict[str, Any]:
    """Return the sizes of the stored route for :class:`UnequalListsReport`."""
    l3, l4 = self._list3_plan_cache.values(), self._list4_plan_cache.values()
    n3 = sum(p.n_pairs for p in l3)
    mats, idx, n4, m4 = 0, 0, 0, 0
    for p in l3:
        mats += int(p.case_mats_dev.nbytes)
        idx += sum(
            int(a.nbytes)
            for a in (
                p.starts_dev,
                p.sbox_dev,
                p.case_dev,
                p.scale_dev,
                p.dst_idx_dev,
            )
        )
    for h in self._list3_host_cache.values():
        if h:
            mats += int(h["case_mats_t"].nbytes)
            idx += sum(
                int(h[k].nbytes)
                for k in ("starts", "sbox", "case", "scale", "dst_idx")
            )
    for gather, bank, specs in l4:
        m4, n4 = int(bank.shape[0]), sum(int(sp[3].size) for sp in specs)
        mats += int(bank.nbytes)
        idx += int(gather.nbytes) + sum(
            int(a.nbytes) for sp in specs for a in sp[2:]
        )
    for gather, bank, specs in self._list4_host_cache.values():
        m4, n4 = int(bank.shape[0]), sum(int(sp[2].size) for sp in specs)
        mats += int(bank.nbytes)
        idx += int(gather.nbytes) + sum(
            int(a.nbytes) for sp in specs for a in sp[1:]
        )
    return {
        "n_pairs": (n3, n4),
        "n_matrices": (sum(int(p.case_mats_dev.shape[0]) for p in l3), m4),
        "matrix_bytes": mats,
        "index_bytes": idx,
        "work_bytes": 0,
    }


def _build_list3_level_plan_impl(
    self, src_lev: int, tboxes_lv: np.ndarray, info_lv: Any
) -> _List34LevelPlan | None:
    """Build cached 2:1 adaptive List-3 M2P canonical-offset CSR plan."""
    if src_lev in self._list3_plan_cache:
        return self._list3_plan_cache[src_lev]
    if int(info_lv.count) == 0 or tboxes_lv.size == 0:
        return None

    starts_h = np.asarray(to_host(self.queue, info_lv.starts), dtype=np.int64)
    lists_h = np.asarray(to_host(self.queue, info_lv.lists), dtype=np.int32)
    coords = self.geometry.box_coords
    levels = self.geometry.box_levels
    src_lev_start = int(self._level_start_box_nrs[src_lev])

    q = self.quad_order
    xi_1d, _ = leggauss(q)
    xi_u = 0.5 * xi_1d
    grid_t = np.stack(
        [g.ravel() for g in np.meshgrid(xi_u, xi_u, xi_u, indexing="ij")],
        axis=0,
    )  # (3, n_q)

    # Map each unique (dlev, offset_vec) to a canonical (n_q, n_sh) M2P matrix
    case_map: dict[tuple[int, int, int, int, int], int] = {}
    case_mats: list[np.ndarray] = []
    pair_sbox = np.empty(lists_h.size, dtype=np.int32)
    pair_case = np.empty(lists_h.size, dtype=np.int32)
    pair_scale = np.empty(lists_h.size, dtype=self.work_dtype)
    b_s = self._root_extent * (0.5**src_lev)
    gamma_s = self.kappa * b_s

    for ti in range(int(tboxes_lv.size)):
        tb = int(tboxes_lv[ti])
        tl = int(levels[tb])
        dlev = src_lev - tl
        ratio = 1 << dlev
        b_t = self._root_extent * (0.5**tl)
        tc = coords[tb]
        p0, p1 = int(starts_h[ti]), int(starts_h[ti + 1])
        for p_idx in range(p0, p1):
            sb = int(lists_h[p_idx])
            sc = coords[sb]
            # Center difference (c_t - c_s) / b_s in integer half-steps
            # c_t/b_s = (tc + 0.5)*ratio, c_s/b_s = sc + 0.5
            # 2*(c_t - c_s)/b_s = (2*tc + 1)*ratio - (2*sc + 1)
            off_x = int((2 * tc[0] + 1) * ratio - (2 * sc[0] + 1))
            off_y = int((2 * tc[1] + 1) * ratio - (2 * sc[1] + 1))
            off_z = int((2 * tc[2] + 1) * ratio - (2 * sc[2] + 1))
            key = (
                dlev,
                off_x,
                off_y,
                off_z,
                0 if self.kappa == 0.0 else src_lev,
            )
            cid = case_map.get(key)
            if cid is None:
                cid = len(case_mats)
                case_map[key] = cid
                # Target points relative to c_s in units of b_s:
                dx_p = 0.5 * off_x + (b_t / b_s) * grid_t[0]
                dy_p = 0.5 * off_y + (b_t / b_s) * grid_t[1]
                dz_p = 0.5 * off_z + (b_t / b_s) * grid_t[2]
                k_mat = eval_singular_solid_harmonics(
                    self.order, dx_p, dy_p, dz_p, kappa_b=gamma_s
                )  # (n_q, n_sh)
                case_mats.append(
                    np.ascontiguousarray(k_mat, dtype=self.work_dtype)
                )
            pair_sbox[p_idx] = sb - src_lev_start
            pair_case[p_idx] = cid
            pair_scale[p_idx] = self.work_dtype.type(1.0 / (4.0 * math.pi * b_s))

    _, cla = _require_pyopencl()
    plan_l3 = _List34LevelPlan(
        n_pairs=int(lists_h.size),
        starts_dev=cla.to_device(
            self.queue, np.ascontiguousarray(starts_h, dtype=np.int32)
        ),
        sbox_dev=cla.to_device(self.queue, pair_sbox),
        case_dev=cla.to_device(self.queue, pair_case),
        scale_dev=cla.to_device(self.queue, pair_scale),
        dst_idx_dev=cla.to_device(
            self.queue, np.arange(int(tboxes_lv.size), dtype=np.int32)
        ),
        case_mats_dev=cla.to_device(
            self.queue, np.ascontiguousarray(case_mats, dtype=self.work_dtype)
        ),
        target_boxes_host=np.ascontiguousarray(tboxes_lv, dtype=np.int32),
    )
    self._list3_plan_cache[src_lev] = plan_l3
    return plan_l3


def _eval_multipoles_impl(
    self,
    target_boxes_by_source_level: list[Any],
    from_sep_smaller_by_level: list[Any],
    mpole_exps: list[Any],
) -> StageResult:
    """List 3 M2P: evaluate finer-level multipoles at coarser leaf targets."""
    if self._use_native_c:
        from volumential.fmm._exp_m2l_native_c import run_exp_list34_csr_native_c

        t_s = time.perf_counter()
        has_any = any(int(inf.count) > 0 for inf in from_sep_smaller_by_level)
        if not has_any:
            if self._driver_skip_empty_stage_alloc:
                self._last_stage_zero = True
                return None, None
            return self.output_zeros(), _HostTimingFuture(0.0)
        pot_h = self._solver_calls.zeros(
            "pot list3", (int(self.tree.ntargets),), self.work_dtype
        )
        if self._unequal_lists.active:
            self._unequal_lists.list3(
                target_boxes_by_source_level,
                from_sep_smaller_by_level,
                [mpole_exps],
                [pot_h],
            )
            return obj_array_1d(
                [pot_h.astype(self.dtype, copy=False)]
            ), _HostTimingFuture(time.perf_counter() - t_s)
        n_q = self.quad_order**3
        for src_lev, (tb_arg, info_lv) in enumerate(
            zip(
                target_boxes_by_source_level,
                from_sep_smaller_by_level,
                strict=True,
            )
        ):
            if int(info_lv.count) == 0:
                continue
            if src_lev not in self._list3_host_cache:
                tboxes_lv = np.asarray(
                    to_host(self.queue, tb_arg), dtype=np.int32
                )
                plan_l3 = self._build_list3_level_plan(
                    src_lev, tboxes_lv, info_lv
                )
                if plan_l3 is None:
                    self._list3_host_cache[src_lev] = {}
                    continue
                tb_levs = self.geometry.box_levels[plan_l3.target_boxes_host]
                scatter_groups: list[tuple[np.ndarray, np.ndarray]] = []
                lstarts_s = self.traversal._structural_host[
                    "level_start_source_box_nrs"
                ]
                sboxes_all = self.traversal._structural_host["source_boxes"]
                for tlev in np.unique(tb_levs).tolist():
                    sel = np.flatnonzero(tb_levs == tlev)
                    t_sub = plan_l3.target_boxes_host[sel]
                    lev_all = sboxes_all[
                        int(lstarts_s[tlev]) : int(lstarts_s[tlev + 1])
                    ]
                    gidx_h, _, _, _ = self._get_leaf_box_gather_and_mats_host(
                        tlev, lev_all
                    )
                    pos_in_lev = np.searchsorted(lev_all, t_sub)
                    scatter_groups.append(
                        (np.ascontiguousarray(gidx_h[pos_in_lev]), sel)
                    )
                self._list3_host_cache[src_lev] = {
                    "n_tb": int(plan_l3.target_boxes_host.size),
                    "starts": np.ascontiguousarray(
                        to_host(self.queue, plan_l3.starts_dev)
                    ),
                    "sbox": np.ascontiguousarray(
                        to_host(self.queue, plan_l3.sbox_dev)
                    ),
                    "case": np.ascontiguousarray(
                        to_host(self.queue, plan_l3.case_dev)
                    ),
                    "scale": np.ascontiguousarray(
                        to_host(self.queue, plan_l3.scale_dev)
                    ),
                    "dst_idx": np.ascontiguousarray(
                        to_host(self.queue, plan_l3.dst_idx_dev)
                    ),
                    "case_mats_t": np.ascontiguousarray(
                        to_host(self.queue, plan_l3.case_mats_dev).swapaxes(1, 2)
                    ),
                    "scatter_groups": scatter_groups,
                }
            l3_h = self._list3_host_cache[src_lev]
            if not l3_h:
                continue
            y_box = self._nc_scratch.get(
                "exp_l3_y", (l3_h["n_tb"], n_q), self.work_dtype
            )
            run_exp_list34_csr_native_c(
                mpole_exps[src_lev],
                l3_h["case_mats_t"],
                l3_h["starts"],
                l3_h["sbox"],
                l3_h["case"],
                l3_h["scale"],
                l3_h["dst_idx"],
                y_box,
                accumulate=False,
            )
            for gidx_sub, sel in l3_h["scatter_groups"]:
                pot_h[gidx_sub] += y_box[sel]
        pot_out = (
            pot_h
            if np.dtype(pot_h.dtype) == self.dtype
            else np.ascontiguousarray(pot_h, dtype=self.dtype)
        )
        return obj_array_1d([pot_out]), _HostTimingFuture(
            time.perf_counter() - t_s
        )

    cl, cla = _require_pyopencl()
    t0 = cl.enqueue_marker(self.queue)
    has_any = any(int(inf.count) > 0 for inf in from_sep_smaller_by_level)
    if not has_any:
        if self._driver_skip_empty_stage_alloc:
            self._last_stage_zero = True
            return None, None
        return self.output_zeros(), SumpyTimingFuture(
            self.queue, [], markers=(t0, cl.enqueue_marker(self.queue))
        )

    pot_arr = cla.zeros(
        self.queue,
        (int(self.tree.ntargets),),
        dtype=self.work_dtype,
        allocator=self._mem_pool,
    )
    if self._unequal_lists.active:
        evt = self._unequal_lists.list3(
            target_boxes_by_source_level,
            from_sep_smaller_by_level,
            [mpole_exps],
            [pot_arr],
            wait_for=[t0],
        )
        return obj_array_1d(
            [
                pot_arr
                if np.dtype(pot_arr.dtype) == self.dtype
                else pot_arr.astype(self.dtype, queue=self.queue)
            ]
        ), SumpyTimingFuture(
            self.queue,
            [],
            markers=(t0, cl.enqueue_marker(self.queue, wait_for=[evt])),
        )
    n_q = self.quad_order**3
    evt = t0
    spec_3 = (
        ("T_val", self.work_dtype),
        ("T_mat", self.work_dtype),
        ("T_out", self.work_dtype),
    )

    for src_lev, (tb_arg, info_lv) in enumerate(
        zip(target_boxes_by_source_level, from_sep_smaller_by_level, strict=True)
    ):
        if int(info_lv.count) == 0:
            continue
        tboxes_lv = np.asarray(to_host(self.queue, tb_arg), dtype=np.int32)
        plan_l3 = self._build_list3_level_plan(src_lev, tboxes_lv, info_lv)
        if plan_l3 is None:
            continue
        n_tb = int(plan_l3.target_boxes_host.size)
        y_box = cla.empty(
            self.queue,
            (n_tb, n_q),
            dtype=self.work_dtype,
            allocator=self._mem_pool,
        )
        evt = _launch_2d(
            _exp_list34_csr_overwrite_schedule,
            self.queue,
            self.config.transform,
            n_q,
            n_tb,
            spec_3,
            {
                "x_src": mpole_exps[src_lev],
                "case_mats": plan_l3.case_mats_dev,
                "pair_sbox": Rows(plan_l3.sbox_dev, offsets=plan_l3.starts_dev),
                "pair_case": Rows(plan_l3.case_dev, offsets=plan_l3.starts_dev),
                "pair_scale": Rows(
                    plan_l3.scale_dev, offsets=plan_l3.starts_dev
                ),
                "dst_idx": plan_l3.dst_idx_dev,
                "y_out": y_box,
            },
            wait_for=[evt],
        )
        # Scatter y_box into tree target positions by target level
        evt.wait()
        y_h = y_box.get(queue=self.queue)
        pot_h = pot_arr.get(queue=self.queue)
        tb_levs = self.geometry.box_levels[plan_l3.target_boxes_host]
        for tlev in np.unique(tb_levs).tolist():
            sel = np.flatnonzero(tb_levs == tlev)
            t_sub = plan_l3.target_boxes_host[sel]
            # Reuse cached canonical gather map for this target level
            lstarts_s = self.traversal._structural_host[
                "level_start_source_box_nrs"
            ]
            sboxes_all = self.traversal._structural_host["source_boxes"]
            lev_all = sboxes_all[int(lstarts_s[tlev]) : int(lstarts_s[tlev + 1])]
            gidx_dev, _, _ = (
                self._leaf_gidx_cache[tlev]
                if tlev in self._leaf_gidx_cache
                else (
                    self._get_leaf_box_gather_and_mats(tlev, lev_all)[0],
                    None,
                    None,
                )
            )
            gidx_h = gidx_dev.get(queue=self.queue)
            pos_in_lev = np.searchsorted(lev_all, t_sub)
            pot_h[gidx_h[pos_in_lev]] += y_h[sel]
        pot_arr.set(pot_h, queue=self.queue)
        del y_box
        evt = cl.enqueue_marker(self.queue)

    if np.dtype(pot_arr.dtype) != self.dtype:
        pot_out = pot_arr.astype(self.dtype, queue=self.queue)
    else:
        pot_out = pot_arr
    return obj_array_1d([pot_out]), SumpyTimingFuture(
        self.queue,
        [],
        markers=(t0, cl.enqueue_marker(self.queue, wait_for=[evt])),
    )


def _form_locals_impl(
    self,
    level_start_target_or_target_parent_box_nrs: BoxIndexArray,
    target_or_target_parent_boxes: BoxIndexArray,
    starts: BoxIndexArray,
    lists: BoxIndexArray,
    src_weights: FMMArray,
) -> StageResult:
    """List 4 P2L: form upsampled local expansions from nearby bigger source
    boxes.
    """
    if self._use_native_c:
        from volumential.fmm._exp_m2l_native_c import (
            flush_fp32_subnormals_native_c,
            run_exp_list34_csr_native_c,
        )

        t_s = time.perf_counter()
        n_lists = int(lists.size)
        if n_lists == 0:
            if self._driver_skip_empty_stage_alloc:
                self._last_stage_zero = True
                return None, None
            return self.local_expansion_zeros(), _HostTimingFuture(0.0)
        local_exps = self._stage_level_zeros("list4")
        if self._unequal_lists.active:
            strengths_h = self._solver_calls.hold(
                "weights", to_host(self.queue, src_weights[0]), self.work_dtype
            )
            if self.work_dtype == np.dtype(np.float32) and strengths_h.size > 0:
                strengths_h = flush_fp32_subnormals_native_c(
                    strengths_h,
                    out=self._solver_calls.empty(
                        "list4 weights ftz", strengths_h.shape, np.float32
                    ),
                    thresh_buf=self._solver_calls.empty(
                        "list4 weights ftz thresh", (1,), np.float32
                    ),
                )
            self._unequal_lists.list4(
                target_or_target_parent_boxes,
                starts,
                lists,
                [strengths_h],
                [local_exps],
            )
            return local_exps, _HostTimingFuture(time.perf_counter() - t_s)
        cache_key = (n_lists, int(starts.shape[0]))
        cached_l4_h = self._list4_host_cache.get(cache_key)
        if cached_l4_h is None:
            if cache_key not in self._list4_plan_cache:
                # Build via shared geometry routine then mirror to host once
                starts_h = np.asarray(
                    to_host(self.queue, starts), dtype=np.int64
                )
                lists_h = np.asarray(to_host(self.queue, lists), dtype=np.int32)
                totp_h = np.asarray(
                    to_host(self.queue, target_or_target_parent_boxes),
                    dtype=np.int32,
                )
                coords = self.geometry.box_coords
                levels = self.geometry.box_levels
                q = self.quad_order
                n_q = q**3
                fine_q = list4_upsampled_q_order(q, self.list4_upsampling)
                ref_fine_nodes, up_mat = list4_upsampling_matrix(q, fine_q, 3)
                fine_unit = 0.5 * ref_fine_nodes

                uniq_sboxes, inv_s = np.unique(lists_h, return_inverse=True)
                n_us = int(uniq_sboxes.size)
                gather_idx = np.empty((n_us, n_q), dtype=np.int32)
                lstarts_s = self.traversal._structural_host[
                    "level_start_source_box_nrs"
                ]
                sboxes_all = self.traversal._structural_host["source_boxes"]
                for slev in np.unique(levels[uniq_sboxes]).tolist():
                    sel = np.flatnonzero(levels[uniq_sboxes] == slev)
                    lev_all = sboxes_all[
                        int(lstarts_s[slev]) : int(lstarts_s[slev + 1])
                    ]
                    gidx_h, _, _, _ = self._get_leaf_box_gather_and_mats_host(
                        slev, lev_all
                    )
                    pos = np.searchsorted(lev_all, uniq_sboxes[sel])
                    gather_idx[sel] = gidx_h[pos]

                case_map_h: dict[tuple[int, int, int, int, int], int] = {}
                case_mats_list_h: list[np.ndarray] = []
                active_t_rows = np.flatnonzero(np.diff(starts_h) > 0)
                t_boxes_act = totp_h[active_t_rows]
                t_levs_act = levels[t_boxes_act]
                lev_specs_h: list[
                    tuple[
                        int,
                        np.ndarray,
                        np.ndarray,
                        np.ndarray,
                        np.ndarray,
                        np.ndarray,
                    ]
                ] = []
                for tlev in np.unique(t_levs_act).tolist():
                    sub_idx = np.flatnonzero(t_levs_act == tlev)
                    rows_lv = active_t_rows[sub_idx]
                    tb_lv = totp_h[rows_lv]
                    b_t = self._root_extent * (0.5**tlev)
                    gamma_t = self.kappa * b_t
                    lev_start = int(self._level_start_box_nrs[tlev])
                    st_lv = np.zeros(int(tb_lv.size) + 1, dtype=np.int32)
                    sb_list_h: list[int] = []
                    cid_list_h: list[int] = []
                    sc_list_h: list[float] = []
                    for i_row, row_idx in enumerate(rows_lv.tolist()):
                        tb = int(totp_h[row_idx])
                        tc = coords[tb]
                        p0, p1 = (
                            int(starts_h[row_idx]),
                            int(starts_h[row_idx + 1]),
                        )
                        for p_idx in range(p0, p1):
                            sb = int(lists_h[p_idx])
                            sl = int(levels[sb])
                            dlev = tlev - sl
                            ratio = 1 << dlev
                            sc = coords[sb]
                            off_x = int(
                                (2 * sc[0] + 1) * ratio - (2 * tc[0] + 1)
                            )
                            off_y = int(
                                (2 * sc[1] + 1) * ratio - (2 * tc[1] + 1)
                            )
                            off_z = int(
                                (2 * sc[2] + 1) * ratio - (2 * tc[2] + 1)
                            )
                            key = (
                                dlev,
                                off_x,
                                off_y,
                                off_z,
                                0 if self.kappa == 0.0 else tlev,
                            )
                            cid = case_map_h.get(key)
                            if cid is None:
                                cid = len(case_mats_list_h)
                                case_map_h[key] = cid
                                b_s = self._root_extent * (0.5**sl)
                                dx_p = 0.5 * off_x + (b_s / b_t) * fine_unit[0]
                                dy_p = 0.5 * off_y + (b_s / b_t) * fine_unit[1]
                                dz_p = 0.5 * off_z + (b_s / b_t) * fine_unit[2]
                                k_fine = eval_singular_solid_harmonics(
                                    self.order, dx_p, dy_p, dz_p, kappa_b=gamma_t
                                )
                                p2l_mat = k_fine.T @ up_mat
                                case_mats_list_h.append(
                                    np.ascontiguousarray(
                                        p2l_mat, dtype=self.work_dtype
                                    )
                                )
                            sb_list_h.append(int(inv_s[p_idx]))
                            cid_list_h.append(cid)
                            sc_list_h.append(1.0 / (4.0 * math.pi * b_t))
                        st_lv[i_row + 1] = len(sb_list_h)
                    lev_specs_h.append(
                        (
                            tlev,
                            np.ascontiguousarray(st_lv, dtype=np.int32),
                            np.ascontiguousarray(sb_list_h, dtype=np.int32),
                            np.ascontiguousarray(cid_list_h, dtype=np.int32),
                            np.ascontiguousarray(
                                sc_list_h, dtype=self.work_dtype
                            ),
                            np.ascontiguousarray(
                                tb_lv - lev_start, dtype=np.int32
                            ),
                        )
                    )
                case_mats_t_h = np.ascontiguousarray(
                    [mat.T for mat in case_mats_list_h], dtype=self.work_dtype
                )
                cached_l4_h = (gather_idx, case_mats_t_h, lev_specs_h)
            else:
                gidx_c, cm_d, ls_d = self._list4_plan_cache[cache_key]
                cached_l4_h = (
                    gidx_c,
                    np.ascontiguousarray(
                        to_host(self.queue, cm_d).swapaxes(1, 2)
                    ),
                    [
                        (
                            int(tlev),
                            np.ascontiguousarray(to_host(self.queue, st_d)),
                            np.ascontiguousarray(to_host(self.queue, sb_d)),
                            np.ascontiguousarray(to_host(self.queue, cid_d)),
                            np.ascontiguousarray(to_host(self.queue, sc_d)),
                            np.ascontiguousarray(to_host(self.queue, dst_d)),
                        )
                        for tlev, _n_tb, st_d, sb_d, cid_d, sc_d, dst_d in ls_d
                    ],
                )
            self._list4_host_cache[cache_key] = cached_l4_h

        gather_idx_h, case_mats_t_h, lev_specs_h = cached_l4_h
        src_w0_h = np.asarray(
            to_host(self.queue, src_weights[0]), dtype=self.work_dtype
        )
        x_src_h = self._solver_calls.hold("list4 nodes", src_w0_h[gather_idx_h])
        if self.work_dtype == np.dtype(np.float32) and x_src_h.size > 0:
            x_src_h = flush_fp32_subnormals_native_c(
                x_src_h,
                out=self._solver_calls.empty(
                    "list4 nodes ftz", x_src_h.shape, np.float32
                ),
                thresh_buf=self._solver_calls.empty(
                    "list4 nodes ftz thresh", (1,), np.float32
                ),
            )
        for tlev, st_h, sb_h, cid_h, sc_h, dst_h in lev_specs_h:
            run_exp_list34_csr_native_c(
                x_src_h,
                case_mats_t_h,
                st_h,
                sb_h,
                cid_h,
                sc_h,
                dst_h,
                local_exps[tlev],
                accumulate=True,
            )
        return local_exps, _HostTimingFuture(time.perf_counter() - t_s)

    cl, cla = _require_pyopencl()
    t0 = cl.enqueue_marker(self.queue)
    if self._unequal_lists.active and int(lists.size) > 0:
        local_exps = self.local_expansion_zeros()
        strengths = src_weights[0]
        if not _is_cl_array(strengths):
            strengths = cla.to_device(self.queue, np.asarray(strengths))
        evt = self._unequal_lists.list4(
            target_or_target_parent_boxes,
            starts,
            lists,
            [strengths.with_queue(self.queue).astype(self.work_dtype)],
            [local_exps],
            wait_for=[t0, *strengths.events],
        )
        return local_exps, SumpyTimingFuture(
            self.queue,
            [],
            markers=(t0, cl.enqueue_marker(self.queue, wait_for=[evt])),
        )
    lists_h = np.asarray(to_host(self.queue, lists), dtype=np.int32)
    if lists_h.size == 0:
        if self._driver_skip_empty_stage_alloc:
            self._last_stage_zero = True
            return None, None
        return self.local_expansion_zeros(), SumpyTimingFuture(
            self.queue, [], markers=(t0, cl.enqueue_marker(self.queue))
        )

    local_exps = self.local_expansion_zeros()
    n_lists = int(lists_h.size)
    cache_key = (n_lists, int(starts.shape[0]))
    cached_l4 = self._list4_plan_cache.get(cache_key)
    if cached_l4 is None:
        starts_h = np.asarray(to_host(self.queue, starts), dtype=np.int64)
        totp_h = np.asarray(
            to_host(self.queue, target_or_target_parent_boxes), dtype=np.int32
        )
        coords = self.geometry.box_coords
        levels = self.geometry.box_levels
        q = self.quad_order
        n_q = q**3
        fine_q = list4_upsampled_q_order(q, self.list4_upsampling)
        ref_fine_nodes, up_mat = list4_upsampling_matrix(q, fine_q, 3)
        fine_unit = 0.5 * ref_fine_nodes

        uniq_sboxes, inv_s = np.unique(lists_h, return_inverse=True)
        n_us = int(uniq_sboxes.size)
        gather_idx = np.empty((n_us, n_q), dtype=np.int32)
        lstarts_s = self.traversal._structural_host["level_start_source_box_nrs"]
        sboxes_all = self.traversal._structural_host["source_boxes"]
        for slev in np.unique(levels[uniq_sboxes]).tolist():
            sel = np.flatnonzero(levels[uniq_sboxes] == slev)
            lev_all = sboxes_all[int(lstarts_s[slev]) : int(lstarts_s[slev + 1])]
            gidx_dev, _, _, _ = self._get_leaf_box_gather_and_mats(slev, lev_all)
            gidx_h = gidx_dev.get(queue=self.queue)
            pos = np.searchsorted(lev_all, uniq_sboxes[sel])
            gather_idx[sel] = gidx_h[pos]

        case_map: dict[tuple[int, int, int, int, int], int] = {}
        case_mats: list[np.ndarray] = []
        active_t_rows = np.flatnonzero(np.diff(starts_h) > 0)
        t_boxes_act = totp_h[active_t_rows]
        t_levs_act = levels[t_boxes_act]
        lev_specs: list[tuple[int, int, Any, Any, Any, Any, Any]] = []

        for tlev in np.unique(t_levs_act).tolist():
            sub_idx = np.flatnonzero(t_levs_act == tlev)
            rows_lv = active_t_rows[sub_idx]
            tb_lv = totp_h[rows_lv]
            b_t = self._root_extent * (0.5**tlev)
            gamma_t = self.kappa * b_t
            lev_start = int(self._level_start_box_nrs[tlev])

            st_lv = np.zeros(int(tb_lv.size) + 1, dtype=np.int32)
            sb_list: list[int] = []
            cid_list: list[int] = []
            sc_list: list[float] = []

            for i_row, row_idx in enumerate(rows_lv.tolist()):
                tb = int(totp_h[row_idx])
                tc = coords[tb]
                p0, p1 = int(starts_h[row_idx]), int(starts_h[row_idx + 1])
                for p_idx in range(p0, p1):
                    sb = int(lists_h[p_idx])
                    sl = int(levels[sb])
                    dlev = tlev - sl
                    ratio = 1 << dlev
                    sc = coords[sb]
                    off_x = int((2 * sc[0] + 1) * ratio - (2 * tc[0] + 1))
                    off_y = int((2 * sc[1] + 1) * ratio - (2 * tc[1] + 1))
                    off_z = int((2 * sc[2] + 1) * ratio - (2 * tc[2] + 1))
                    key = (
                        dlev,
                        off_x,
                        off_y,
                        off_z,
                        0 if self.kappa == 0.0 else tlev,
                    )
                    cid = case_map.get(key)
                    if cid is None:
                        cid = len(case_mats)
                        case_map[key] = cid
                        b_s = self._root_extent * (0.5**sl)
                        dx_p = 0.5 * off_x + (b_s / b_t) * fine_unit[0]
                        dy_p = 0.5 * off_y + (b_s / b_t) * fine_unit[1]
                        dz_p = 0.5 * off_z + (b_s / b_t) * fine_unit[2]
                        k_fine = eval_singular_solid_harmonics(
                            self.order, dx_p, dy_p, dz_p, kappa_b=gamma_t
                        )
                        p2l_mat = k_fine.T @ up_mat
                        case_mats.append(
                            np.ascontiguousarray(p2l_mat, dtype=self.work_dtype)
                        )
                    sb_list.append(int(inv_s[p_idx]))
                    cid_list.append(cid)
                    sc_list.append(1.0 / (4.0 * math.pi * b_t))
                st_lv[i_row + 1] = len(sb_list)

            st_dev = cla.to_device(self.queue, st_lv)
            lev_specs.append(
                (
                    tlev,
                    int(tb_lv.size),
                    st_dev,
                    cla.to_device(
                        self.queue, np.ascontiguousarray(sb_list, dtype=np.int32)
                    ),
                    cla.to_device(
                        self.queue,
                        np.ascontiguousarray(cid_list, dtype=np.int32),
                    ),
                    cla.to_device(
                        self.queue,
                        np.ascontiguousarray(sc_list, dtype=self.work_dtype),
                    ),
                    cla.to_device(
                        self.queue,
                        np.ascontiguousarray(tb_lv - lev_start, dtype=np.int32),
                    ),
                )
            )

        case_mats_dev = cla.to_device(
            self.queue, np.ascontiguousarray(case_mats, dtype=self.work_dtype)
        )
        cached_l4 = (gather_idx, case_mats_dev, lev_specs)
        self._list4_plan_cache[cache_key] = cached_l4

    gather_idx, case_mats_dev, lev_specs = cached_l4
    src_w0_h = np.asarray(
        to_host(self.queue, src_weights[0]), dtype=self.work_dtype
    )
    x_src_dev = cla.to_device(
        self.queue, np.ascontiguousarray(src_w0_h[gather_idx])
    )
    evt = t0
    spec_3 = (
        ("T_val", self.work_dtype),
        ("T_mat", self.work_dtype),
        ("T_out", self.work_dtype),
    )
    for tlev, n_tb, st_dev, sb_dev, cid_dev, sc_dev, dst_dev in lev_specs:
        evt = _launch_2d(
            _exp_list34_csr_acc_schedule,
            self.queue,
            self.config.transform,
            self.n_sh,
            n_tb,
            spec_3,
            {
                "x_src": x_src_dev,
                "case_mats": case_mats_dev,
                "pair_sbox": Rows(sb_dev, offsets=st_dev),
                "pair_case": Rows(cid_dev, offsets=st_dev),
                "pair_scale": Rows(sc_dev, offsets=st_dev),
                "dst_idx": dst_dev,
                "y_out": local_exps[tlev],
            },
            wait_for=[evt],
        )
        local_exps[tlev].add_event(evt)

    return local_exps, SumpyTimingFuture(
        self.queue,
        [],
        markers=(t0, cl.enqueue_marker(self.queue, wait_for=[evt])),
    )
