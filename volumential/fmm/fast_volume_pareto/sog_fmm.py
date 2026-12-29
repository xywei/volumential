# SPDX-License-Identifier: MIT
"""Uniform and adaptive 3D Laplace/Yukawa box code (FastSOGVolumeFMM)."""

from __future__ import annotations

import math
import time
from typing import Any, Literal

import numpy as np
from numpy.polynomial.legendre import leggauss

from volumential.fmm.fast_volume_pareto._dmk_tables import (
    _cached_unit_laplace_p2m_l2p,
)
from volumential.fmm.fast_volume_pareto._sog_fmm_stages import (
    _build_sparse_hierarchy_plan_safe,
    _build_sparse_level_m2l_plan_safe,
    _eval_irregular_sh_numpy_impl,
    _eval_m2p_numpy_impl,
    _eval_p2l_numpy_impl,
    _run_level_m2l_impl,
    _run_level_m2l_numpy_impl,
    _run_rsr_l2l_impl,
    _run_rsr_m2m_impl,
)
from volumential.fmm.fast_volume_pareto.list1_engine import FastSOGList1Engine
from volumential.fmm.fast_volume_pareto.octree import (
    CrossLevelPairGroup,
    CSRPairGroup,
    VolumeOctree3D,
)
from volumential.fmm.fast_volume_pareto.types import (
    _INV_4PI,
    _MAX_C_SH_P,
    ParetoBackend,
    ParetoKernelKind,
    ParetoVolumeTiming,
    _build_sh_2d_tables,
    _read_vmhwm_mb,
    pareto_native_c_available,
)


class FastSOGVolumeFMM:
    """Pareto-optimal uniform & adaptive 3D volume box code (Laplace & Yukawa).

    Combines:

    - **Near-field same-level List-1**: :class:`FastSOGList1Engine` (compiled
      C99 + OpenMP + AVX2/FMA 3-stage separable parity-folded SOG sweeps).
    - **Cross-level touching List-1 & leaf-to-leaf List-3/List-4**: zero-OOM
      1D separable SOG cross-level tables (KB storage, zero dense 3D matrices).
    - **Far-field List-2**: zero-JIT compiled C99+OpenMP 6-cone exponential
      M2L and :math:`O(p^3)` cyclic RSR M2M/L2L (reusing operator builders
      from :mod:`volumential.fmm.exp_m2l` and
      :mod:`volumential.fmm.fast_native_fmm`).
    - **Non-leaf adaptive List-3/List-4**: zero-storage compiled C99+OpenMP
      MAC-safe M2P/P2L and smooth Gauss--Legendre P2P.
    """

    def __init__(
        self,
        tree: VolumeOctree3D,
        *,
        quad_order: int,
        kernel: ParetoKernelKind = "laplace",
        kappa: float = 0.0,
        tol: float = 1.0e-9,
        order: int | None = None,
        use_merge_shift: bool = True,
        backend: ParetoBackend = "auto",
    ) -> None:
        t0 = time.perf_counter()
        self.tree: VolumeOctree3D = tree
        self.quad_order: int = int(quad_order)
        self.n_q: int = self.quad_order**3
        self.kernel: ParetoKernelKind = kernel
        self.kappa: float = float(kappa)
        self.tol: float = float(tol)
        self.backend: ParetoBackend = backend
        self.n_leaves: int = tree.n_leaves
        self.n_dof: int = self.n_leaves * self.n_q

        # Unit Gauss-Legendre nodes and weights on [-0.5, 0.5]^3
        xi_raw, w_raw = leggauss(self.quad_order)
        xi_u = 0.5 * xi_raw
        w_u = 0.5 * w_raw
        gx, gy, gz = np.meshgrid(xi_u, xi_u, xi_u, indexing="ij")
        self._unit_pts = np.ascontiguousarray(
            np.column_stack((gx.ravel(), gy.ravel(), gz.ravel())), dtype=np.float64
        )
        self._unit_w = np.ascontiguousarray(
            np.einsum("i,j,k->ijk", w_u, w_u, w_u).ravel(), dtype=np.float64
        )

        # 1. Build FastSOGList1Engine(s)
        need_cross = not tree.is_uniform
        self._sog_by_level: dict[int, FastSOGList1Engine] = {}
        self._same_topos = tree.same_level_leaf_topologies()
        if self.kernel == "laplace":
            # Scale-invariant: ONE unit-box SOG engine serves ALL levels!
            self._unit_sog = FastSOGList1Engine(
                self.quad_order,
                kernel="laplace",
                kappa=0.0,
                box_extent=1.0,
                tol=self.tol,
                cross_level=need_cross,
            )
            for lev in self._same_topos:
                self._sog_by_level[lev] = self._unit_sog
        else:
            self._unit_sog = None
            active_levels = set(self._same_topos.keys())
            if need_cross:
                for grp in (
                    tree.cross_list1_c2f,
                    tree.cross_list1_f2c,
                    tree.cross_list34_c2f,
                    tree.cross_list34_f2c,
                ):
                    if grp.n_pairs > 0:
                        active_levels.update(
                            int(x) for x in np.unique(grp.pair_coarse_level)
                        )
            for lev in sorted(active_levels):
                h_l = tree.root_extent * (0.5**lev)
                self._sog_by_level[lev] = FastSOGList1Engine(
                    self.quad_order,
                    kernel="yukawa",
                    kappa=self.kappa,
                    box_extent=h_l,
                    tol=self.tol,
                    cross_level=need_cross,
                )

        # 2. Far-field ExpM2L hierarchy (only needed if tree.max_level >= 2)
        self._has_far: bool = tree.max_level >= 2
        self.order: int = 0
        self.n_sh: int = 0
        self._m2l_plans: dict[int, Any] = {}
        self._hier_plans: dict[int, Any] = {}
        self._p2m_mats: dict[int, np.ndarray] = {}
        self._l2p_mats_t: dict[int, np.ndarray] = {}
        self._scratch: Any = None
        self._wh_signs: np.ndarray = np.empty(0, dtype=np.float64)
        self._par_xor: np.ndarray = np.empty((0, 0), dtype=np.int32)
        self._a_nm: np.ndarray = np.empty(0, dtype=np.float64)
        self._b_nm: np.ndarray = np.empty(0, dtype=np.float64)
        self._sec_c: np.ndarray = np.empty(0, dtype=np.float64)
        self._sub_c: np.ndarray = np.empty(0, dtype=np.float64)

        if self._has_far:
            from volumential.fmm.exp_m2l import (
                eval_regular_solid_harmonics,
                select_exp_m2l_order,
            )
            from volumential.fmm.fast_native_fmm import _get_host_level_m2l_ops
            from volumential.fmm.pde_recurrence.recurrences import (
                laplace_3d_recurrence_tables,
            )

            max_kb = self.kappa * tree.root_extent * (0.5 ** min(2, tree.max_level))
            order_tol = (
                self.tol if self.tol <= 1.0e-9 else (0.05 * self.tol)
            )
            base_p = select_exp_m2l_order(order_tol, kappa_b=max_kb)
            if self.tol <= 2.0e-9:
                base_p = max(base_p, 25)
            if self.tol <= 2.0e-10:
                base_p = max(base_p, 27)
            if not tree.is_uniform:
                # Ensure MAC rho <= 0.36 converges below tol for List-3/4 M2P/P2L
                mac_p = math.ceil(math.log(0.1 * self.tol) / math.log(0.36))
                base_p = max(base_p, min(mac_p, _MAX_C_SH_P))
            self.order = int(base_p if order is None else order)
            self.n_sh = (self.order + 1) ** 2
            work_dt = np.dtype(np.float64)
            m2l_tol = max(1.0e-13, 0.25 * self.tol)

            # Build per-level ExpM2L & O(p^3) RSR plans for levels 2..max_level
            for lev in range(2, tree.n_levels):
                b0 = int(tree.level_starts[lev])
                b1 = int(tree.level_starts[lev + 1])
                if b1 <= b0:
                    continue
                b_l = tree.root_extent * (0.5**lev)
                ops = _get_host_level_m2l_ops(
                    self.order, b_l, self.kappa, m2l_tol, work_dt
                )
                self._m2l_plans[lev] = _build_sparse_level_m2l_plan_safe(
                    lev,
                    tree.box_coords[b0:b1],
                    ops,
                    work_dt,
                    use_merge_shift=use_merge_shift,
                )

            for plev in range(2, tree.max_level):
                pb0 = int(tree.level_starts[plev])
                pb1 = int(tree.level_starts[plev + 1])
                cb0 = int(tree.level_starts[plev + 1])
                cb1 = int(tree.level_starts[plev + 2])
                if pb1 > pb0 and cb1 > cb0:
                    hp = _build_sparse_hierarchy_plan_safe(
                        plev,
                        tree.box_coords[pb0:pb1],
                        tree.box_coords[cb0:cb1],
                        order=self.order,
                        root_extent=tree.root_extent,
                        kappa=self.kappa,
                        work_dtype=work_dt,
                        use_rsr=True,
                    )
                    if hp is not None:
                        self._hier_plans[plev] = hp

            # P2M & L2P matrices (one shared unit matrix for Laplace!)
            if self.kernel == "laplace":
                p2m_u, l2p_u = _cached_unit_laplace_p2m_l2p(
                    self.order, self.quad_order
                )
                for lev in self._same_topos:
                    self._p2m_mats[lev] = p2m_u
                    self._l2p_mats_t[lev] = l2p_u
            else:
                for lev in self._same_topos:
                    h_l = tree.root_extent * (0.5**lev)
                    r_mat = eval_regular_solid_harmonics(
                        self.order,
                        self._unit_pts[:, 0],
                        self._unit_pts[:, 1],
                        self._unit_pts[:, 2],
                        kappa_b=self.kappa * h_l,
                    )
                    self._p2m_mats[lev] = np.ascontiguousarray(
                        ((h_l**3) * self._unit_w)[:, None] * r_mat,
                        dtype=np.float64,
                    )
                    self._l2p_mats_t[lev] = np.ascontiguousarray(
                        r_mat.T, dtype=np.float64
                    )

            if not tree.is_uniform:
                a_nm, b_nm, _, sec_c, sub_c = laplace_3d_recurrence_tables(
                    self.order
                )
                self._a_nm = np.ascontiguousarray(a_nm, dtype=np.float64)
                self._b_nm = np.ascontiguousarray(b_nm, dtype=np.float64)
                self._sec_c = np.ascontiguousarray(sec_c, dtype=np.float64)
                self._sub_c = np.ascontiguousarray(sub_c, dtype=np.float64)
                (
                    self._a_mat_2d,
                    self._b_mat_2d,
                    self._sec_shift_2d,
                    self._sh_cos_2d,
                    self._sh_sin_2d,
                ) = _build_sh_2d_tables(
                    self.order, self._a_nm, self._b_nm, self._sec_c, self._sub_c
                )

        self._dmk_buf_pool: dict[
            tuple[str, tuple[int, ...]], np.ndarray
        ] = {}
        self.setup_time_s: float = time.perf_counter() - t0
        self.last_timing: ParetoVolumeTiming | None = None

    def _dmk_tmp(self, slot: str, shape: tuple[int, ...]) -> np.ndarray:
        """Return a reusable scratch buffer for small DMK tensors (<= 1 MiB)."""
        nbytes = 8
        for d in shape:
            nbytes *= d
        if nbytes <= 1_000_000:
            key = (slot, shape)
            arr = self._dmk_buf_pool.get(key)
            if arr is not None:
                return arr
            arr = np.empty(shape, dtype=np.float64)
            if len(self._dmk_buf_pool) < 12:
                self._dmk_buf_pool[key] = arr
            return arr
        return np.empty(shape, dtype=np.float64)

    def _apply_cross_group(
        self,
        direction: Literal["c2f", "f2c"],
        grp: CrossLevelPairGroup,
        f_leaves: np.ndarray,
        out_leaves: np.ndarray,
    ) -> int:
        """Apply a cross-level pair group via 1D separable SOG, returning FLOPs."""
        if grp.n_pairs == 0:
            return 0
        if self.kernel == "laplace":
            assert self._unit_sog is not None
            h_coarse = self.tree.root_extent * (
                0.5 ** grp.pair_coarse_level.astype(np.float64)
            )
            scales = np.ascontiguousarray(h_coarse * h_coarse, dtype=np.float64)
            self._unit_sog.apply_cross_level(
                direction,
                grp.tgt_leaf_ids,
                grp.group_starts,
                grp.pair_src_leaf,
                grp.pair_sx,
                grp.pair_sy,
                grp.pair_sz,
                scales,
                f_leaves,
                out_leaves,
                backend=self.backend,
            )
            return (
                grp.n_pairs
                * 6
                * (self.quad_order**4)
                * max(1, self._unit_sog.n_terms // 2)
            )

        # Yukawa: dispatch per distinct coarse level
        flops = 0
        for c_lev in np.unique(grp.pair_coarse_level):
            cl = int(c_lev)
            eng = self._sog_by_level[cl]
            h_c = self.tree.root_extent * (0.5**cl)
            # Filter pairs belonging to this coarse level
            rows: list[tuple[int, int, int, int, int]] = []
            for g in range(int(grp.tgt_leaf_ids.size)):
                tl = int(grp.tgt_leaf_ids[g])
                for ip in range(
                    int(grp.group_starts[g]), int(grp.group_starts[g + 1])
                ):
                    if int(grp.pair_coarse_level[ip]) == cl:
                        rows.append(
                            (
                                tl,
                                int(grp.pair_src_leaf[ip]),
                                int(grp.pair_sx[ip]),
                                int(grp.pair_sy[ip]),
                                int(grp.pair_sz[ip]),
                            )
                        )
            if not rows:
                continue
            tgts: list[int] = []
            starts: list[int] = [0]
            srcs, sxs, sys_, szs = [], [], [], []
            prev_t = -1
            for t, s, sx, sy, sz in rows:
                if t != prev_t:
                    if prev_t >= 0:
                        starts.append(len(srcs))
                    tgts.append(t)
                    prev_t = t
                srcs.append(s)
                sxs.append(sx)
                sys_.append(sy)
                szs.append(sz)
            starts.append(len(srcs))
            scales = np.full(len(srcs), h_c * h_c, dtype=np.float64)
            eng.apply_cross_level(
                direction,
                np.ascontiguousarray(tgts, dtype=np.int32),
                np.ascontiguousarray(starts, dtype=np.int32),
                np.ascontiguousarray(srcs, dtype=np.int32),
                np.ascontiguousarray(sxs, dtype=np.int32),
                np.ascontiguousarray(sys_, dtype=np.int32),
                np.ascontiguousarray(szs, dtype=np.int32),
                scales,
                f_leaves,
                out_leaves,
                backend=self.backend,
            )
            flops += len(srcs) * 6 * (self.quad_order**4) * max(1, eng.n_terms // 2)
        return flops

    def solve(self, f_leaves: np.ndarray) -> np.ndarray:
        """Evaluate the 3D volume potential on leaf densities *f_leaves*.

        :arg f_leaves: Nodal source values of shape ``(n_leaves, q^3)`` or
            flat ``(n_dof,)``.
        :returns: Volume potential matching the shape of *f_leaves*.
        """
        arr = np.asarray(f_leaves, dtype=np.float64)
        orig_shape = arr.shape
        if arr.ndim == 1 and arr.size == self.n_dof:
            f_2d = np.ascontiguousarray(
                arr.reshape(self.n_leaves, self.n_q), dtype=np.float64
            )
        elif arr.shape == (self.n_leaves, self.n_q):
            f_2d = np.ascontiguousarray(arr, dtype=np.float64)
        else:
            raise ValueError(
                f"Expected f_leaves shape {(self.n_leaves, self.n_q)} or "
                f"({self.n_dof},), got {arr.shape}"
            )

        t_tot0 = time.perf_counter()
        out = np.zeros((self.n_leaves, self.n_q), dtype=np.float64)
        counted_flops = 0

        # 1. Near-field same-level List-1 via FastSOGList1Engine
        t0 = time.perf_counter()
        for lev, (lids, topo) in self._same_topos.items():
            eng = self._sog_by_level[lev]
            h_l = self.tree.root_extent * (0.5**lev)
            out_scale = (h_l * h_l) if self.kernel == "laplace" else 1.0
            if lids.size == self.n_leaves:
                eng.apply_sparse_level(
                    topo, f_2d, out_s0=out, out_scale=out_scale, backend=self.backend
                )
            else:
                f_sub = np.ascontiguousarray(f_2d[lids], dtype=np.float64)
                u_sub = eng.apply_sparse_level(
                    topo, f_sub, out_scale=out_scale, backend=self.backend
                )
                out[lids] += u_sub
                del f_sub, u_sub
            eng._sog_ws_cache.clear()
            counted_flops += eng.flop_report().total_flops_per_box * int(lids.size)
        if self._unit_sog is not None:
            self._unit_sog._sog_ws_cache.clear()
        for eng_l in self._sog_by_level.values():
            eng_l._sog_ws_cache.clear()
        t_near = time.perf_counter() - t0

        # 2. Cross-level List-1 & leaf-to-leaf List-3/List-4 (1D separable SOG)
        t0 = time.perf_counter()
        if not self.tree.is_uniform:
            counted_flops += self._apply_cross_group(
                "c2f", self.tree.cross_list1_c2f, f_2d, out
            )
            counted_flops += self._apply_cross_group(
                "f2c", self.tree.cross_list1_f2c, f_2d, out
            )
            counted_flops += self._apply_cross_group(
                "c2f", self.tree.cross_list34_c2f, f_2d, out
            )
            counted_flops += self._apply_cross_group(
                "f2c", self.tree.cross_list34_f2c, f_2d, out
            )
            if self.tree.list34_p2p.n_pairs > 0:
                p2p = self.tree.list34_p2p
                use_native_p2p = (
                    self.backend in ("auto", "c") and pareto_native_c_available()
                )
                if use_native_p2p:
                    from loopty import Rows

                    from volumential.fmm._pareto_kernels import (
                        native_c_pareto_kernel,
                    )

                    k_p2p = native_c_pareto_kernel(
                        "smooth_p2p",
                        "<f8",
                        is_yukawa=(self.kappa > 0.0),
                        parallel=True,
                    )
                    k_p2p(
                        np.ascontiguousarray(p2p.tgt_ids, dtype=np.int32),
                        Rows(
                            np.ascontiguousarray(p2p.src_ids, dtype=np.int32),
                            offsets=np.ascontiguousarray(
                                p2p.group_starts, dtype=np.int32
                            ),
                        ),
                        self._unit_pts,
                        self._unit_w,
                        self.tree.leaf_centers,
                        self.tree.leaf_h,
                        float(self.kappa),
                        f_2d,
                        out,
                    )
                else:
                    for g in range(int(p2p.tgt_ids.size)):
                        tl = int(p2p.tgt_ids[g])
                        t_pts = (
                            self.tree.leaf_centers[tl][None, :]
                            + self.tree.leaf_h[tl] * self._unit_pts
                        )
                        for ip in range(
                            int(p2p.group_starts[g]), int(p2p.group_starts[g + 1])
                        ):
                            sl = int(p2p.src_ids[ip])
                            s_pts = (
                                self.tree.leaf_centers[sl][None, :]
                                + self.tree.leaf_h[sl] * self._unit_pts
                            )
                            diff = t_pts[:, None, :] - s_pts[None, :, :]
                            r = np.sqrt(np.sum(diff * diff, axis=2))
                            g_k = (
                                (_INV_4PI / r)
                                if self.kappa == 0.0
                                else (_INV_4PI * np.exp(-self.kappa * r) / r)
                            )
                            w_s = (
                                (self.tree.leaf_h[sl] ** 3) * self._unit_w * f_2d[sl]
                            )
                            out[tl] += g_k @ w_s
                counted_flops += p2p.n_pairs * self.n_q * self.n_q * 12
        t_cross = time.perf_counter() - t0

        # 3. Far-field List-2 (+ non-leaf List-3 M2P & List-4 P2L)
        t0 = time.perf_counter()
        if self._has_far:
            use_native = (
                self.backend in ("auto", "c") and pareto_native_c_available()
            )
            if self.backend == "c" and not use_native:
                raise RuntimeError(
                    "Compiled Loopty Pareto backend requested but unavailable"
                )

            mpoles_all = np.zeros((self.tree.n_boxes, self.n_sh), dtype=np.float64)
            locals_all = np.zeros((self.tree.n_boxes, self.n_sh), dtype=np.float64)

            # 3a. P2M at every leaf level >= 2
            for lev, (lids, _) in self._same_topos.items():
                if lev < 2:
                    continue
                b_ids = self.tree.leaf_box_ids[lids]
                p2m_m = self._p2m_mats[lev]
                vol_scale = (
                    (self.tree.root_extent * (0.5**lev)) ** 3
                    if self.kernel == "laplace"
                    else 1.0
                )
                f_src = (
                    f_2d
                    if lids.size == self.n_leaves
                    else np.ascontiguousarray(f_2d[lids])
                )
                if use_native:
                    from volumential.fmm._pareto_kernels import (
                        native_c_pareto_kernel,
                    )

                    mp_sub = np.empty((int(lids.size), self.n_sh), dtype=np.float64)
                    k_mm = native_c_pareto_kernel(
                        "batched_matmul",
                        "<f8",
                        accumulate=False,
                        parallel=(lids.size >= 4),
                    )
                    k_mm(f_src, p2m_m, mp_sub)
                    if vol_scale != 1.0:
                        mp_sub *= vol_scale
                    mpoles_all[b_ids] = mp_sub
                else:
                    mpoles_all[b_ids] = (f_src @ p2m_m) * vol_scale
                counted_flops += 2 * int(lids.size) * self.n_q * self.n_sh

            # 3b. Upward O(p^3) RSR M2M from max_level - 1 down to 2
            for plev in range(self.tree.max_level - 1, 1, -1):
                hp = self._hier_plans.get(plev)
                if hp is None:
                    continue
                pb0, pb1 = (
                    int(self.tree.level_starts[plev]),
                    int(self.tree.level_starts[plev + 1]),
                )
                cb0, cb1 = (
                    int(self.tree.level_starts[plev + 1]),
                    int(self.tree.level_starts[plev + 2]),
                )
                mp_p = np.ascontiguousarray(mpoles_all[pb0:pb1])
                mp_c = np.ascontiguousarray(mpoles_all[cb0:cb1])
                self._run_rsr_m2m(hp, mp_c, mp_p, use_native)
                mpoles_all[pb0:pb1] = mp_p

            # 3c. List-2 zero-JIT 6-cone ExpM2L at levels 2..max_level
            for lev, plan in self._m2l_plans.items():
                b0, b1 = (
                    int(self.tree.level_starts[lev]),
                    int(self.tree.level_starts[lev + 1]),
                )
                mp_l = np.ascontiguousarray(mpoles_all[b0:b1])
                loc_l = np.zeros((b1 - b0, self.n_sh), dtype=np.float64)
                self._run_level_m2l(plan, mp_l, loc_l, use_native)
                locals_all[b0:b1] += loc_l
                counted_flops += int(plan.n_total_pairs) * self.n_sh * 8

            # 3d. Non-leaf adaptive List-3 M2P & List-4 P2L (zero stored matrices!)
            if not self.tree.is_uniform:
                l3 = self.tree.list3_m2p
                if l3.n_pairs > 0:
                    if use_native:
                        from loopty import Rows

                        from volumential.fmm._pareto_kernels import (
                            native_c_pareto_kernel,
                        )

                        k_m2p = native_c_pareto_kernel(
                            "sh_m2p",
                            "<f8",
                            is_yukawa=(self.kappa > 0.0),
                            parallel=True,
                        )
                        k_m2p(
                            np.ascontiguousarray(l3.tgt_ids, dtype=np.int32),
                            Rows(
                                np.ascontiguousarray(l3.src_ids, dtype=np.int32),
                                offsets=np.ascontiguousarray(
                                    l3.group_starts, dtype=np.int32
                                ),
                            ),
                            self._unit_pts,
                            self.tree.leaf_centers,
                            self.tree.leaf_h,
                            self.tree.box_centers,
                            self.tree.box_h,
                            float(self.kappa),
                            self._a_mat_2d,
                            self._b_mat_2d,
                            self._sec_shift_2d,
                            self._sh_cos_2d,
                            self._sh_sin_2d,
                            mpoles_all,
                            out,
                        )
                    else:
                        self._eval_m2p_numpy(l3, mpoles_all, out)
                    counted_flops += l3.n_pairs * self.n_q * self.n_sh * 4

                l4 = self.tree.list4_p2l
                if l4.n_pairs > 0:
                    if use_native:
                        from loopty import Rows

                        from volumential.fmm._pareto_kernels import (
                            native_c_pareto_kernel,
                        )

                        k_p2l = native_c_pareto_kernel(
                            "sh_p2l",
                            "<f8",
                            is_yukawa=(self.kappa > 0.0),
                            parallel=True,
                        )
                        k_p2l(
                            np.ascontiguousarray(l4.tgt_ids, dtype=np.int32),
                            Rows(
                                np.ascontiguousarray(l4.src_ids, dtype=np.int32),
                                offsets=np.ascontiguousarray(
                                    l4.group_starts, dtype=np.int32
                                ),
                            ),
                            self._unit_pts,
                            self._unit_w,
                            self.tree.leaf_centers,
                            self.tree.leaf_h,
                            self.tree.box_centers,
                            self.tree.box_h,
                            float(self.kappa),
                            self._a_mat_2d,
                            self._b_mat_2d,
                            self._sec_shift_2d,
                            self._sh_cos_2d,
                            self._sh_sin_2d,
                            f_2d,
                            locals_all,
                        )
                    else:
                        self._eval_p2l_numpy(l4, f_2d, locals_all)
                    counted_flops += l4.n_pairs * self.n_q * self.n_sh * 4

            # 3e. Downward O(p^3) RSR L2L from 2 to max_level - 1
            del mpoles_all
            for plev in range(2, self.tree.max_level):
                hp = self._hier_plans.get(plev)
                if hp is None:
                    continue
                pb0, pb1 = (
                    int(self.tree.level_starts[plev]),
                    int(self.tree.level_starts[plev + 1]),
                )
                cb0, cb1 = (
                    int(self.tree.level_starts[plev + 1]),
                    int(self.tree.level_starts[plev + 2]),
                )
                loc_p = np.ascontiguousarray(locals_all[pb0:pb1])
                loc_c = np.ascontiguousarray(locals_all[cb0:cb1])
                self._run_rsr_l2l(hp, loc_p, loc_c, use_native)
                locals_all[cb0:cb1] = loc_c

            # 3f. L2P at every leaf level >= 2
            for lev, (lids, _) in self._same_topos.items():
                if lev < 2:
                    continue
                b_ids = self.tree.leaf_box_ids[lids]
                l2p_t = self._l2p_mats_t[lev]
                loc_sub = np.ascontiguousarray(locals_all[b_ids])
                if use_native and lids.size == self.n_leaves:
                    from volumential.fmm._pareto_kernels import (
                        native_c_pareto_kernel,
                    )

                    k_mm_a = native_c_pareto_kernel(
                        "batched_matmul",
                        "<f8",
                        accumulate=True,
                        parallel=(lids.size >= 4),
                    )
                    k_mm_a(loc_sub, l2p_t, out)
                elif use_native:
                    from volumential.fmm._pareto_kernels import (
                        native_c_pareto_kernel,
                    )

                    u_sub = np.empty((int(lids.size), self.n_q), dtype=np.float64)
                    k_mm_w = native_c_pareto_kernel(
                        "batched_matmul",
                        "<f8",
                        accumulate=False,
                        parallel=(lids.size >= 4),
                    )
                    k_mm_w(loc_sub, l2p_t, u_sub)
                    out[lids] += u_sub
                elif lids.size == self.n_leaves:
                    out += loc_sub @ l2p_t
                else:
                    out[lids] += loc_sub @ l2p_t
                counted_flops += 2 * int(lids.size) * self.n_q * self.n_sh
        t_far = time.perf_counter() - t0

        t_tot = time.perf_counter() - t_tot0
        self.last_timing = ParetoVolumeTiming(
            setup_s=self.setup_time_s,
            near_s=t_near,
            far_s=t_far,
            cross_level_s=t_cross,
            total_s=t_tot,
            counted_flops=counted_flops,
            attained_gflops=(counted_flops / max(t_tot, 1.0e-12)) * 1.0e-9,
            peak_rss_mb=_read_vmhwm_mb(),
            n_boxes=self.tree.n_boxes,
            n_leaves=self.n_leaves,
            n_dof=self.n_dof,
        )
        return out.reshape(orig_shape)

    def _run_rsr_m2m(
        self, hp: Any, mp_c: np.ndarray, mp_p: np.ndarray, use_native: bool
    ) -> None:
        """Execute zero-JIT O(p^3) RSR M2M via Loopty Native-C or NumPy fallback."""
        return _run_rsr_m2m_impl(self, hp, mp_c, mp_p, use_native)

    def _run_rsr_l2l(
        self, hp: Any, loc_p: np.ndarray, loc_c: np.ndarray, use_native: bool
    ) -> None:
        """Execute zero-JIT O(p^3) RSR L2L via Loopty Native-C or NumPy fallback."""
        return _run_rsr_l2l_impl(self, hp, loc_p, loc_c, use_native)

    def _run_level_m2l(
        self, plan: Any, mp_lev: np.ndarray, loc_lev: np.ndarray, use_native: bool
    ) -> None:
        """Execute zero-JIT 6-cone ExpM2L via Loopty Native-C or NumPy."""
        return _run_level_m2l_impl(self, plan, mp_lev, loc_lev, use_native)

    def _run_level_m2l_numpy(
        self, plan: Any, mp_lev: np.ndarray, loc_lev: np.ndarray
    ) -> None:
        """Pure-NumPy fallback for 6-cone ExpM2L (zero external JIT)."""
        return _run_level_m2l_numpy_impl(self, plan, mp_lev, loc_lev)

    def _eval_irregular_sh_numpy(
        self, dx: np.ndarray, dy: np.ndarray, dz: np.ndarray, kappa_b: float
    ) -> np.ndarray:
        """Pure-NumPy irregular Schmidt solid harmonics matching C99 kernel."""
        return _eval_irregular_sh_numpy_impl(self, dx, dy, dz, kappa_b)

    def _eval_m2p_numpy(
        self, l3: CSRPairGroup, mpoles_all: np.ndarray, out: np.ndarray
    ) -> None:
        """Pure-NumPy fallback for adaptive List-3 M2P."""
        return _eval_m2p_numpy_impl(self, l3, mpoles_all, out)

    def _eval_p2l_numpy(
        self, l4: CSRPairGroup, f_2d: np.ndarray, locals_all: np.ndarray
    ) -> None:
        """Pure-NumPy fallback for adaptive List-4 P2L."""
        return _eval_p2l_numpy_impl(self, l4, f_2d, locals_all)
