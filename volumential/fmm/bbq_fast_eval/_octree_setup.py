# SPDX-License-Identifier: MIT
"""Octree construction and translation-matrix setup for compiled 3D FMM."""

from __future__ import annotations

from typing import Any

import numpy as np

from volumential.fmm.bbq_fast_eval._backend import (
    _can_use_compiled,
    _f64p,
    _get_bbq_fast_lib,
)
from volumential.fmm.bbq_fast_eval._quadrature import (
    _cached_check_sphere_basis,
    _select_ball_order,
)
from volumential.fmm.bbq_fast_eval.specs import FastBBQOperatorSpec
from volumential.fmm.compressed_bbq import (
    IntrinsicPatchSurface,
    eval_bbq_outgoing_and_grad,
    eval_bbq_regular_basis,
)


class _CompiledOctreeFarFieldBase:
    """Setup and translation precomputation for ``_CompiledOctreeFarField``."""

    def __init__(
        self,
        surface: IntrinsicPatchSurface,
        spec: FastBBQOperatorSpec,
        *,
        tol: float = 1e-9,
        order_fmm: int | None = None,
        sep_factor: float = 1.95,
        cache_m2l: bool = False,
        n_threads: int = 0,
        use_compiled: bool = True,
    ) -> None:
        self.surface = surface
        self.spec = spec
        self.tol = float(tol)
        self.cache_m2l = bool(cache_m2l)
        self.n_threads = int(n_threads)
        self.order_fmm = (
            _select_ball_order(tol) if order_fmm is None else int(order_fmm)
        )
        self.use_compiled = _can_use_compiled(
            surface, self.order_fmm, bool(use_compiled)
        )
        self.n_modes = (self.order_fmm + 1) * (self.order_fmm + 1)
        self.sep_factor = float(sep_factor)

        n_p = surface.n_panels
        nodes = surface.nodes
        mins = np.min(nodes, axis=0)
        maxs = np.max(nodes, axis=0)
        span = float(np.max(maxs - mins))
        if span <= 0.0:
            span = 1.0
        pad = 1e-5 * span
        extent = span + 2.0 * pad
        origin = 0.5 * (mins + maxs) - 0.5 * extent

        # Select octree depth L so nonempty leaf boxes hold ~1-4 patches
        if n_p <= 24:
            lev = 0
        elif n_p <= 44:
            lev = 2
        elif n_p <= 450:
            lev = 3
        elif n_p <= 1800:
            lev = 4
        elif n_p <= 7200:
            lev = 5
        else:
            lev = 6
        self.level = lev
        self.enabled = lev >= 2

        # Flat SoA source geometry arrays
        self._sx = np.ascontiguousarray(nodes[:, 0], dtype=np.float64)
        self._sy = np.ascontiguousarray(nodes[:, 1], dtype=np.float64)
        self._sz = np.ascontiguousarray(nodes[:, 2], dtype=np.float64)
        nrms = surface.normals
        self._snx = np.ascontiguousarray(nrms[:, 0], dtype=np.float64)
        self._sny = np.ascontiguousarray(nrms[:, 1], dtype=np.float64)
        self._snz = np.ascontiguousarray(nrms[:, 2], dtype=np.float64)

        self.panel_to_leaf = np.zeros(n_p, dtype=np.int32)
        self.pt_to_leaf = np.zeros(surface.n_nodes, dtype=np.int32)
        self.near_panels: list[tuple[int, ...]] = []
        self.far_panels: list[tuple[int, ...]] = []
        self._levels_data: list[dict[str, Any]] = []
        self._chk_dirs, self._chk_wts, self._y_chk_T = _cached_check_sphere_basis(
            self.order_fmm
        )
        self._n_chk = int(self._chk_dirs.shape[0])
        self.storage_floats = 0

        if not self.enabled:
            self.n_leaves = 1
            self.leaf_centers = np.ascontiguousarray(
                np.mean(surface.panel_centers, axis=0, keepdims=True),
                dtype=np.float64,
            )
            self.leaf_radius = float(
                np.max(np.linalg.norm(nodes - self.leaf_centers[0], axis=-1))
            )
            for i in range(n_p):
                self.near_panels.append(tuple(j for j in range(n_p) if j != i))
                self.far_panels.append(())
            return

        # Build uniform octree hierarchy from lev down to level 2
        nb = 1 << lev
        side = extent / float(nb)
        c_p = surface.panel_centers
        ijk = np.clip(
            np.floor((c_p - origin[None, :]) / side).astype(np.int32), 0, nb - 1
        )
        keys = (ijk[:, 0] * nb + ijk[:, 1]) * nb + ijk[:, 2]
        uniq_keys, inv = np.unique(keys, return_inverse=True)
        n_leaves = int(uniq_keys.size)
        self.n_leaves = n_leaves
        self.panel_to_leaf = np.ascontiguousarray(inv, dtype=np.int32)
        self.pt_to_leaf = np.ascontiguousarray(
            np.repeat(self.panel_to_leaf, surface.n_b), dtype=np.int32
        )

        # CSR panels per leaf box
        order_p = np.argsort(inv, kind="stable").astype(np.int32)
        counts = np.bincount(inv, minlength=n_leaves).astype(np.int32)
        leaf_panel_ptr = np.zeros(n_leaves + 1, dtype=np.int32)
        np.cumsum(counts, out=leaf_panel_ptr[1:])
        self._leaf_panel_ptr = leaf_panel_ptr
        self._leaf_panels = np.ascontiguousarray(order_p, dtype=np.int32)

        # Build box geometry and hierarchy for levels [2, ..., lev]
        # Leaf coordinates and centers
        liz = uniq_keys % nb
        lrem = uniq_keys // nb
        liy = lrem % nb
        lix = lrem // nb
        leaf_ijk = np.column_stack((lix, liy, liz)).astype(np.int32)
        leaf_centers = origin[None, :] + (leaf_ijk.astype(np.float64) + 0.5) * side

        # Actual per-box enclosing radii at leaf level
        leaf_box_radii = np.empty(n_leaves, dtype=np.float64)
        leaf_pts_by_box: list[np.ndarray] = []
        for b in range(n_leaves):
            ps, pe = int(leaf_panel_ptr[b]), int(leaf_panel_ptr[b + 1])
            pids = order_p[ps:pe]
            pts_b = surface.panel_nodes[pids].reshape(-1, 3)
            leaf_pts_by_box.append(pts_b)
            leaf_box_radii[b] = float(
                np.max(np.linalg.norm(pts_b - leaf_centers[b], axis=-1))
            )
        self.leaf_centers = np.ascontiguousarray(leaf_centers, dtype=np.float64)
        self.leaf_box_radii = leaf_box_radii
        self.leaf_radius = float(max(float(np.max(leaf_box_radii)), 0.5 * side))

        # Construct level hierarchy (from coarse level 2 up to leaf level `lev`)
        cur_ijk = leaf_ijk
        cur_centers = self.leaf_centers
        cur_box_radii = leaf_box_radii
        cur_pts_by_box = leaf_pts_by_box
        cur_radius = self.leaf_radius
        cur_side = side
        level_dicts: dict[int, dict[str, Any]] = {}

        for lv in range(lev, 1, -1):
            n_b_lv = int(cur_ijk.shape[0])
            level_dicts[lv] = {
                "level": lv,
                "n_boxes": n_b_lv,
                "ijk": cur_ijk,
                "centers": np.ascontiguousarray(cur_centers, dtype=np.float64),
                "side": float(cur_side),
                "radius": float(cur_radius),
                "box_radii": np.ascontiguousarray(cur_box_radii, dtype=np.float64),
            }
            if lv > 2:
                p_ijk = cur_ijk // 2
                p_nb = 1 << (lv - 1)
                p_keys = (p_ijk[:, 0] * p_nb + p_ijk[:, 1]) * p_nb + p_ijk[:, 2]
                up_keys, p_inv = np.unique(p_keys, return_inverse=True)
                level_dicts[lv]["parent_of"] = np.ascontiguousarray(
                    p_inv, dtype=np.int32
                )
                level_dicts[lv]["octant_of"] = np.ascontiguousarray(
                    (cur_ijk[:, 0] & 1) * 4
                    + (cur_ijk[:, 1] & 1) * 2
                    + (cur_ijk[:, 2] & 1),
                    dtype=np.int32,
                )
                piz = up_keys % p_nb
                prem = up_keys // p_nb
                piy = prem % p_nb
                pix = prem // p_nb
                next_ijk = np.column_stack((pix, piy, piz)).astype(np.int32)
                next_side = 2.0 * cur_side
                next_centers = (
                    origin[None, :] + (next_ijk.astype(np.float64) + 0.5) * next_side
                )
                n_par = int(up_keys.size)
                next_pts_by_box: list[np.ndarray] = []
                next_box_radii = np.empty(n_par, dtype=np.float64)
                for pb in range(n_par):
                    ch_ids = np.flatnonzero(p_inv == pb)
                    pts_pb = np.vstack([cur_pts_by_box[int(c)] for c in ch_ids])
                    next_pts_by_box.append(pts_pb)
                    next_box_radii[pb] = float(
                        np.max(np.linalg.norm(pts_pb - next_centers[pb], axis=-1))
                    )
                next_rad = float(max(float(np.max(next_box_radii)), 0.5 * next_side))
                cur_ijk = next_ijk
                cur_centers = next_centers
                cur_box_radii = next_box_radii
                cur_pts_by_box = next_pts_by_box
                cur_radius = next_rad
                cur_side = next_side

        # Determine List-2 M2L pairs using level check-sphere radius safely:
        # Target check sphere sits at radius `R_level = ld["radius"]`, so require
        # `dist >= sep_factor * (R_level + r_box[a])` to guarantee `r_box[a]/(dist
        # - R_level) <= 1/(sep_factor - 1)`!
        top_lv = 2
        top_d = level_dicts[top_lv]
        n_top = top_d["n_boxes"]
        c_top = top_d["centers"]
        r_top = top_d["box_radii"]
        r_top_lvl = float(top_d["radius"])
        d_top = np.linalg.norm(c_top[:, None, :] - c_top[None, :, :], axis=-1)
        top_m2l_pairs: list[tuple[int, int]] = []
        colleagues: dict[int, set[int]] = {b: set() for b in range(n_top)}
        for b in range(n_top):
            for a in range(n_top):
                if a == b:
                    colleagues[b].add(a)
                elif (
                    d_top[b, a]
                    >= self.sep_factor * (r_top_lvl + float(r_top[a]))
                    + 0.15 * r_top_lvl
                ):
                    top_m2l_pairs.append((b, a))
                else:
                    colleagues[b].add(a)
        top_d["m2l_pairs"] = top_m2l_pairs

        # Refine colleagues down to leaf level
        for lv in range(3, lev + 1):
            ld = level_dicts[lv]
            n_cur = ld["n_boxes"]
            par_of = ld["parent_of"]
            children_of: dict[int, list[int]] = {}
            for c_idx, p_idx in enumerate(par_of):
                children_of.setdefault(int(p_idx), []).append(c_idx)
            ld["children_of"] = children_of

            c_cur = ld["centers"]
            r_cur = ld["box_radii"]
            r_cur_lvl = float(ld["radius"])
            m2l_pairs: list[tuple[int, int]] = []
            next_coll: dict[int, set[int]] = {b: set() for b in range(n_cur)}
            for b in range(n_cur):
                pb = int(par_of[b])
                cb = c_cur[b]
                for pa in colleagues[pb]:
                    for a in children_of.get(pa, ()):
                        if a == b:
                            next_coll[b].add(a)
                        else:
                            dist = float(np.linalg.norm(cb - c_cur[a]))
                            if (
                                dist
                                >= self.sep_factor * (r_cur_lvl + float(r_cur[a]))
                                + 0.15 * r_cur_lvl
                            ):
                                m2l_pairs.append((b, a))
                            else:
                                next_coll[b].add(a)
            ld["m2l_pairs"] = m2l_pairs
            colleagues = next_coll

        # Leaf near/far panel lists derived strictly from leaf colleagues!
        leaf_colleagues = colleagues
        for i in range(n_p):
            bi = int(self.panel_to_leaf[i])
            near_set: list[int] = []
            for bj in sorted(leaf_colleagues[bi]):
                ps, pe = int(leaf_panel_ptr[bj]), int(leaf_panel_ptr[bj + 1])
                for p_id in order_p[ps:pe]:
                    pj = int(p_id)
                    if pj != i:
                        near_set.append(pj)
            near_set_sorted = sorted(near_set)
            near_lookup = set(near_set_sorted)
            near_lookup.add(i)
            self.near_panels.append(tuple(near_set_sorted))
            self.far_panels.append(
                tuple(j for j in range(n_p) if j not in near_lookup)
            )

        # Precompute projection matrices, M2M/L2L octant matrices, and
        # target-grouped M2L plans
        for lv in range(2, lev + 1):
            ld = level_dicts[lv]
            rad = ld["radius"]
            proj_r, proj_i, use_rob = self._build_check_projection_matrix(rad)
            ld["proj_r"] = proj_r
            ld["proj_i"] = proj_i
            ld["use_robin"] = use_rob
            self._pack_m2l_groups(ld)
            ld["t_mats_r"] = None
            ld["t_mats_i"] = None
            if self.cache_m2l and ld["n_groups"] > 0:
                self._precompute_m2l_mats(ld)
            if lv > 2:
                par_rad = level_dicts[lv - 1]["radius"]
                m2m_ops, l2l_ops = self._build_octant_transfer_matrices(
                    child_side=ld["side"],
                    child_rad=rad,
                    parent_rad=par_rad,
                )
                ld["m2m_ops"] = m2m_ops
                ld["l2l_ops"] = l2l_ops
                self.storage_floats += int(m2m_ops.size + l2l_ops.size) * (
                    2 if self.spec.is_complex else 1
                )
            self.storage_floats += int(proj_r.size) * (2 if use_rob else 1)
            self._levels_data.append(ld)

    def _build_check_projection_matrix(
        self, box_radius: float
    ) -> tuple[np.ndarray, np.ndarray, int]:
        """Build exact orthogonal check-sphere projection ``(N_modes, N_chk)``."""
        p = self.order_fmm
        u_wts = self._chk_wts
        y_t = self._y_chk_T  # (N_modes, N_chk), orthonormal on unit sphere

        if self.spec.family in ("laplace", "yukawa"):
            # On r = box_radius, reg_basis(box_radius * u) == Y_lm(u) identically!
            proj_r = np.ascontiguousarray(y_t * u_wts[None, :], dtype=np.float64)
            return proj_r, np.zeros_like(proj_r), 0

        # Helmholtz: exact Robin combination when k * box_radius >= 2.0
        kr = self.spec.param * box_radius
        use_rob = 1 if kr >= 2.0 else 0
        from scipy import special as sp

        inv_sc = np.empty(self.n_modes, dtype=np.complex128)
        df = 1.0
        pz = 1.0
        for ell in range(p + 1):
            if ell > 0:
                df *= 2 * ell + 1
                pz *= kr
            sc_l = max(pz / df, 1e-300)
            jl = float(sp.spherical_jn(ell, kr))
            if not use_rob:
                fac = complex(jl / sc_l, 0.0)
            else:
                jlp = float(sp.spherical_jn(ell, kr, derivative=True))
                fac = complex(jl / sc_l, jlp / sc_l)
            inv_sc[ell * ell : (ell + 1) * (ell + 1)] = 1.0 / fac
        proj_c = (inv_sc[:, None] * y_t) * u_wts[None, :]
        return (
            np.ascontiguousarray(proj_c.real, dtype=np.float64),
            np.ascontiguousarray(proj_c.imag, dtype=np.float64),
            use_rob,
        )

    def _eval_outgoing_basis_fast(
        self, pts: np.ndarray, radius: float
    ) -> np.ndarray:
        """Evaluate outgoing multipole basis at ``pts`` using compiled backend."""
        lib = _get_bbq_fast_lib() if self.use_compiled else None
        p = self.order_fmm
        n_pts = int(pts.shape[0])
        n_m = self.n_modes
        if lib is not None and not self.spec.is_complex:
            dx = np.ascontiguousarray(pts[:, 0], dtype=np.float64)
            dy = np.ascontiguousarray(pts[:, 1], dtype=np.float64)
            dz = np.ascontiguousarray(pts[:, 2], dtype=np.float64)
            out = np.empty((n_pts, n_m), dtype=np.float64)
            lib.bbq_eval_outgoing_pts_f64(
                n_pts,
                p,
                self.spec.kernel_code,
                float(self.spec.param),
                float(radius),
                _f64p(dx),
                _f64p(dy),
                _f64p(dz),
                _f64p(out),
            )
            return out
        if lib is not None and self.spec.family == "helmholtz":
            dx = np.ascontiguousarray(pts[:, 0], dtype=np.float64)
            dy = np.ascontiguousarray(pts[:, 1], dtype=np.float64)
            dz = np.ascontiguousarray(pts[:, 2], dtype=np.float64)
            out_r = np.empty((n_pts, n_m), dtype=np.float64)
            out_i = np.empty((n_pts, n_m), dtype=np.float64)
            lib.bbq_eval_outgoing_pts_c128(
                n_pts,
                p,
                float(self.spec.param),
                float(radius),
                _f64p(dx),
                _f64p(dy),
                _f64p(dz),
                _f64p(out_r),
                _f64p(out_i),
            )
            return out_r + 1j * out_i
        out_py, _ = eval_bbq_outgoing_and_grad(
            pts,
            radius,
            p,
            family=self.spec.family,
            param=self.spec.param,
        )
        return out_py

    def _eval_reg_basis_fast(self, pts: np.ndarray, radius: float) -> np.ndarray:
        """Evaluate regular local basis at ``pts`` using compiled backend."""
        lib = _get_bbq_fast_lib() if self.use_compiled else None
        p = self.order_fmm
        n_pts = int(pts.shape[0])
        n_m = self.n_modes
        if lib is not None:
            zero_c = np.zeros((1, 3), dtype=np.float64)
            rad_a = np.array([float(radius)], dtype=np.float64)
            px = np.ascontiguousarray(pts[:, 0], dtype=np.float64)
            py = np.ascontiguousarray(pts[:, 1], dtype=np.float64)
            pz = np.ascontiguousarray(pts[:, 2], dtype=np.float64)
            out = np.empty((1, n_pts, n_m), dtype=np.float64)
            lib.bbq_eval_reg_basis_balls_f64(
                1,
                n_pts,
                p,
                self.spec.kernel_code,
                float(self.spec.param),
                _f64p(zero_c),
                _f64p(rad_a),
                _f64p(px),
                _f64p(py),
                _f64p(pz),
                _f64p(out),
                1,
            )
            return out[0]
        reg_py, _ = eval_bbq_regular_basis(
            pts,
            radius,
            p,
            family=self.spec.family,
            param=self.spec.param,
        )
        return reg_py

    def _build_octant_transfer_matrices(
        self, *, child_side: float, child_rad: float, parent_rad: float
    ) -> tuple[np.ndarray, np.ndarray]:
        """Build the 8 exact octant M2M and L2L translation matrices."""
        n_m = self.n_modes
        u_pts = self._chk_dirs
        u_wts = self._chk_wts
        y_t = self._y_chk_T
        dt = np.complex128 if self.spec.is_complex else np.float64
        m2m = np.empty((8, n_m, n_m), dtype=dt)
        l2l = np.empty((8, n_m, n_m), dtype=dt)

        # M2M: evaluate child outgoing on parent outer check sphere r_out = 2.6 *
        # parent_rad
        r_out = 2.6 * parent_rad
        out_par = self._eval_outgoing_basis_fast(r_out * u_pts, parent_rad)
        # Diagonal norm on outer check sphere (never vanishes for
        # Laplace/Yukawa/Helmholtz!)
        out_par_diag = np.sum((y_t * u_wts[None, :]) * out_par.T, axis=1)
        m2m_proj = (y_t * u_wts[None, :]) / out_par_diag[:, None]

        # L2L: evaluate parent local on child check sphere r_in = child_rad
        proj_r, proj_i, use_rob = self._build_check_projection_matrix(child_rad)
        l2l_proj: Any = (proj_r + 1j * proj_i) if self.spec.is_complex else proj_r

        half_s = 0.5 * child_side
        for oct_id in range(8):
            sx = half_s if (oct_id & 4) else -half_s
            sy = half_s if (oct_id & 2) else -half_s
            sz = half_s if (oct_id & 1) else -half_s
            shift = np.array([sx, sy, sz], dtype=np.float64)

            # M2M: child center is at +shift relative to parent center
            chk_out = r_out * u_pts - shift[None, :]
            out_ch = self._eval_outgoing_basis_fast(chk_out, child_rad)
            m2m[oct_id] = (m2m_proj @ out_ch).astype(dt, copy=False)

            # L2L: child check point is at shift + child_rad * u relative to parent
            chk_in = shift[None, :] + child_rad * u_pts
            if self.spec.family == "helmholtz" and use_rob:
                eps = 1e-6 * child_rad
                rp = self._eval_reg_basis_fast(
                    shift[None, :] + (child_rad + eps) * u_pts, parent_rad
                )
                rm = self._eval_reg_basis_fast(
                    shift[None, :] + (child_rad - eps) * u_pts, parent_rad
                )
                rc = self._eval_reg_basis_fast(chk_in, parent_rad)
                reg_comb: Any = rc + (1j / self.spec.param) * (
                    (rp - rm) / (2.0 * eps)
                )
            else:
                reg_comb = self._eval_reg_basis_fast(chk_in, parent_rad)
            l2l[oct_id] = (l2l_proj @ reg_comb).astype(dt, copy=False)

        return m2m, l2l

    def _pack_m2l_groups(self, ld: dict[str, Any]) -> None:
        """Group level List-2 pairs by unique integer translation offset."""
        pairs: list[tuple[int, int]] = ld["m2l_pairs"]
        n_boxes = ld["n_boxes"]
        ijk = ld["ijk"]
        side = ld["side"]
        shift_map: dict[tuple[int, int, int], int] = {}
        shifts_list: list[tuple[float, float, float]] = []
        per_tgt: list[list[tuple[int, int]]] = [[] for _ in range(n_boxes)]
        for tgt_b, src_b in pairs:
            key = (
                int(ijk[tgt_b, 0] - ijk[src_b, 0]),
                int(ijk[tgt_b, 1] - ijk[src_b, 1]),
                int(ijk[tgt_b, 2] - ijk[src_b, 2]),
            )
            gid = shift_map.get(key)
            if gid is None:
                gid = len(shifts_list)
                shift_map[key] = gid
                shifts_list.append((key[0] * side, key[1] * side, key[2] * side))
            per_tgt[tgt_b].append((src_b, gid))

        tgt_ptr = np.zeros(n_boxes + 1, dtype=np.int32)
        pair_src: list[int] = []
        pair_grp: list[int] = []
        for b in range(n_boxes):
            for sb, g in per_tgt[b]:
                pair_src.append(sb)
                pair_grp.append(g)
            tgt_ptr[b + 1] = len(pair_src)

        ld["n_groups"] = len(shifts_list)
        ld["group_shifts"] = np.ascontiguousarray(
            shifts_list if shifts_list else np.zeros((0, 3), dtype=np.float64),
            dtype=np.float64,
        )
        ld["tgt_ptr"] = tgt_ptr
        ld["pair_src"] = np.ascontiguousarray(pair_src, dtype=np.int32)
        ld["pair_grp"] = np.ascontiguousarray(pair_grp, dtype=np.int32)

    def _precompute_m2l_mats(self, ld: dict[str, Any]) -> None:
        """Precompute compact ``(n_groups, n_modes, n_modes)`` M2L matrices."""
        lib = _get_bbq_fast_lib() if self.use_compiled else None
        if lib is None or ld["n_groups"] <= 0:
            return
        n_g = int(ld["n_groups"])
        n_m = self.n_modes
        if self.spec.family == "helmholtz":
            tr = np.empty((n_g, n_m, n_m), dtype=np.float64)
            ti = np.empty((n_g, n_m, n_m), dtype=np.float64)
            rc_m2l = lib.octree_m2l_build_mats_c128(
                n_g,
                self._n_chk,
                self.order_fmm,
                float(self.spec.param),
                float(ld["radius"]),
                int(ld["use_robin"]),
                _f64p(self._chk_dirs),
                _f64p(ld["group_shifts"]),
                _f64p(ld["proj_r"]),
                _f64p(ld["proj_i"]),
                _f64p(tr),
                _f64p(ti),
                self.n_threads,
            )
            if rc_m2l != 0:
                raise MemoryError("Native M2L matrix allocation failed")
            ld["t_mats_r"] = tr
            ld["t_mats_i"] = ti
            self.storage_floats += int(tr.size + ti.size)
        else:
            tr = np.empty((n_g, n_m, n_m), dtype=np.float64)
            rc_m2l = lib.octree_m2l_build_mats_f64(
                n_g,
                self._n_chk,
                self.order_fmm,
                self.spec.kernel_code,
                float(self.spec.param),
                float(ld["radius"]),
                _f64p(self._chk_dirs),
                _f64p(ld["group_shifts"]),
                _f64p(ld["proj_r"]),
                _f64p(tr),
                self.n_threads,
            )
            if rc_m2l != 0:
                raise MemoryError("Native M2L matrix allocation failed")
            ld["t_mats_r"] = tr
            ld["t_mats_i"] = None
            self.storage_floats += int(tr.size)
