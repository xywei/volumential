# SPDX-License-Identifier: MIT
"""Compiled 3D octree FMM setup and far-field evaluation for Fast BBQ."""

from __future__ import annotations

from typing import Any

import numpy as np

from volumential.fmm.bbq_fast_eval._backend import (
    _can_use_compiled,
    _f64p,
    _get_bbq_fast_lib,
    _i32p,
    _loopty_octree_m2l_apply_mats_c128,
    _loopty_octree_m2l_apply_mats_f64,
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


class _CompiledOctreeFarField:
    """Compiled Loopty/AOT spherical-harmonic/Bessel 3D Octree FMM far field.

    Supports Laplace, Yukawa, and Helmholtz (with resonance-free Robin check-
    sphere projection) for fused ``beta*D + gamma*S`` surface layer potentials.
    """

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
        self.n_modes = (self.order_fmm + 1) ** 2
        self.sep_factor = float(sep_factor)

        n_p, n_b = surface.n_panels, surface.n_b
        nodes, nrms = surface.nodes, surface.normals
        mins, maxs = np.min(nodes, axis=0), np.max(nodes, axis=0)
        span = float(np.max(maxs - mins)) or 1.0
        extent = span * (1.0 + 2e-5)
        origin = 0.5 * (mins + maxs) - 0.5 * extent

        lev = (
            0
            if n_p <= 24
            else (
                2
                if n_p <= 44
                else (
                    3
                    if n_p <= 450
                    else (4 if n_p <= 1800 else (5 if n_p <= 7200 else 6))
                )
            )
        )
        self.level = lev
        self.enabled = lev >= 2

        self._sx = np.ascontiguousarray(nodes[:, 0], dtype=np.float64)
        self._sy = np.ascontiguousarray(nodes[:, 1], dtype=np.float64)
        self._sz = np.ascontiguousarray(nodes[:, 2], dtype=np.float64)
        self._snx = np.ascontiguousarray(nrms[:, 0], dtype=np.float64)
        self._sny = np.ascontiguousarray(nrms[:, 1], dtype=np.float64)
        self._snz = np.ascontiguousarray(nrms[:, 2], dtype=np.float64)
        self._sx2, self._sy2, self._sz2 = (
            self._sx.reshape(n_p, n_b),
            self._sy.reshape(n_p, n_b),
            self._sz.reshape(n_p, n_b),
        )
        self._snx2, self._sny2, self._snz2 = (
            self._snx.reshape(n_p, n_b),
            self._sny.reshape(n_p, n_b),
            self._snz.reshape(n_p, n_b),
        )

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

        nb = 1 << lev
        side = extent / float(nb)
        ijk = np.clip(
            np.floor((surface.panel_centers - origin[None, :]) / side).astype(
                np.int32
            ),
            0,
            nb - 1,
        )
        keys = (ijk[:, 0] * nb + ijk[:, 1]) * nb + ijk[:, 2]
        uniq_keys, inv = np.unique(keys, return_inverse=True)
        n_leaves = int(uniq_keys.size)
        self.n_leaves = n_leaves
        self.panel_to_leaf = np.ascontiguousarray(inv, dtype=np.int32)
        self.pt_to_leaf = np.ascontiguousarray(
            np.repeat(self.panel_to_leaf, n_b), dtype=np.int32
        )

        order_p = np.argsort(inv, kind="stable").astype(np.int32)
        leaf_panel_ptr = np.zeros(n_leaves + 1, dtype=np.int32)
        np.cumsum(
            np.bincount(inv, minlength=n_leaves).astype(np.int32),
            out=leaf_panel_ptr[1:],
        )
        self._leaf_panel_ptr, self._leaf_panels = (
            leaf_panel_ptr,
            np.ascontiguousarray(order_p, dtype=np.int32),
        )

        leaf_ijk = np.column_stack(
            (uniq_keys // (nb * nb), (uniq_keys // nb) % nb, uniq_keys % nb)
        ).astype(np.int32)
        leaf_centers = np.ascontiguousarray(
            origin[None, :] + (leaf_ijk.astype(np.float64) + 0.5) * side,
            dtype=np.float64,
        )
        leaf_pts_by_box = [
            surface.panel_nodes[
                order_p[leaf_panel_ptr[b] : leaf_panel_ptr[b + 1]]
            ].reshape(-1, 3)
            for b in range(n_leaves)
        ]
        leaf_box_radii = np.array(
            [
                float(np.max(np.linalg.norm(pts - leaf_centers[b], axis=-1)))
                for b, pts in enumerate(leaf_pts_by_box)
            ],
            dtype=np.float64,
        )
        self.leaf_centers, self.leaf_box_radii = leaf_centers, leaf_box_radii
        self.leaf_radius = float(max(float(np.max(leaf_box_radii)), 0.5 * side))

        # Construct level hierarchy from leaf level down to level 2
        cur_ijk, cur_centers, cur_radii, cur_pts = (
            leaf_ijk,
            leaf_centers,
            leaf_box_radii,
            leaf_pts_by_box,
        )
        cur_radius, cur_side = self.leaf_radius, side
        level_dicts: dict[int, dict[str, Any]] = {}
        for lv in range(lev, 1, -1):
            level_dicts[lv] = {
                "level": lv,
                "n_boxes": int(cur_ijk.shape[0]),
                "ijk": cur_ijk,
                "centers": np.ascontiguousarray(cur_centers, dtype=np.float64),
                "side": float(cur_side),
                "radius": float(cur_radius),
                "box_radii": np.ascontiguousarray(cur_radii, dtype=np.float64),
            }
            if lv > 2:
                p_ijk, p_nb = cur_ijk // 2, 1 << (lv - 1)
                up_keys, p_inv = np.unique(
                    (p_ijk[:, 0] * p_nb + p_ijk[:, 1]) * p_nb + p_ijk[:, 2],
                    return_inverse=True,
                )
                level_dicts[lv]["parent_of"] = np.ascontiguousarray(
                    p_inv, dtype=np.int32
                )
                level_dicts[lv]["octant_of"] = np.ascontiguousarray(
                    (cur_ijk[:, 0] & 1) * 4
                    + (cur_ijk[:, 1] & 1) * 2
                    + (cur_ijk[:, 2] & 1),
                    dtype=np.int32,
                )
                next_ijk = np.column_stack(
                    (
                        up_keys // (p_nb * p_nb),
                        (up_keys // p_nb) % p_nb,
                        up_keys % p_nb,
                    )
                ).astype(np.int32)
                next_side = 2.0 * cur_side
                next_centers = (
                    origin[None, :] + (next_ijk.astype(np.float64) + 0.5) * next_side
                )
                next_pts = [
                    np.vstack([cur_pts[int(c)] for c in np.flatnonzero(p_inv == pb)])
                    for pb in range(int(up_keys.size))
                ]
                next_radii = np.array(
                    [
                        float(
                            np.max(np.linalg.norm(pts - next_centers[pb], axis=-1))
                        )
                        for pb, pts in enumerate(next_pts)
                    ],
                    dtype=np.float64,
                )
                cur_ijk, cur_centers, cur_radii, cur_pts = (
                    next_ijk,
                    next_centers,
                    next_radii,
                    next_pts,
                )
                cur_radius, cur_side = (
                    float(max(float(np.max(next_radii)), 0.5 * next_side)),
                    next_side,
                )

        # Determine List-2 M2L pairs and colleagues from level 2 down to leaf level
        top_d = level_dicts[2]
        n_top, c_top, r_top, r_top_lvl = (
            top_d["n_boxes"],
            top_d["centers"],
            top_d["box_radii"],
            float(top_d["radius"]),
        )
        d_top = np.linalg.norm(c_top[:, None, :] - c_top[None, :, :], axis=-1)
        top_pairs: list[tuple[int, int]] = []
        colleagues: dict[int, set[int]] = {b: set() for b in range(n_top)}
        for b in range(n_top):
            for a in range(n_top):
                if (
                    a != b
                    and d_top[b, a]
                    >= self.sep_factor * (r_top_lvl + float(r_top[a]))
                    + 0.15 * r_top_lvl
                ):
                    top_pairs.append((b, a))
                else:
                    colleagues[b].add(a)
        top_d["m2l_pairs"] = top_pairs

        for lv in range(3, lev + 1):
            ld = level_dicts[lv]
            n_cur, par_of, c_cur, r_cur, r_cur_lvl = (
                ld["n_boxes"],
                ld["parent_of"],
                ld["centers"],
                ld["box_radii"],
                float(ld["radius"]),
            )
            children_of: dict[int, list[int]] = {}
            for c_idx, p_idx in enumerate(par_of):
                children_of.setdefault(int(p_idx), []).append(c_idx)
            ld["children_of"] = children_of
            m2l_pairs: list[tuple[int, int]] = []
            next_coll: dict[int, set[int]] = {b: set() for b in range(n_cur)}
            for b in range(n_cur):
                cb = c_cur[b]
                for pa in colleagues[int(par_of[b])]:
                    for a in children_of.get(pa, ()):
                        if (
                            a != b
                            and float(np.linalg.norm(cb - c_cur[a]))
                            >= self.sep_factor * (r_cur_lvl + float(r_cur[a]))
                            + 0.15 * r_cur_lvl
                        ):
                            m2l_pairs.append((b, a))
                        else:
                            next_coll[b].add(a)
            ld["m2l_pairs"] = m2l_pairs
            colleagues = next_coll

        for i in range(n_p):
            near_sorted = sorted(
                int(pid)
                for bj in colleagues[int(self.panel_to_leaf[i])]
                for pid in order_p[leaf_panel_ptr[bj] : leaf_panel_ptr[bj + 1]]
                if int(pid) != i
            )
            near_lookup = set(near_sorted) | {i}
            self.near_panels.append(tuple(near_sorted))
            self.far_panels.append(
                tuple(j for j in range(n_p) if j not in near_lookup)
            )

        for lv in range(2, lev + 1):
            ld = level_dicts[lv]
            proj_r, proj_i, use_rob = self._build_check_projection_matrix(
                ld["radius"]
            )
            ld["proj_r"], ld["proj_i"], ld["use_robin"] = proj_r, proj_i, use_rob
            self._pack_m2l_groups(ld)
            ld["t_mats_r"] = ld["t_mats_i"] = None
            if self.cache_m2l and ld["n_groups"] > 0:
                self._precompute_m2l_mats(ld)
            if lv > 2:
                m2m_ops, l2l_ops = self._build_octant_transfer_matrices(
                    child_side=ld["side"],
                    child_rad=ld["radius"],
                    parent_rad=level_dicts[lv - 1]["radius"],
                )
                ld["m2m_ops"], ld["l2l_ops"] = m2m_ops, l2l_ops
                self.storage_floats += int(m2m_ops.size + l2l_ops.size) * (
                    2 if self.spec.is_complex else 1
                )
            self.storage_floats += int(proj_r.size) * (2 if use_rob else 1)
            self._levels_data.append(ld)

    def _build_check_projection_matrix(
        self, box_radius: float
    ) -> tuple[np.ndarray, np.ndarray, int]:
        """Build exact orthogonal check-sphere projection ``(N_modes, N_chk)``."""
        u_wts, y_t = self._chk_wts, self._y_chk_T
        if self.spec.family != "helmholtz":
            proj_r = np.ascontiguousarray(y_t * u_wts[None, :], dtype=np.float64)
            return proj_r, np.zeros_like(proj_r), 0
        from scipy import special as sp

        kr = self.spec.param * box_radius
        use_rob = 1 if kr >= 2.0 else 0
        inv_sc = np.empty(self.n_modes, dtype=np.complex128)
        df = pz = 1.0
        for ell in range(self.order_fmm + 1):
            if ell > 0:
                df *= 2 * ell + 1
                pz *= kr
            sc_l = max(pz / df, 1e-300)
            jl = float(sp.spherical_jn(ell, kr))
            fac = complex(
                jl / sc_l,
                float(sp.spherical_jn(ell, kr, derivative=True)) / sc_l
                if use_rob
                else 0.0,
            )
            inv_sc[ell * ell : (ell + 1) ** 2] = 1.0 / fac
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
        if lib is not None:
            dt = np.complex128 if self.spec.family == "helmholtz" else np.float64
            out = np.empty((int(pts.shape[0]), self.n_modes), dtype=dt)
            lib.eval_outgoing_pts(
                self.order_fmm,
                self.spec.kernel_code,
                float(self.spec.param),
                float(radius),
                pts[:, 0],
                pts[:, 1],
                pts[:, 2],
                out,
            )
            return out
        return eval_bbq_outgoing_and_grad(
            pts,
            radius,
            self.order_fmm,
            family=self.spec.family,
            param=self.spec.param,
        )[0]

    def _eval_reg_basis_fast(self, pts: np.ndarray, radius: float) -> np.ndarray:
        """Evaluate regular local basis at ``pts`` using compiled backend."""
        lib = _get_bbq_fast_lib() if self.use_compiled else None
        if lib is not None:
            out = np.empty((1, int(pts.shape[0]), self.n_modes), dtype=np.float64)
            lib.eval_reg_basis_balls(
                self.order_fmm,
                self.spec.kernel_code,
                float(self.spec.param),
                np.zeros((1, 3), dtype=np.float64),
                np.array([float(radius)], dtype=np.float64),
                pts[:, 0],
                pts[:, 1],
                pts[:, 2],
                out,
                1,
            )
            return out[0]
        return eval_bbq_regular_basis(
            pts,
            radius,
            self.order_fmm,
            family=self.spec.family,
            param=self.spec.param,
        )[0]

    def _build_octant_transfer_matrices(
        self, *, child_side: float, child_rad: float, parent_rad: float
    ) -> tuple[np.ndarray, np.ndarray]:
        """Build the 8 exact octant M2M and L2L translation matrices."""
        u_pts, u_wts, y_t = self._chk_dirs, self._chk_wts, self._y_chk_T
        dt = np.complex128 if self.spec.is_complex else np.float64
        m2m = np.empty((8, self.n_modes, self.n_modes), dtype=dt)
        l2l = np.empty((8, self.n_modes, self.n_modes), dtype=dt)

        r_out = 2.6 * parent_rad
        out_par = self._eval_outgoing_basis_fast(r_out * u_pts, parent_rad)
        m2m_proj = (y_t * u_wts[None, :]) / np.sum(
            (y_t * u_wts[None, :]) * out_par.T, axis=1
        )[:, None]
        proj_r, proj_i, use_rob = self._build_check_projection_matrix(child_rad)
        l2l_proj: Any = (proj_r + 1j * proj_i) if self.spec.is_complex else proj_r

        half_s = 0.5 * child_side
        for oct_id in range(8):
            shift = np.array(
                [
                    half_s if (oct_id & 4) else -half_s,
                    half_s if (oct_id & 2) else -half_s,
                    half_s if (oct_id & 1) else -half_s,
                ]
            )
            m2m[oct_id] = (
                m2m_proj
                @ self._eval_outgoing_basis_fast(
                    r_out * u_pts - shift[None, :], child_rad
                )
            ).astype(dt, copy=False)
            chk_in = shift[None, :] + child_rad * u_pts
            if self.spec.family == "helmholtz" and use_rob:
                eps = 1e-6 * child_rad
                rp = self._eval_reg_basis_fast(
                    shift[None, :] + (child_rad + eps) * u_pts, parent_rad
                )
                rm = self._eval_reg_basis_fast(
                    shift[None, :] + (child_rad - eps) * u_pts, parent_rad
                )
                reg_comb: Any = self._eval_reg_basis_fast(chk_in, parent_rad) + (
                    1j / self.spec.param
                ) * ((rp - rm) / (2.0 * eps))
            else:
                reg_comb = self._eval_reg_basis_fast(chk_in, parent_rad)
            l2l[oct_id] = (l2l_proj @ reg_comb).astype(dt, copy=False)
        return m2m, l2l

    def _pack_m2l_groups(self, ld: dict[str, Any]) -> None:
        """Group level List-2 pairs by unique integer translation offset."""
        n_boxes, ijk, side = ld["n_boxes"], ld["ijk"], ld["side"]
        shift_map: dict[tuple[int, int, int], int] = {}
        shifts: list[tuple[float, float, float]] = []
        per_tgt: list[list[tuple[int, int]]] = [[] for _ in range(n_boxes)]
        for tgt_b, src_b in ld["m2l_pairs"]:
            key = (
                int(ijk[tgt_b, 0] - ijk[src_b, 0]),
                int(ijk[tgt_b, 1] - ijk[src_b, 1]),
                int(ijk[tgt_b, 2] - ijk[src_b, 2]),
            )
            gid = shift_map.get(key)
            if gid is None:
                gid = len(shifts)
                shift_map[key] = gid
                shifts.append((key[0] * side, key[1] * side, key[2] * side))
            per_tgt[tgt_b].append((src_b, gid))
        tgt_ptr = np.zeros(n_boxes + 1, dtype=np.int32)
        pair_src: list[int] = []
        pair_grp: list[int] = []
        for b in range(n_boxes):
            for sb, g in per_tgt[b]:
                pair_src.append(sb)
                pair_grp.append(g)
            tgt_ptr[b + 1] = len(pair_src)
        ld["n_groups"] = len(shifts)
        ld["group_shifts"] = np.ascontiguousarray(
            shifts if shifts else np.zeros((0, 3), dtype=np.float64),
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
        is_h = self.spec.family == "helmholtz"
        t_out = np.empty(
            (int(ld["n_groups"]), self.n_modes, self.n_modes),
            dtype=np.complex128 if is_h else np.float64,
        )
        proj = (ld["proj_r"] + 1j * ld["proj_i"]) if is_h else ld["proj_r"]
        rc = lib.octree_m2l_build_mats(
            self.order_fmm,
            self.spec.kernel_code,
            float(self.spec.param),
            float(ld["radius"]),
            self._chk_dirs,
            ld["group_shifts"],
            proj,
            t_out,
            use_robin=int(ld["use_robin"]),
            n_threads=self.n_threads,
        )
        if rc != 0:
            raise MemoryError("Native M2L matrix allocation failed")
        ld["t_mats_r"] = np.ascontiguousarray(t_out.real, dtype=np.float64)
        ld["t_mats_i"] = (
            np.ascontiguousarray(t_out.imag, dtype=np.float64) if is_h else None
        )
        self.storage_floats += int(t_out.size) * (2 if is_h else 1)

    def compute_leaf_locals(
        self, density: np.ndarray, *, n_threads: int = 0
    ) -> tuple[np.ndarray, np.ndarray | None]:
        """Run ``P2M -> M2M -> M2L -> L2L`` and return ``(loc_re, loc_im)``."""
        is_cplx = self.spec.is_complex or bool(np.iscomplexobj(density))
        if not self.enabled:
            z = np.zeros((1, self.n_modes), dtype=np.float64)
            return (z, np.zeros_like(z)) if is_cplx else (z, None)

        nt = self.n_threads if n_threads == 0 else int(n_threads)
        lib = _get_bbq_fast_lib() if self.use_compiled else None
        n_p, n_b = self.surface.n_panels, self.surface.n_b
        sw = (
            density.reshape(self.surface.n_nodes) * self.surface.quad_weights
        ).reshape(n_p, n_b)
        leaf_ld = self._levels_data[-1]
        n_leaves = leaf_ld["n_boxes"]
        dt = np.complex128 if is_cplx else np.float64
        bc, gc = complex(self.spec.beta_dl), complex(self.spec.gamma_sl)

        # 1. Leaf P2M
        mult_leaf = np.zeros((n_leaves, self.n_modes), dtype=dt)
        if lib is not None:

            def _call_p2m(
                b_s: float | complex,
                g_s: float | complex,
                w_arr: np.ndarray,
                dst: np.ndarray,
            ) -> None:
                lib.octree_p2m(
                    self.order_fmm,
                    self.spec.kernel_code,
                    float(self.spec.param),
                    b_s,
                    g_s,
                    leaf_ld["centers"],
                    float(leaf_ld["radius"]),
                    self._leaf_panel_ptr,
                    self._leaf_panels,
                    self._sx2,
                    self._sy2,
                    self._sz2,
                    self._snx2,
                    self._sny2,
                    self._snz2,
                    w_arr,
                    dst,
                    nt,
                )

            if not is_cplx or self.spec.family == "helmholtz":
                _call_p2m(
                    bc if is_cplx else float(bc.real),
                    gc if is_cplx else float(gc.real),
                    sw.astype(dt, copy=False),
                    mult_leaf,
                )
            else:
                sw_r = np.ascontiguousarray(np.real(sw), dtype=np.float64)
                sw_i = np.ascontiguousarray(np.imag(sw), dtype=np.float64)
                tmp = np.zeros((n_leaves, self.n_modes), dtype=np.float64)

                def _p2m_r(b_s: float, g_s: float, w_a: np.ndarray) -> np.ndarray:
                    tmp.fill(0.0)
                    _call_p2m(b_s, g_s, w_a, tmp)
                    return tmp.copy()

                if abs(bc.real) > 0.0 or abs(gc.real) > 0.0:
                    mult_leaf += _p2m_r(bc.real, gc.real, sw_r) + 1j * _p2m_r(
                        bc.real, gc.real, sw_i
                    )
                if abs(bc.imag) > 0.0 or abs(gc.imag) > 0.0:
                    mult_leaf += -_p2m_r(bc.imag, gc.imag, sw_i) + 1j * _p2m_r(
                        bc.imag, gc.imag, sw_r
                    )
        else:
            self._p2m_numpy(leaf_ld, sw.astype(dt, copy=False), mult_leaf)

        # 2. Upward M2M pass
        mult_by_lv: dict[int, np.ndarray] = {self.level: mult_leaf}
        for idx in range(len(self._levels_data) - 1, 0, -1):
            ld_c, ld_p = self._levels_data[idx], self._levels_data[idx - 1]
            mc = mult_by_lv[ld_c["level"]]
            mp = np.zeros((ld_p["n_boxes"], self.n_modes), dtype=dt)
            par_of, oct_of, m2m_ops = (
                ld_c["parent_of"],
                ld_c["octant_of"],
                ld_c["m2m_ops"],
            )
            for oct_id in range(8):
                sel = np.flatnonzero(oct_of == oct_id)
                if sel.size:
                    np.add.at(mp, par_of[sel], mc[sel] @ m2m_ops[oct_id].T)
            mult_by_lv[ld_p["level"]] = mp

        # 3. M2L + downward L2L pass
        loc_cur = np.zeros((self._levels_data[0]["n_boxes"], self.n_modes), dtype=dt)
        for idx, ld in enumerate(self._levels_data):
            if idx > 0:
                loc_next = np.zeros((ld["n_boxes"], self.n_modes), dtype=dt)
                par_of, oct_of, l2l_ops = (
                    ld["parent_of"],
                    ld["octant_of"],
                    ld["l2l_ops"],
                )
                for oct_id in range(8):
                    sel = np.flatnonzero(oct_of == oct_id)
                    if sel.size:
                        loc_next[sel] = loc_cur[par_of[sel]] @ l2l_ops[oct_id].T
                loc_cur = loc_next
            if ld["n_groups"] > 0:
                self._apply_level_m2l(ld, mult_by_lv[ld["level"]], loc_cur, lib, nt)

        if is_cplx:
            return np.ascontiguousarray(
                loc_cur.real, dtype=np.float64
            ), np.ascontiguousarray(loc_cur.imag, dtype=np.float64)
        return np.ascontiguousarray(loc_cur, dtype=np.float64), None

    def _dispatch_aot_rc(
        self,
        fn: Any,
        in_r: np.ndarray,
        in_i: np.ndarray | None,
        out_r: np.ndarray,
        out_i: np.ndarray | None,
    ) -> None:
        """Invoke an AOT stage for real, complex-Helmholtz, or split-complex data."""
        if in_i is None or out_i is None:
            fn(in_r, out_r)
        elif self.spec.family == "helmholtz":
            out_c = out_r + 1j * out_i
            fn(in_r + 1j * in_i, out_c)
            out_r[:], out_i[:] = out_c.real, out_c.imag
        else:
            fn(in_r, out_r)
            fn(in_i, out_i)

    def _apply_level_m2l(
        self,
        ld: dict[str, Any],
        mc: np.ndarray,
        loc_cur: np.ndarray,
        lib: Any,
        nt: int,
    ) -> None:
        """Accumulate level M2L translations into ``loc_cur`` in place."""
        is_c = bool(np.iscomplexobj(loc_cur))
        is_h = self.spec.family == "helmholtz"
        if lib is None:
            self._m2l_numpy(ld, mc, loc_cur)
            return
        if ld.get("t_mats_r") is not None:
            tp, ps, pg = (
                _i32p(ld["tgt_ptr"]),
                _i32p(ld["pair_src"]),
                _i32p(ld["pair_grp"]),
            )
            tr = _f64p(ld["t_mats_r"])
            if not is_c:
                _loopty_octree_m2l_apply_mats_f64(
                    ld["n_boxes"],
                    self.n_modes,
                    tp,
                    ps,
                    pg,
                    tr,
                    _f64p(mc),
                    _f64p(loc_cur),
                    nt,
                )
            else:
                lr = np.ascontiguousarray(loc_cur.real)
                li = np.ascontiguousarray(loc_cur.imag)
                if is_h and ld.get("t_mats_i") is not None:
                    _loopty_octree_m2l_apply_mats_c128(
                        ld["n_boxes"],
                        self.n_modes,
                        tp,
                        ps,
                        pg,
                        tr,
                        _f64p(ld["t_mats_i"]),
                        _f64p(mc.real),
                        _f64p(mc.imag),
                        lr,
                        li,
                        nt,
                    )
                else:
                    for mp, lp in ((_f64p(mc.real), lr), (_f64p(mc.imag), li)):
                        _loopty_octree_m2l_apply_mats_f64(
                            ld["n_boxes"], self.n_modes, tp, ps, pg, tr, mp, lp, nt
                        )
                loc_cur[:] = lr + 1j * li
            return

        def _call_m2l(m_a: np.ndarray, l_a: np.ndarray) -> None:
            proj = (ld["proj_r"] + 1j * ld["proj_i"]) if is_h else ld["proj_r"]
            rc = lib.octree_m2l_target_grouped(
                self.order_fmm,
                self.spec.kernel_code,
                float(self.spec.param),
                float(ld["radius"]),
                self._chk_dirs,
                ld["group_shifts"],
                ld["tgt_ptr"],
                ld["pair_src"],
                ld["pair_grp"],
                m_a,
                proj,
                l_a,
                use_robin=int(ld["use_robin"]) if is_h else 0,
                n_threads=nt,
            )
            if rc != 0:
                raise MemoryError("Native grouped M2L allocation failed")

        if not is_c or is_h:
            _call_m2l(mc, loc_cur)
        else:
            lr, li = (
                np.ascontiguousarray(loc_cur.real),
                np.ascontiguousarray(loc_cur.imag),
            )
            _call_m2l(np.ascontiguousarray(mc.real), lr)
            _call_m2l(np.ascontiguousarray(mc.imag), li)
            loc_cur[:] = lr + 1j * li

    def _p2m_numpy(
        self, leaf_ld: dict[str, Any], sw_p: np.ndarray, out: np.ndarray
    ) -> None:
        """Pure-NumPy fallback for real or complex octree P2M."""
        is_c = bool(np.iscomplexobj(out))
        b_dl: Any = (
            complex(self.spec.beta_dl)
            if is_c
            else float(complex(self.spec.beta_dl).real)
        )
        g_sl: Any = (
            complex(self.spec.gamma_sl)
            if is_c
            else float(complex(self.spec.gamma_sl).real)
        )
        rad = float(leaf_ld["radius"])
        for b in range(leaf_ld["n_boxes"]):
            ps, pe = int(self._leaf_panel_ptr[b]), int(self._leaf_panel_ptr[b + 1])
            if ps >= pe:
                continue
            pids = self._leaf_panels[ps:pe]
            pts = (
                self.surface.panel_nodes[pids].reshape(-1, 3) - leaf_ld["centers"][b]
            )
            nrm = self.surface.panel_normals[pids].reshape(-1, 3)
            w = sw_p[pids].reshape(-1)
            val, grad = eval_bbq_regular_basis(
                pts,
                rad,
                self.order_fmm,
                family=self.spec.family,
                param=self.spec.param,
            )
            acc = np.zeros(self.n_modes, dtype=out.dtype)
            if abs(g_sl) > 0.0:
                acc += g_sl * (val.T @ w)
            if abs(b_dl) > 0.0:
                if grad is None:
                    eps, dn = 1e-6 * rad, np.zeros_like(val)
                    for ax in range(3):
                        sh = np.zeros_like(pts)
                        sh[:, ax] = eps
                        vp = eval_bbq_regular_basis(
                            pts + sh,
                            rad,
                            self.order_fmm,
                            family=self.spec.family,
                            param=self.spec.param,
                        )[0]
                        vm = eval_bbq_regular_basis(
                            pts - sh,
                            rad,
                            self.order_fmm,
                            family=self.spec.family,
                            param=self.spec.param,
                        )[0]
                        dn += nrm[:, ax : ax + 1] * ((vp - vm) / (2.0 * eps))
                else:
                    dn = np.sum(grad * nrm[:, None, :], axis=-1)
                acc += b_dl * (dn.T @ w)
            out[b] = acc

    def _m2l_numpy(
        self, ld: dict[str, Any], mc: np.ndarray, loc_cur: np.ndarray
    ) -> None:
        """Pure-NumPy fallback for grouped spherical-harmonic M2L."""
        rad, use_rob, is_c = (
            float(ld["radius"]),
            bool(ld["use_robin"]),
            bool(np.iscomplexobj(loc_cur)),
        )
        proj: Any = (ld["proj_r"] + 1j * ld["proj_i"]) if is_c else ld["proj_r"]
        phi_list: list[np.ndarray] = []
        for g in range(ld["n_groups"]):
            ov, og = eval_bbq_outgoing_and_grad(
                ld["group_shifts"][g][None, :] + rad * self._chk_dirs,
                rad,
                self.order_fmm,
                family=self.spec.family,
                param=self.spec.param,
            )
            phi_list.append(
                ov
                + (1j / self.spec.param)
                * np.sum(og * self._chk_dirs[:, None, :], axis=-1)
                if use_rob
                else ov
            )
        for b in range(ld["n_boxes"]):
            ps, pe = int(ld["tgt_ptr"][b]), int(ld["tgt_ptr"][b + 1])
            if ps >= pe:
                continue
            v_chk = sum(
                phi_list[int(ld["pair_grp"][k])] @ mc[int(ld["pair_src"][k])]
                for k in range(ps, pe)
            )
            res = proj @ v_chk
            loc_cur[b] += res if is_c else np.real(res)

    def translate_leaf_locals_to_balls(
        self,
        leaf_loc_r: np.ndarray,
        leaf_loc_i: np.ndarray | None,
        *,
        ball_to_box: np.ndarray,
        ball_centers: np.ndarray,
        ball_radii: np.ndarray,
        order_ball: int,
        ball_loc_r: np.ndarray,
        ball_loc_i: np.ndarray | None,
        n_threads: int = 0,
    ) -> None:
        """Translate leaf-box local expansions directly into BBQ ball locals."""
        if not self.enabled:
            return
        nt = self.n_threads if n_threads == 0 else int(n_threads)
        lib = _get_bbq_fast_lib() if self.use_compiled else None
        y_ball_t = np.ascontiguousarray(
            self._y_chk_T[: (order_ball + 1) ** 2], dtype=np.float64
        )
        is_c = leaf_loc_i is not None and ball_loc_i is not None
        if lib is not None:
            self._dispatch_aot_rc(
                lambda lr, br: lib.octree_l2l_to_ball(
                    self.order_fmm,
                    order_ball,
                    self.spec.kernel_code,
                    float(self.spec.param),
                    float(self.leaf_radius),
                    ball_to_box,
                    self.leaf_centers,
                    ball_centers,
                    ball_radii,
                    self._chk_dirs,
                    self._chk_wts,
                    y_ball_t,
                    lr,
                    br,
                    nt,
                ),
                leaf_loc_r,
                leaf_loc_i,
                ball_loc_r,
                ball_loc_i,
            )
            return
        from scipy import special as sp

        for b in range(int(ball_centers.shape[0])):
            box = int(ball_to_box[b])
            pts = (
                ball_centers[b][None, :]
                + ball_radii[b] * self._chk_dirs
                - self.leaf_centers[box][None, :]
            )
            rv = eval_bbq_regular_basis(
                pts,
                self.leaf_radius,
                self.order_fmm,
                family=self.spec.family,
                param=self.spec.param,
            )[0]
            coeff = (
                (leaf_loc_r[box] + 1j * leaf_loc_i[box])
                if (is_c and leaf_loc_i is not None)
                else leaf_loc_r[box]
            )
            proj_v = y_ball_t @ (self._chk_wts * (rv @ coeff))
            if self.spec.family == "helmholtz":
                kr, df, pz = self.spec.param * ball_radii[b], 1.0, 1.0
                for ell in range(order_ball + 1):
                    if ell > 0:
                        df *= 2 * ell + 1
                        pz *= kr
                    proj_v[ell * ell : (ell + 1) ** 2] /= float(
                        sp.spherical_jn(ell, kr)
                    ) / max(pz / df, 1e-300)
            if is_c and ball_loc_i is not None:
                ball_loc_r[b] += np.real(proj_v)
                ball_loc_i[b] += np.imag(proj_v)
            else:
                ball_loc_r[b] += np.real(proj_v)

    def evaluate_leaf_locals_at_nodes(
        self,
        leaf_loc_r: np.ndarray,
        leaf_loc_i: np.ndarray | None,
        out_r: np.ndarray,
        out_i: np.ndarray | None,
        *,
        n_threads: int = 0,
    ) -> None:
        """Evaluate leaf-box local expansions directly at all surface nodes."""
        if not self.enabled:
            return
        nt = self.n_threads if n_threads == 0 else int(n_threads)
        lib = _get_bbq_fast_lib() if self.use_compiled else None
        is_c = leaf_loc_i is not None and out_i is not None
        if lib is not None:
            self._dispatch_aot_rc(
                lambda lr, orr: lib.octree_leaf_l2p(
                    self.order_fmm,
                    self.spec.kernel_code,
                    float(self.spec.param),
                    float(self.leaf_radius),
                    self.pt_to_leaf,
                    self.leaf_centers,
                    self._sx,
                    self._sy,
                    self._sz,
                    lr,
                    orr,
                    nt,
                ),
                leaf_loc_r,
                leaf_loc_i,
                out_r,
                out_i,
            )
            return
        for b in range(self.n_leaves):
            sel = np.flatnonzero(self.pt_to_leaf == b)
            if sel.size == 0:
                continue
            rv = eval_bbq_regular_basis(
                self.surface.nodes[sel] - self.leaf_centers[b][None, :],
                self.leaf_radius,
                self.order_fmm,
                family=self.spec.family,
                param=self.spec.param,
            )[0]
            if is_c and leaf_loc_i is not None and out_i is not None:
                res = rv @ (leaf_loc_r[b] + 1j * leaf_loc_i[b])
                out_r[sel] += res.real
                out_i[sel] += res.imag
            else:
                out_r[sel] += rv @ leaf_loc_r[b]
