# SPDX-License-Identifier: MIT
"""Face jump index, jump-driven panel splitting, and direct misfit test."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from typing import Literal

import numpy as np
from scipy.spatial import KDTree as cKDTree

from volumential.fmm._cutcell_core.basis import (
    _DEFAULT_PANEL_C,
    _DEFAULT_PANEL_EPS,
    _DEFAULT_PANEL_KAPPA,
    _DIRECT_EXTRA_1D,
    _FACE_END_LAGRANGE_8,
    _cached_leggauss,
    _lagrange_matrix_1d,
    _rho_bernstein,
)
from volumential.fmm.cutcell_local_fit.surface import SurfacePanelMesh
from volumential.mesh._uniform_boxes import UNIT_NODES as _UNIT_NODES, Q as _Q


def _unit_face_and_edge_uv() -> tuple[np.ndarray, np.ndarray]:
    gu, gv = np.meshgrid(_UNIT_NODES, _UNIT_NODES, indexing="ij")
    z, o = np.zeros(_Q), np.ones(_Q)
    edge_uv = np.concatenate(
        [np.stack(p, axis=1) for p in (
            (_UNIT_NODES, z), (_UNIT_NODES, o), (z, _UNIT_NODES), (o, _UNIT_NODES)
        )],
        axis=0,
    )
    return np.stack([gu.ravel(), gv.ravel()], axis=1), edge_uv


class FaceJumpIndex:
    """Faces of filled uniform or adaptive octree leaves and their ``8 x 8`` jumps.
    """

    def __init__(
        self, leaf_ijk: np.ndarray, leaf_lower: np.ndarray, h: float
    ) -> None:
        self.h = float(h)
        ijk = np.asarray(leaf_ijk, dtype=np.int64)
        lo_leaf = np.asarray(leaf_lower, dtype=np.float64)
        self._leaf_lo, self._leaf_h = lo_leaf, np.full(
            len(ijk), self.h, dtype=np.float64
        )
        self._face_uv, self._edge_uv = _unit_face_and_edge_uv()
        self._adaptive = False

        n_leaves = len(ijk)
        if n_leaves == 0:
            self.left = self.right = self.axis = np.zeros(0, dtype=np.int64)
            self.face_lo = self.centers = np.zeros((0, 3), dtype=np.float64)
            self.face_h = np.zeros(0, dtype=np.float64)
            self.tree: cKDTree | None = None
            return

        lo_c, hi_c = int(ijk.min()) - 1, int(ijk.max()) + 2
        span = hi_c - lo_c + 1
        key_grid = np.full((span, span, span), -1, dtype=np.int64)
        key_grid[tuple((ijk - lo_c).T)] = np.arange(n_leaves, dtype=np.int64)

        left_l, right_l, ax_l = [], [], []
        for a in range(3):
            nbr = ijk.copy()
            nbr[:, a] += 1
            left_l.append(np.arange(n_leaves, dtype=np.int64))
            right_l.append(key_grid[tuple((nbr - lo_c).T)])
            ax_l.append(np.full(n_leaves, a, dtype=np.int64))
            nbr[:, a] -= 2
            no_lo = np.flatnonzero(
                key_grid[tuple((nbr - lo_c).T)] < 0
            ).astype(np.int64)
            left_l.append(np.full(len(no_lo), -1, dtype=np.int64))
            right_l.append(no_lo)
            ax_l.append(np.full(len(no_lo), a, dtype=np.int64))

        self.left, self.right, self.axis = (
            np.concatenate(left_l), np.concatenate(right_l), np.concatenate(ax_l)
        )
        owner = np.where(self.left >= 0, self.left, self.right)
        self.face_lo = lo_leaf[owner].copy()
        self.face_h = np.full(len(owner), self.h, dtype=np.float64)
        idx = np.arange(len(owner))
        has_l = self.left >= 0
        self.face_lo[idx[has_l], self.axis[has_l]] += self.h
        c_off = np.full((len(owner), 3), 0.5 * self.h, dtype=np.float64)
        c_off[idx, self.axis] = 0.0
        self.centers = self.face_lo + c_off
        self.tree = cKDTree(self.centers)

    @classmethod
    def from_adaptive_leaves(
        cls, leaf_lower: np.ndarray, leaf_h: np.ndarray
    ) -> FaceJumpIndex:
        """Build a :class:`FaceJumpIndex` for a 2:1 balanced adaptive octree."""
        lo = np.asarray(leaf_lower, dtype=np.float64).reshape(-1, 3)
        hs = np.asarray(leaf_h, dtype=np.float64).reshape(-1)
        obj = cls.__new__(cls)
        obj._leaf_lo, obj._leaf_h = lo, hs
        obj._face_uv, obj._edge_uv = _unit_face_and_edge_uv()
        obj._adaptive = True
        if len(lo) == 0:
            obj.h = 0.0
            obj.left = obj.right = obj.axis = np.zeros(0, dtype=np.int64)
            obj.face_lo = obj.centers = np.zeros((0, 3), dtype=np.float64)
            obj.face_h = np.zeros(0, dtype=np.float64)
            obj.tree = None
            return obj

        obj.h = float(np.max(hs))
        centers = lo + 0.5 * hs[:, None]
        tree = cKDTree(centers)
        left_l: list[int] = []
        right_l: list[int] = []
        ax_l: list[int] = []
        flo_l: list[np.ndarray] = []
        fh_l: list[float] = []
        seen_same: set[tuple[int, int, int]] = set()

        for i in range(len(lo)):
            hi, li = float(hs[i]), lo[i]
            eps = 1.0e-9 * hi
            r_lim = 0.8661 * (hi + min(obj.h, 2.0 * hi)) + eps
            nbrs = tree.query_ball_point(centers[i], r_lim)
            for a in range(3):
                b0, b1 = (a + 1) % 3, (a + 2) % 3
                for side in (0, 1):
                    plane = li[a] + (hi if side else 0.0)
                    matched = False
                    finer_area = 0.0
                    for j in nbrs:
                        if j == i:
                            continue
                        hj, lj = float(hs[j]), lo[j]
                        if abs((lj[a] + (0.0 if side else hj)) - plane) > eps:
                            continue
                        ov0 = min(li[b0] + hi, lj[b0] + hj) - max(li[b0], lj[b0])
                        ov1 = min(li[b1] + hi, lj[b1] + hj) - max(li[b1], lj[b1])
                        if ov0 <= eps or ov1 <= eps:
                            continue
                        if hj < hi - eps:
                            finer_area += ov0 * ov1
                            continue
                        matched = True
                        l_id, r_id = (i, j) if side else (j, i)
                        if abs(hj - hi) <= eps:
                            key = (a, l_id, r_id)
                            if key in seen_same:
                                continue
                            seen_same.add(key)
                        f_lo = li.copy()
                        f_lo[a] = plane
                        left_l.append(l_id)
                        right_l.append(r_id)
                        ax_l.append(a)
                        flo_l.append(f_lo)
                        fh_l.append(hi)
                    if not matched and finer_area < (1.0 - 1.0e-9) * hi * hi:
                        f_lo = li.copy()
                        f_lo[a] = plane
                        left_l.append(i if side else -1)
                        right_l.append(-1 if side else i)
                        ax_l.append(a)
                        flo_l.append(f_lo)
                        fh_l.append(hi)

        obj.left, obj.right, obj.axis = (np.asarray(v, dtype=np.int64) for v in (
            left_l, right_l, ax_l
        ))
        obj.face_lo = np.asarray(flo_l, dtype=np.float64).reshape(-1, 3)
        obj.face_h = np.asarray(fh_l, dtype=np.float64)
        c_off = np.repeat(0.5 * obj.face_h[:, None], 3, axis=1)
        c_off[np.arange(len(obj.axis)), obj.axis] = 0.0
        obj.centers = obj.face_lo + c_off
        obj.tree = cKDTree(obj.centers) if len(obj.centers) else None
        return obj

    def _assemble_face_pts(self, face_ids: np.ndarray, uv: np.ndarray) -> np.ndarray:
        f_ids = np.asarray(face_ids, dtype=np.int64)
        pts = np.empty((len(f_ids), len(uv), 3), dtype=np.float64)
        for a in range(3):
            m = self.axis[f_ids] == a
            if m.any():
                b0, b1 = [b for b in range(3) if b != a]
                pts[m, :, a], pts[m, :, b0], pts[m, :, b1] = 0.0, uv[:, 0], uv[:, 1]
        return self.face_lo[f_ids][:, None, :] + self.face_h[f_ids][
            :, None, None
        ] * pts

    def face_points(self, face_ids: np.ndarray) -> np.ndarray:
        """Return the ``64`` Gauss points ``(n_faces, 64, 3)`` on *face_ids*."""
        return self._assemble_face_pts(face_ids, self._face_uv)

    def face_edge_points(self, face_ids: np.ndarray) -> np.ndarray:
        """Return the ``32`` perimeter edge points ``(n_faces, 32, 3)`` on
        *face_ids*."""
        return self._assemble_face_pts(face_ids, self._edge_uv)

    def _side_trace(
        self, density: np.ndarray, face_ids: np.ndarray, right: bool
    ) -> np.ndarray:
        f_ids = np.asarray(face_ids, dtype=np.int64)
        rows = (self.right if right else self.left)[f_ids]
        out = np.zeros((len(f_ids), 64), dtype=np.float64)
        end_w = _FACE_END_LAGRANGE_8[0 if right else 1]
        g_8, _ = _cached_leggauss(_Q)
        for a in range(3):
            k = np.flatnonzero((self.axis[f_ids] == a) & (rows >= 0))
            if len(k) == 0:
                continue
            r_k = rows[k]
            trace = np.einsum(
                "i,lijk->ljk", end_w,
                np.moveaxis(density[r_k].reshape(-1, _Q, _Q, _Q), a + 1, 1)
            )
            if self._adaptive:
                b0, b1 = [b for b in range(3) if b != a]
                for loc_i in np.flatnonzero(
                    self._leaf_h[r_k] > self.face_h[f_ids[k]] * 1.01
                ):
                    fid, rid = int(f_ids[k[loc_i]]), int(r_k[loc_i])
                    fh_v, lh_v = float(self.face_h[fid]), float(self._leaf_h[rid])
                    m0 = _lagrange_matrix_1d(
                        g_8,
                        2.0 * (
                            self.face_lo[fid, b0] + fh_v * _UNIT_NODES
                            - self._leaf_lo[rid, b0]
                        ) / lh_v - 1.0
                    )
                    m1 = _lagrange_matrix_1d(
                        g_8,
                        2.0 * (
                            self.face_lo[fid, b1] + fh_v * _UNIT_NODES
                            - self._leaf_lo[rid, b1]
                        ) / lh_v - 1.0
                    )
                    trace[loc_i] = m0 @ trace[loc_i] @ m1.T
            out[k] = trace.reshape(-1, 64)
        return out

    def jumps(self, density: np.ndarray, face_ids: np.ndarray) -> np.ndarray:
        """Return face density jumps ``J(y) = |F_left(y) - F_right(y)|``."""
        return np.abs(self._side_trace(
            density, face_ids, right=False
        ) - self._side_trace(density, face_ids, right=True))


def compute_panel_jump_indicator(
    mesh: SurfacePanelMesh,
    faces: FaceJumpIndex,
    density: np.ndarray,
    *,
    kappa: float = _DEFAULT_PANEL_KAPPA,
    weight_mode: Literal["sin", "two_sin2", "unit"] = "sin",
    edge_only_uncrossed: bool = False,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Compute the Section 6 panel jump indicator ``theta(e)`` for every panel."""
    n_pan = mesh.n_panels
    theta, worst_face, worst_dist = np.zeros(n_pan), np.full(
        n_pan, -1, dtype=np.int64
    ), np.zeros(n_pan)
    if n_pan == 0 or faces.tree is None or len(faces.axis) == 0:
        return theta, worst_face, worst_dist

    g_p, _ = _cached_leggauss(mesh.order)
    half_gap = float(np.diff(g_p).max() / 4.0) if mesh.order >= 2 else 0.0475
    centers = mesh.nodes.mean(axis=1)
    radii = np.sqrt(np.sum(
        (mesh.nodes - centers[:, None, :]) ** 2, axis=2
    ).max(axis=1))
    side_l = mesh.side_lengths
    near_lists = faces.tree.query_ball_point(
        centers, radii + side_l + 0.7072 * faces.h
    )
    all_near = np.unique(
        np.concatenate(
            [np.asarray(nb, dtype=np.int64) for nb in near_lists if nb]
            or [np.zeros(0, dtype=np.int64)]
        )
    )
    if len(all_near) == 0:
        return theta, worst_face, worst_dist

    pos = np.full(len(faces.axis), -1, dtype=np.int64)
    pos[all_near] = np.arange(len(all_near), dtype=np.int64)
    j_all, y_all = faces.jumps(density, all_near), faces.face_points(all_near)
    jm_all, ax_all, cen_all, fh_all = (
        j_all.max(axis=1), faces.axis[all_near], faces.centers[all_near],
        faces.face_h[all_near]
    )

    crossed_all = np.ones(len(all_near), dtype=bool)
    perim = np.zeros((_Q, _Q), dtype=bool)
    perim[0, :] = perim[-1, :] = perim[:, 0] = perim[:, -1] = True
    perim_flat = perim.ravel()
    if edge_only_uncrossed:
        d_f = mesh.surface.find_foot_points(
            y_all.reshape(-1, 3), sample_spacing=0.2 * float(np.min(fh_all))
        ).depth.reshape(len(all_near), 64)
        crossed_all = (d_f.min(axis=1) <= 0.0) & (d_f.max(axis=1) >= 0.0)

    for e in range(n_pan):
        cand_f = np.asarray(near_lists[e], dtype=np.int64)
        if len(cand_f) == 0:
            continue
        p_idx, l_e = pos[cand_f], float(side_l[e])
        r2 = 2.0 / max(l_e, 1.0e-30)
        px, pn = mesh.nodes[e], mesh.normals[e]
        d_c = np.sqrt(np.min(
            np.sum((cen_all[p_idx][:, None, :] - px[None, :, :]) ** 2, axis=2),
            axis=1
        )) - 0.7072 * fh_all[p_idx] - half_gap * l_e
        ub = np.where(
            d_c > l_e, 0.0,
            jm_all[p_idx] * (_rho_bernstein(np.maximum(d_c, 0.0) * r2) ** -16.0)
        )
        if weight_mode == "two_sin2":
            ub = 2.0 * ub

        best, best_f, best_d = 0.0, -1, 0.0
        for idx_o in np.argsort(-ub):
            if float(ub[idx_o]) <= best:
                break
            loc_f = int(p_idx[idx_o])
            use_p = edge_only_uncrossed and (not crossed_all[loc_f])
            pts_f, j_f = (
                y_all[loc_f][perim_flat], j_all[loc_f][perim_flat]
            ) if use_p else (y_all[loc_f], j_all[loc_f])
            act = j_f > (best * (0.5 if weight_mode == "two_sin2" else 1.0))
            if not act.any():
                continue
            yf, jf = pts_f[act], j_f[act]
            d2 = np.sum((yf[:, None, :] - px[None, :, :]) ** 2, axis=2)
            jm_i = np.argmin(d2, axis=1)
            dist = np.maximum(
                np.sqrt(d2[np.arange(len(yf)), jm_i]) - half_gap * l_e, 0.0
            )
            in_r = dist <= l_e
            if not in_r.any():
                continue
            dist_r = dist[in_r]
            val = jf[in_r] * (_rho_bernstein(dist_r * r2) ** -16.0)
            sin2 = np.maximum(1.0 - pn[jm_i[in_r], ax_all[loc_f]] ** 2, 0.0)
            if weight_mode == "sin":
                val *= np.sqrt(sin2)
            elif weight_mode == "two_sin2":
                val *= 2.0 * sin2
            li = int(np.argmax(val))
            if float(val[li]) > best:
                best, best_f, best_d = (
                    float(val[li]), int(cand_f[idx_o]), float(dist_r[li])
                )

        theta[e], worst_face[e], worst_dist[e] = (
            kappa * ((0.5 * l_e) ** 2) * best, best_f, best_d
        )
    return theta, worst_face, worst_dist


@dataclass(frozen=True)
class PanelRefinementResult:
    """Result of adaptive jump-driven or direct-misfit surface panel refinement."""

    mesh: SurfacePanelMesh
    theta: np.ndarray
    limit: float
    n_base_panels: int
    n_final_panels: int
    max_level_reached: int
    panel_flag: bool


def _run_panel_refinement_loop(
    base_mesh: SurfacePanelMesh,
    score_fn: Callable[[SurfacePanelMesh], np.ndarray],
    *,
    b_max: float,
    eta_abs: float,
    eps: float,
    c_eta: float,
    max_level: int,
    respect_existing_levels: bool = True,
) -> PanelRefinementResult:
    n_base, limit = base_mesh.n_panels, max(
        float(eps) * float(b_max), float(c_eta) * float(eta_abs)
    )
    b_lim = 1.0e-8 * max(float(b_max), 1.0e-30)
    done_ch, done_box, done_lvl, done_sc = [], [], [], []
    todo = base_mesh

    for lvl in range(max_level + 1):
        if todo.n_panels == 0:
            break
        sc = score_fn(todo)
        split = (
            (
                (sc > limit) & (todo.levels < max_level) if respect_existing_levels
                else (sc > limit)
            )
            if lvl < max_level
            else np.zeros(todo.n_panels, dtype=bool)
        )
        keep = ~split
        if keep.any():
            done_ch.append(todo.charts[keep])
            done_box.append(todo.boxes[keep])
            done_lvl.append(
                todo.levels[keep] if respect_existing_levels
                else np.full(int(keep.sum()), lvl, dtype=np.int64)
            )
            done_sc.append(sc[keep])
        if not split.any():
            if lvl == 0 and respect_existing_levels:
                return PanelRefinementResult(
                    base_mesh, sc, limit, n_base, base_mesh.n_panels,
                    int(base_mesh.levels.max()) if len(base_mesh.levels) else 0,
                    bool(float(sc.max()) > b_lim) if len(sc) else False,
                )
            break
        sb = todo.boxes[split]
        um, vm = 0.5 * (sb[:, 0] + sb[:, 1]), 0.5 * (sb[:, 2] + sb[:, 3])
        q_boxes = np.concatenate(
            [np.stack(q, axis=1) for q in (
                (sb[:, 0], um, sb[:, 2], vm), (um, sb[:, 1], sb[:, 2], vm),
                (sb[:, 0], um, vm, sb[:, 3]), (um, sb[:, 1], vm, sb[:, 3])
            )],
            axis=0,
        )
        s_lvl = todo.levels[split] + 1 if respect_existing_levels else np.full(
            int(split.sum()), lvl + 1, dtype=np.int64
        )
        todo = base_mesh.surface.build_panel_mesh(
            np.tile(todo.charts[split], 4), q_boxes, order=base_mesh.order,
            levels=np.tile(s_lvl, 4)
        )

    final_lvl, final_sc = np.concatenate(done_lvl), np.concatenate(done_sc)
    final_mesh = base_mesh.surface.build_panel_mesh(
        np.concatenate(done_ch), np.concatenate(done_box), order=base_mesh.order,
        levels=final_lvl
    )
    return PanelRefinementResult(
        final_mesh, final_sc, limit, n_base, final_mesh.n_panels,
        int(final_lvl.max()) if len(final_lvl) else 0,
        bool(float(final_sc.max()) > b_lim) if len(final_sc) else False,
    )


def adapt_panels_by_face_jumps(
    base_mesh: SurfacePanelMesh, faces: FaceJumpIndex, density: np.ndarray, *,
    b_max: float, eta_abs: float, eps: float = _DEFAULT_PANEL_EPS,
    c_eta: float = _DEFAULT_PANEL_C,
    kappa: float = _DEFAULT_PANEL_KAPPA, max_level: int = 3,
    weight_mode: Literal[
        "sin", "two_sin2", "unit"
    ] = "sin", edge_only_uncrossed: bool = False,
) -> PanelRefinementResult:
    """Refine surface panels where nearby volume-density face jumps exceed *limit*.
    """
    return _run_panel_refinement_loop(
        base_mesh,
        lambda m: compute_panel_jump_indicator(
            m, faces, density, kappa=kappa, weight_mode=weight_mode,
            edge_only_uncrossed=edge_only_uncrossed
        )[0],
        b_max=b_max, eta_abs=eta_abs, eps=eps, c_eta=c_eta, max_level=max_level,
        respect_existing_levels=True,
    )


def direct_panel_misfit(
    mesh: SurfacePanelMesh, trace_fn: Callable[[np.ndarray], np.ndarray]
) -> np.ndarray:
    """Evaluate ``max |g - I g|`` on ``8 x 8`` extra points per panel."""
    p = mesh.order
    g_p, _ = _cached_leggauss(p)
    if p == 16:
        extra_1d = _DIRECT_EXTRA_1D
    else:
        mids = 0.5 * (g_p[1:] + g_p[:-1])
        extra_1d = np.concatenate([
            [-1.0],
            mids[np.unique(np.linspace(0, len(mids) - 1, 6).astype(np.int64))], [1.0]
        ])
    lx = _lagrange_matrix_1d(g_p, extra_1d)
    eu, ev = np.meshgrid(extra_1d, extra_1d, indexing="ij")
    n_ext = len(eu.ravel())
    hu, hv = 0.5 * (
        mesh.boxes[:, 1] - mesh.boxes[:, 0]
    ), 0.5 * (mesh.boxes[:, 3] - mesh.boxes[:, 2])
    u0, v0 = 0.5 * (
        mesh.boxes[:, 0] + mesh.boxes[:, 1]
    ), 0.5 * (mesh.boxes[:, 2] + mesh.boxes[:, 3])
    extra_pts = mesh.surface.eval_jet(
        np.repeat(mesh.charts, n_ext),
        (u0[:, None] + hu[:, None] * eu.ravel()[None, :]).ravel(),
        (v0[:, None] + hv[:, None] * ev.ravel()[None, :]).ravel(),
    )[:, 0, :]
    g_all = np.asarray(
        trace_fn(np.concatenate([mesh.nodes.reshape(-1, 3), extra_pts], axis=0)),
        dtype=np.float64
    ).reshape(-1)
    interp = np.einsum(
        "ai,eij,bj->eab", lx, g_all[: mesh.n_nodes].reshape(mesh.n_panels, p, p), lx
    ).reshape(mesh.n_panels, n_ext)
    return np.max(
        np.abs(g_all[mesh.n_nodes :].reshape(mesh.n_panels, n_ext) - interp), axis=1
    )


def adapt_panels_by_direct_misfit(
    base_mesh: SurfacePanelMesh, trace_fn: Callable[[np.ndarray], np.ndarray], *,
    b_max: float, eta_abs: float, eps: float = _DEFAULT_PANEL_EPS,
    c_eta: float = _DEFAULT_PANEL_C, max_level: int = 3,
) -> PanelRefinementResult:
    """Refine surface panels using the direct ``8 x 8`` extra-point trace misfit
    test."""
    return _run_panel_refinement_loop(
        base_mesh, lambda m: direct_panel_misfit(m, trace_fn),
        b_max=b_max, eta_abs=eta_abs, eps=eps, c_eta=c_eta, max_level=max_level,
        respect_existing_levels=False,
    )
