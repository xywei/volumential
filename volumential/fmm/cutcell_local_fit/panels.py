# SPDX-License-Identifier: MIT
"""Face jump index, jump-driven panel splitting, and direct misfit test.

Computes ``8 x 8`` density jumps across faces of filled uniform-grid leaves,
evaluates jump-driven surface panel refinement indicators, and provides the
direct ``8 x 8`` extra-point trace misfit adaptive surface refinement rule.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from typing import Literal

import numpy as np
from scipy.spatial import KDTree as cKDTree

from volumential.fmm.cutcell_local_fit.basis import (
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
from volumential.mesh._uniform_boxes import (
    UNIT_NODES as _UNIT_NODES,
    Q as _Q,
)


class FaceJumpIndex:
    """Faces of filled uniform-grid leaves and their ``8 x 8`` density jumps."""

    def __init__(
        self,
        leaf_ijk: np.ndarray,
        leaf_lower: np.ndarray,
        h: float,
    ) -> None:
        self.h = float(h)
        ijk = np.asarray(leaf_ijk, dtype=np.int64)
        lo_leaf = np.asarray(leaf_lower, dtype=np.float64)
        n_leaves = len(ijk)
        if n_leaves == 0:
            self.left = np.zeros(0, dtype=np.int64)
            self.right = np.zeros(0, dtype=np.int64)
            self.axis = np.zeros(0, dtype=np.int64)
            self.face_lo = np.zeros((0, 3), dtype=np.float64)
            self.centers = np.zeros((0, 3), dtype=np.float64)
            self.tree: cKDTree | None = None
            return

        lo_c = int(ijk.min()) - 1
        hi_c = int(ijk.max()) + 2
        span = hi_c - lo_c + 1
        key_grid = np.full((span, span, span), -1, dtype=np.int64)
        key_grid[tuple((ijk - lo_c).T)] = np.arange(n_leaves, dtype=np.int64)

        left_list: list[np.ndarray] = []
        right_list: list[np.ndarray] = []
        ax_list: list[np.ndarray] = []
        for a in range(3):
            nbr_hi = ijk.copy()
            nbr_hi[:, a] += 1
            r_hi = key_grid[tuple((nbr_hi - lo_c).T)]
            left_list.append(np.arange(n_leaves, dtype=np.int64))
            right_list.append(r_hi)
            ax_list.append(np.full(n_leaves, a, dtype=np.int64))

            nbr_lo = ijk.copy()
            nbr_lo[:, a] -= 1
            no_lo = np.flatnonzero(key_grid[tuple((nbr_lo - lo_c).T)] < 0)
            left_list.append(np.full(len(no_lo), -1, dtype=np.int64))
            right_list.append(no_lo.astype(np.int64))
            ax_list.append(np.full(len(no_lo), a, dtype=np.int64))

        self.left = np.concatenate(left_list)
        self.right = np.concatenate(right_list)
        self.axis = np.concatenate(ax_list)
        owner = np.where(self.left >= 0, self.left, self.right)
        self.face_lo = lo_leaf[owner].copy()
        idx = np.arange(len(owner))
        has_left = self.left >= 0
        self.face_lo[idx[has_left], self.axis[has_left]] += self.h
        c_off = np.full((len(owner), 3), 0.5 * self.h, dtype=np.float64)
        c_off[idx, self.axis] = 0.0
        self.centers = self.face_lo + c_off
        self.tree = cKDTree(self.centers)

        gu, gv = np.meshgrid(_UNIT_NODES, _UNIT_NODES, indexing="ij")
        self._face_uv = np.stack([gu.ravel(), gv.ravel()], axis=1)
        # 28 boundary-edge points on [0, 1]^2 (for edge_only_uncrossed mode)
        edge_pts = np.concatenate(
            [
                np.stack([_UNIT_NODES, np.zeros(_Q)], axis=1),
                np.stack([_UNIT_NODES, np.ones(_Q)], axis=1),
                np.stack([np.zeros(_Q), _UNIT_NODES], axis=1),
                np.stack([np.ones(_Q), _UNIT_NODES], axis=1),
            ],
            axis=0,
        )
        self._edge_uv = edge_pts

    def face_points(self, face_ids: np.ndarray) -> np.ndarray:
        """Return the ``64`` Gauss points ``(n_faces, 64, 3)`` on *face_ids*."""
        f_ids = np.asarray(face_ids, dtype=np.int64)
        pts = np.empty((len(f_ids), 64, 3), dtype=np.float64)
        for a in range(3):
            mask = self.axis[f_ids] == a
            if not mask.any():
                continue
            others = [b for b in range(3) if b != a]
            pts[mask, :, a] = 0.0
            pts[mask, :, others[0]] = self._face_uv[:, 0]
            pts[mask, :, others[1]] = self._face_uv[:, 1]
        return self.face_lo[f_ids][:, None, :] + self.h * pts

    def face_edge_points(self, face_ids: np.ndarray) -> np.ndarray:
        """Return the ``32`` perimeter edge points ``(n_faces, 32, 3)`` on
        *face_ids*.
        """
        f_ids = np.asarray(face_ids, dtype=np.int64)
        pts = np.empty((len(f_ids), len(self._edge_uv), 3), dtype=np.float64)
        for a in range(3):
            mask = self.axis[f_ids] == a
            if not mask.any():
                continue
            others = [b for b in range(3) if b != a]
            pts[mask, :, a] = 0.0
            pts[mask, :, others[0]] = self._edge_uv[:, 0]
            pts[mask, :, others[1]] = self._edge_uv[:, 1]
        return self.face_lo[f_ids][:, None, :] + self.h * pts

    def _side_trace(
        self, density: np.ndarray, face_ids: np.ndarray, right: bool
    ) -> np.ndarray:
        """Evaluate left or right leaf polynomial traces on ``8 x 8`` face nodes."""
        f_ids = np.asarray(face_ids, dtype=np.int64)
        rows = (self.right if right else self.left)[f_ids]
        out = np.zeros((len(f_ids), 64), dtype=np.float64)
        end_w = _FACE_END_LAGRANGE_8[0 if right else 1]
        for a in range(3):
            k = np.flatnonzero((self.axis[f_ids] == a) & (rows >= 0))
            if len(k) == 0:
                continue
            block = np.moveaxis(density[rows[k]].reshape(-1, _Q, _Q, _Q), a + 1, 1)
            out[k] = np.einsum("i,lijk->ljk", end_w, block).reshape(-1, 64)
        return out

    def jumps(self, density: np.ndarray, face_ids: np.ndarray) -> np.ndarray:
        """Return face density jumps ``J(y) = |F_left(y) - F_right(y)|`` of shape
        ``(n_faces, 64)``.
        """
        return np.abs(
            self._side_trace(density, face_ids, right=False)
            - self._side_trace(density, face_ids, right=True)
        )


def compute_panel_jump_indicator(
    mesh: SurfacePanelMesh,
    faces: FaceJumpIndex,
    density: np.ndarray,
    *,
    kappa: float = _DEFAULT_PANEL_KAPPA,
    weight_mode: Literal["sin", "two_sin2", "unit"] = "sin",
    edge_only_uncrossed: bool = False,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Compute the Section 6 panel jump indicator ``theta(e)`` for every panel.

    .. math::

       \\theta(e) = \\kappa (L_e / 2)^2
       \\max_{y:\\, d(y) \\le L_e} J(y)\\, w(\\beta)\\, \\rho(2 d(y) / L_e)^{-16}.

    Parameters
    ----------
    mesh:
        Surface panel mesh (typically order 16).
    faces:
        :class:`FaceJumpIndex` of filled leaves.
    density:
        Filled-leaf nodal density, shape ``(n_filled, 512)``.
    kappa:
        Baseline kink constant (default ``4.8418e-4``).
    weight_mode:
        Weight factor choice:

        - ``"sin"`` (default): baseline
          :math:`w(\\beta) = |\\sin\\beta| = \\sqrt{1 - n_{\\text{axis}}^2}`.
        - ``"two_sin2"``: analytical factor-of-2 constant correction
          :math:`w(\\beta) = 2 \\sin^2\\beta = 2 (1 - n_{\\text{axis}}^2)`
          for two-sided extensions across :math:`S`.
        - ``"unit"``: :math:`w(\\beta) = 1`.
    edge_only_uncrossed:
        If ``True``, faces that do not cross the boundary surface :math:`S`
        have their distance read only from their 4 perimeter edges (where the
        potential is non-smooth) rather than interior face points, reducing
        over-refinement on smooth faces parallel to :math:`S`.

    Returns
    -------
    tuple[numpy.ndarray, numpy.ndarray, numpy.ndarray]
        ``(theta, worst_face_id, worst_distance)`` of length ``mesh.n_panels``.
    """
    n_pan = mesh.n_panels
    theta = np.zeros(n_pan, dtype=np.float64)
    worst_face = np.full(n_pan, -1, dtype=np.int64)
    worst_dist = np.zeros(n_pan, dtype=np.float64)
    if n_pan == 0 or faces.tree is None or len(faces.axis) == 0:
        return theta, worst_face, worst_dist

    g_p, _ = _cached_leggauss(mesh.order)
    half_gap = float(np.diff(g_p).max() / 4.0) if mesh.order >= 2 else 0.0475

    centers = mesh.nodes.mean(axis=1)
    radii = np.sqrt(
        np.sum((mesh.nodes - centers[:, None, :]) ** 2, axis=2).max(axis=1)
    )
    side_l = mesh.side_lengths
    near_lists = faces.tree.query_ball_point(
        centers, radii + side_l + 0.7072 * faces.h
    )

    # Unique active faces across all panels
    all_near = np.unique(
        np.concatenate(
            [np.asarray(lst, dtype=np.int64) for lst in near_lists if len(lst) > 0]
            or [np.zeros(0, dtype=np.int64)]
        )
    )
    if len(all_near) == 0:
        return theta, worst_face, worst_dist

    pos = np.full(len(faces.axis), -1, dtype=np.int64)
    pos[all_near] = np.arange(len(all_near), dtype=np.int64)
    j_all = faces.jumps(density, all_near)
    y_all = faces.face_points(all_near)
    jm_all = j_all.max(axis=1)
    ax_all = faces.axis[all_near]
    cen_all = faces.centers[all_near]

    # Optional crossing classification for edge_only_uncrossed
    crossed_all = np.ones(len(all_near), dtype=bool)
    perim_mask = np.zeros((_Q, _Q), dtype=bool)
    perim_mask[0, :] = True
    perim_mask[-1, :] = True
    perim_mask[:, 0] = True
    perim_mask[:, -1] = True
    perim_flat = perim_mask.ravel()
    if edge_only_uncrossed:
        d_face = mesh.surface.find_foot_points(
            y_all.reshape(-1, 3), sample_spacing=0.2 * faces.h
        ).depth.reshape(len(all_near), 64)
        crossed_all = (d_face.min(axis=1) <= 0.0) & (d_face.max(axis=1) >= 0.0)

    for e in range(n_pan):
        cand_f = np.asarray(near_lists[e], dtype=np.int64)
        if len(cand_f) == 0:
            continue
        p_idx = pos[cand_f]
        l_e = float(side_l[e])
        r2 = 2.0 / max(l_e, 1.0e-30)
        px = mesh.nodes[e]  # (p^2, 3)
        pn = mesh.normals[e]  # (p^2, 3)

        # Upper bound per face for branch-and-bound pruning
        diff_c = cen_all[p_idx][:, None, :] - px[None, :, :]
        d_c = (
            np.sqrt(np.min(np.sum(diff_c * diff_c, axis=2), axis=1))
            - 0.7072 * faces.h
            - half_gap * l_e
        )
        ub = np.where(
            d_c > l_e,
            0.0,
            jm_all[p_idx] * (_rho_bernstein(np.maximum(d_c, 0.0) * r2) ** -16.0),
        )
        if weight_mode == "two_sin2":
            ub = 2.0 * ub
        order = np.argsort(-ub)

        best = 0.0
        best_f = -1
        best_d = 0.0
        for idx_o in order:
            if float(ub[idx_o]) <= best:
                break
            loc_f = int(p_idx[idx_o])
            if edge_only_uncrossed and (not crossed_all[loc_f]):
                pts_f = y_all[loc_f][perim_flat]
                j_f = j_all[loc_f][perim_flat]
            else:
                pts_f = y_all[loc_f]
                j_f = j_all[loc_f]
            active_y = j_f > (best * (0.5 if weight_mode == "two_sin2" else 1.0))
            if not active_y.any():
                continue
            yf = pts_f[active_y]
            jf = j_f[active_y]
            d2 = np.sum((yf[:, None, :] - px[None, :, :]) ** 2, axis=2)
            jm_idx = np.argmin(d2, axis=1)
            dist = np.maximum(
                np.sqrt(d2[np.arange(len(yf)), jm_idx]) - half_gap * l_e, 0.0
            )
            in_range = dist <= l_e
            if not in_range.any():
                continue
            dist_r = dist[in_range]
            val = jf[in_range] * (_rho_bernstein(dist_r * r2) ** -16.0)
            n_ax = pn[jm_idx[in_range], ax_all[loc_f]]
            sin2 = np.maximum(1.0 - n_ax * n_ax, 0.0)
            if weight_mode == "sin":
                val = val * np.sqrt(sin2)
            elif weight_mode == "two_sin2":
                val = val * (2.0 * sin2)
            loc_best_i = int(np.argmax(val))
            loc_best = float(val[loc_best_i])
            if loc_best > best:
                best = loc_best
                best_f = int(cand_f[idx_o])
                best_d = float(dist_r[loc_best_i])

        theta[e] = kappa * ((0.5 * l_e) ** 2) * best
        worst_face[e] = best_f
        worst_dist[e] = best_d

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


def adapt_panels_by_face_jumps(
    base_mesh: SurfacePanelMesh,
    faces: FaceJumpIndex,
    density: np.ndarray,
    *,
    b_max: float,
    eta_abs: float,
    eps: float = _DEFAULT_PANEL_EPS,
    c_eta: float = _DEFAULT_PANEL_C,
    kappa: float = _DEFAULT_PANEL_KAPPA,
    max_level: int = 3,
    weight_mode: Literal["sin", "two_sin2", "unit"] = "sin",
    edge_only_uncrossed: bool = False,
) -> PanelRefinementResult:
    """Refine surface panels where nearby volume-density face jumps exceed *limit*
    (Section 6).

    Splits any panel with :math:`\\theta(e) > \\max(\\varepsilon M_b, c
    \\eta_{\\text{abs}})`
    into four sub-panels in parameter space, up to *max_level* subdivisions.
    """
    n_base = base_mesh.n_panels
    limit = max(float(eps) * float(b_max), float(c_eta) * float(eta_abs))

    done_ch: list[np.ndarray] = []
    done_box: list[np.ndarray] = []
    done_lvl: list[np.ndarray] = []
    done_theta: list[np.ndarray] = []

    todo_mesh = base_mesh
    for lvl in range(max_level + 1):
        if todo_mesh.n_panels == 0:
            break
        th, _, _ = compute_panel_jump_indicator(
            todo_mesh,
            faces,
            density,
            kappa=kappa,
            weight_mode=weight_mode,
            edge_only_uncrossed=edge_only_uncrossed,
        )
        split = (
            (th > limit) & (todo_mesh.levels < max_level)
            if lvl < max_level
            else np.zeros(todo_mesh.n_panels, dtype=bool)
        )
        keep = ~split
        if keep.any():
            done_ch.append(todo_mesh.charts[keep])
            done_box.append(todo_mesh.boxes[keep])
            done_lvl.append(todo_mesh.levels[keep])
            done_theta.append(th[keep])
        if not split.any():
            if lvl == 0:
                return PanelRefinementResult(
                    mesh=base_mesh,
                    theta=th,
                    limit=limit,
                    n_base_panels=n_base,
                    n_final_panels=base_mesh.n_panels,
                    max_level_reached=int(base_mesh.levels.max())
                    if len(base_mesh.levels)
                    else 0,
                    panel_flag=bool(
                        float(th.max()) > 1.0e-8 * max(float(b_max), 1.0e-30)
                    )
                    if len(th)
                    else False,
                )
            break
        s_ch = todo_mesh.charts[split]
        s_box = todo_mesh.boxes[split]
        s_lvl = todo_mesh.levels[split] + 1
        u_m = 0.5 * (s_box[:, 0] + s_box[:, 1])
        v_m = 0.5 * (s_box[:, 2] + s_box[:, 3])
        q_boxes = np.concatenate(
            [
                np.stack(q, axis=1)
                for q in (
                    (s_box[:, 0], u_m, s_box[:, 2], v_m),
                    (u_m, s_box[:, 1], s_box[:, 2], v_m),
                    (s_box[:, 0], u_m, v_m, s_box[:, 3]),
                    (u_m, s_box[:, 1], v_m, s_box[:, 3]),
                )
            ],
            axis=0,
        )
        todo_mesh = base_mesh.surface.build_panel_mesh(
            np.tile(s_ch, 4),
            q_boxes,
            order=base_mesh.order,
            levels=np.tile(s_lvl, 4),
        )

    final_ch = np.concatenate(done_ch, axis=0)
    final_box = np.concatenate(done_box, axis=0)
    final_lvl = np.concatenate(done_lvl, axis=0)
    final_th = np.concatenate(done_theta, axis=0)
    final_mesh = base_mesh.surface.build_panel_mesh(
        final_ch, final_box, order=base_mesh.order, levels=final_lvl
    )
    return PanelRefinementResult(
        mesh=final_mesh,
        theta=final_th,
        limit=limit,
        n_base_panels=n_base,
        n_final_panels=final_mesh.n_panels,
        max_level_reached=int(final_lvl.max()) if len(final_lvl) else 0,
        panel_flag=bool(float(final_th.max()) > 1.0e-8 * max(float(b_max), 1.0e-30))
        if len(final_th)
        else False,
    )


def direct_panel_misfit(
    mesh: SurfacePanelMesh,
    trace_fn: Callable[[np.ndarray], np.ndarray],
) -> np.ndarray:
    """Evaluate ``max |g - I g|`` on ``8 x 8`` extra points per panel (Section 6
    direct test).

    For each panel, evaluates ``trace_fn`` at both the ``p x p`` Gauss nodes
    and the ``8 x 8`` extra check points (ends ``[-1, 1]`` and midpoints of
    node gaps 2, 5, 7, 9, 11, 14 for ``p = 16``), and returns the maximum
    interpolation defect per panel.
    """
    p = mesh.order
    g_p, _ = _cached_leggauss(p)
    if p == 16:
        extra_1d = _DIRECT_EXTRA_1D
    else:
        mids = 0.5 * (g_p[1:] + g_p[:-1])
        pick = np.unique(np.linspace(0, len(mids) - 1, 6).astype(np.int64))
        extra_1d = np.concatenate([[-1.0], mids[pick], [1.0]])
    lx = _lagrange_matrix_1d(g_p, extra_1d)
    eu, ev = np.meshgrid(extra_1d, extra_1d, indexing="ij")
    eu_f, ev_f = eu.ravel(), ev.ravel()
    n_ext = len(eu_f)

    hu = 0.5 * (mesh.boxes[:, 1] - mesh.boxes[:, 0])
    hv = 0.5 * (mesh.boxes[:, 3] - mesh.boxes[:, 2])
    u0 = 0.5 * (mesh.boxes[:, 0] + mesh.boxes[:, 1])
    v0 = 0.5 * (mesh.boxes[:, 2] + mesh.boxes[:, 3])
    u_all = (u0[:, None] + hu[:, None] * eu_f[None, :]).ravel()
    v_all = (v0[:, None] + hv[:, None] * ev_f[None, :]).ravel()
    ch_all = np.repeat(mesh.charts, n_ext)
    extra_pts = mesh.surface.eval_jet(ch_all, u_all, v_all)[:, 0, :]

    all_pts = np.concatenate([mesh.nodes.reshape(-1, 3), extra_pts], axis=0)
    g_all = np.asarray(trace_fn(all_pts), dtype=np.float64).reshape(-1)
    n_nod = mesh.n_nodes
    g_nod = g_all[:n_nod].reshape(mesh.n_panels, p, p)
    g_ext = g_all[n_nod:].reshape(mesh.n_panels, n_ext)
    interp = np.einsum("ai,eij,bj->eab", lx, g_nod, lx).reshape(mesh.n_panels, n_ext)
    return np.max(np.abs(g_ext - interp), axis=1)


def adapt_panels_by_direct_misfit(
    base_mesh: SurfacePanelMesh,
    trace_fn: Callable[[np.ndarray], np.ndarray],
    *,
    b_max: float,
    eta_abs: float,
    eps: float = _DEFAULT_PANEL_EPS,
    c_eta: float = _DEFAULT_PANEL_C,
    max_level: int = 3,
) -> PanelRefinementResult:
    """Refine surface panels using the direct ``8 x 8`` extra-point trace misfit
    test.
    """
    n_base = base_mesh.n_panels
    limit = max(float(eps) * float(b_max), float(c_eta) * float(eta_abs))
    done_ch: list[np.ndarray] = []
    done_box: list[np.ndarray] = []
    done_lvl: list[np.ndarray] = []
    done_err: list[np.ndarray] = []

    todo_mesh = base_mesh
    for lvl in range(max_level + 1):
        if todo_mesh.n_panels == 0:
            break
        err = direct_panel_misfit(todo_mesh, trace_fn)
        split = (
            (err > limit)
            if lvl < max_level
            else np.zeros(todo_mesh.n_panels, dtype=bool)
        )
        keep = ~split
        if keep.any():
            done_ch.append(todo_mesh.charts[keep])
            done_box.append(todo_mesh.boxes[keep])
            done_lvl.append(np.full(int(np.sum(keep)), lvl, dtype=np.int64))
            done_err.append(err[keep])
        if not split.any():
            break
        s_ch = todo_mesh.charts[split]
        s_box = todo_mesh.boxes[split]
        u_m = 0.5 * (s_box[:, 0] + s_box[:, 1])
        v_m = 0.5 * (s_box[:, 2] + s_box[:, 3])
        q_boxes = np.concatenate(
            [
                np.stack(q, axis=1)
                for q in (
                    (s_box[:, 0], u_m, s_box[:, 2], v_m),
                    (u_m, s_box[:, 1], s_box[:, 2], v_m),
                    (s_box[:, 0], u_m, v_m, s_box[:, 3]),
                    (u_m, s_box[:, 1], v_m, s_box[:, 3]),
                )
            ],
            axis=0,
        )
        todo_mesh = base_mesh.surface.build_panel_mesh(
            np.tile(s_ch, 4),
            q_boxes,
            order=base_mesh.order,
            levels=np.full(len(q_boxes), lvl + 1, dtype=np.int64),
        )

    final_ch = np.concatenate(done_ch, axis=0)
    final_box = np.concatenate(done_box, axis=0)
    final_lvl = np.concatenate(done_lvl, axis=0)
    final_err = np.concatenate(done_err, axis=0)
    final_mesh = base_mesh.surface.build_panel_mesh(
        final_ch, final_box, order=base_mesh.order, levels=final_lvl
    )
    return PanelRefinementResult(
        mesh=final_mesh,
        theta=final_err,
        limit=limit,
        n_base_panels=n_base,
        n_final_panels=final_mesh.n_panels,
        max_level_reached=int(final_lvl.max()) if len(final_lvl) else 0,
        panel_flag=bool(float(final_err.max()) > 1.0e-8 * max(float(b_max), 1.0e-30))
        if len(final_err)
        else False,
    )
