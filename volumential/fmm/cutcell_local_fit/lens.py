# SPDX-License-Identifier: MIT
"""Fixed two-quadric 3D lens geometry and 100-draw edge target audit suite.

Constructs a rotated two-quadric lens with a smooth curved edge and
evaluates random interior target-point draws comparing foot-relative,
position-based, and height-to-edge-distance ratio evaluation rules.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
from scipy.spatial import KDTree as cKDTree

from volumential.fmm.classical_kernels_native import (
    AdaptiveClassicalFMM,
    classical_direct_eval,
)
from volumential.fmm.cutcell_local_fit.basis import _cached_leggauss
from volumential.fmm.cutcell_local_fit.benchmarks import (
    _DEFAULT_OFFSET_CENTER,
    _DEFAULT_TORUS_ROTATION,
)


class LensDomain3D:
    """Two-quadric rotated 3D lens with a smooth curved edge (Section 9.1).

    In body coordinates :math:`(X, Y, Z)`, the lens is the intersection
    :math:`q_1(X, Y, Z) \\le 0` and :math:`q_2(X, Y, Z) \\le 0` where

    .. math::

       q_1 = 0.55 X^2 + \\frac{1.1}{2.56} Y^2 + Z - 1.1,
       \\qquad
       q_2 = 0.55 X^2 - Z,

    mapped to box coordinates via
    :math:`x = C_0 + 0.55 R_T (X - (0, 0, 0.5))` with
    :math:`C_0 = (0.013, -0.021, 0.034)` and :math:`R_T` rotation by
    ``0.7`` rad about ``(1, 2, 2)/3``.
    """

    def __init__(self) -> None:
        self.c0 = _DEFAULT_OFFSET_CENTER.copy()
        self.rot = _DEFAULT_TORUS_ROTATION.copy()
        self.scale = 0.55
        self.body_shift = np.array([0.0, 0.0, 0.5], dtype=np.float64)
        self.ring_width = 0.22
        self.exact_volume = (1.1 * math.pi * 1.6 / 2.0) * (self.scale**3)

    def body_to_box(self, x_body: np.ndarray) -> np.ndarray:
        """Map body coordinates ``(m, 3)`` to box coordinates in ``[-1, 1]^3``."""
        xb = np.asarray(x_body, dtype=np.float64)
        return self.c0 + self.scale * ((xb - self.body_shift) @ self.rot.T)

    def box_to_body(self, x_box: np.ndarray) -> np.ndarray:
        """Map box coordinates ``(m, 3)`` back to lens body coordinates."""
        x = np.asarray(x_box, dtype=np.float64)
        return ((x - self.c0) @ self.rot) / self.scale + self.body_shift

    def quadrics_body(self, x_body: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Evaluate ``(q1, q2)`` in body coordinates (both negative inside)."""
        xb = np.asarray(x_body, dtype=np.float64)
        x, y, z = xb[..., 0], xb[..., 1], xb[..., 2]
        q1 = 0.55 * x * x + (1.1 / 2.56) * y * y + z - 1.1
        q2 = 0.55 * x * x - z
        return q1, q2

    def contains(self, x_box: np.ndarray) -> np.ndarray:
        """Return boolean mask of box-coordinate points inside the lens."""
        q1, q2 = self.quadrics_body(self.box_to_body(x_box))
        return (q1 <= 0.0) & (q2 <= 0.0)

    def edge_curve_body(self, t: np.ndarray) -> np.ndarray:
        """Evaluate edge curve ``(cos t, 1.6 sin t, 0.55 cos^2 t)`` in body."""
        t_arr = np.asarray(t, dtype=np.float64)
        c, s = np.cos(t_arr), np.sin(t_arr)
        return np.stack([c, 1.6 * s, 0.55 * c * c], axis=-1)

    def edge_curve_box(self, t: np.ndarray) -> np.ndarray:
        """Evaluate edge curve in box coordinates."""
        return self.body_to_box(self.edge_curve_body(t))

    def eval_face_body(
        self, face: int, x_val: np.ndarray, y_val: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray]:
        """Evaluate point and outward unit normal on upper (``0``) or lower (``1``)
        face.
        """
        x = np.asarray(x_val, dtype=np.float64)
        y = np.asarray(y_val, dtype=np.float64)
        if face == 0:
            z = 1.1 - 0.55 * x * x - (1.1 / 2.56) * y * y
            g = np.stack([1.1 * x, (2.2 / 2.56) * y, np.ones_like(x)], axis=-1)
        else:
            z = 0.55 * x * x
            g = np.stack([1.1 * x, np.zeros_like(x), -np.ones_like(x)], axis=-1)
        pts = np.stack([x, y, z], axis=-1)
        nrm = g / np.linalg.norm(g, axis=-1, keepdims=True)
        return pts, nrm

    def eval_face_box(
        self, face: int, x_val: np.ndarray, y_val: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray]:
        """Evaluate face point and outward unit normal in box coordinates."""
        pb, nb = self.eval_face_body(face, x_val, y_val)
        return self.body_to_box(pb), nb @ self.rot.T

    def ring_point_box(
        self, face: int, t: np.ndarray, s: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray]:
        """Evaluate ring point ``(X, Y) = (1 - w s)(cos t, 1.6 sin t)`` and outward
        normal.
        """
        rad = 1.0 - self.ring_width * np.asarray(s, dtype=np.float64)
        t_arr = np.asarray(t, dtype=np.float64)
        return self.eval_face_box(
            face, rad * np.cos(t_arr), rad * 1.6 * np.sin(t_arr)
        )

    def distance_to_edge_box(
        self, x_box: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray]:
        """Return ``(distance, nearest_t)`` from box points to the lens edge."""
        xb = self.box_to_body(np.atleast_2d(x_box))
        t_grid = np.linspace(0.0, 2.0 * math.pi, 256, endpoint=False)
        e_pts = self.edge_curve_body(t_grid)
        d2 = np.sum((xb[:, None, :] - e_pts[None, :, :]) ** 2, axis=2)
        t_cur = t_grid[np.argmin(d2, axis=1)].copy()
        # 6 Newton iterations along the smooth edge curve
        for _ in range(6):
            c, s = np.cos(t_cur), np.sin(t_cur)
            e0 = np.stack([c, 1.6 * s, 0.55 * c * c], axis=1)
            e1 = np.stack([-s, 1.6 * c, -1.1 * c * s], axis=1)
            e2 = np.stack([-c, -1.6 * s, -1.1 * (c * c - s * s)], axis=1)
            diff = e0 - xb
            fp = np.sum(diff * e1, axis=1)
            fpp = np.sum(e1 * e1 + diff * e2, axis=1)
            t_cur -= fp / np.maximum(fpp, 1.0e-12)
        e_fin = self.edge_curve_body(t_cur)
        dist = self.scale * np.linalg.norm(xb - e_fin, axis=1)
        return dist, t_cur % (2.0 * math.pi)

    def build_surface_quadrature(
        self,
        *,
        n_edge_patches: int = 32,
        ring_order_t: int = 14,
        ring_order_s: int = 14,
        cap_order_r: int = 14,
        cap_order_t: int = 14,
    ) -> dict[str, np.ndarray]:
        """Build a closed high-order surface quadrature on upper and lower lens
        faces.

        Splits each face into:

        - ``n_edge_patches`` edge-ring panels covering ``r in [1 - w, 1]`` in
          elliptic polar coordinates ``(X, Y) = r (cos t, 1.6 sin t)``, and
        - smooth interior cap panels covering ``r in [0, 1 - w]``.
        """
        r_split = 1.0 - self.ring_width
        gt, wt = _cached_leggauss(ring_order_t)
        gs, ws = _cached_leggauss(ring_order_s)
        gcr, wcr = _cached_leggauss(cap_order_r)
        gct, wct = _cached_leggauss(cap_order_t)

        # Panel arrays stored per panel so close evaluation can refine individual
        # panels
        pan_face: list[int] = []
        pan_bounds: list[tuple[float, float, float, float]] = []  # (r0, r1, t0, t1)
        pan_kind: list[int] = []  # 0 = cap, 1 = ring
        pan_nodes: list[np.ndarray] = []
        pan_normals: list[np.ndarray] = []
        pan_weights: list[np.ndarray] = []

        t_edges = np.linspace(0.0, 2.0 * math.pi, n_edge_patches + 1)
        for face in (0, 1):
            # Edge ring panels (32 around edge, 2 radial bands for high accuracy)
            r_ring_edges = (r_split, r_split + 0.5 * self.ring_width, 1.0)
            for rb in range(2):
                r0, r1 = r_ring_edges[rb], r_ring_edges[rb + 1]
                for pe in range(n_edge_patches):
                    t0, t1 = float(t_edges[pe]), float(t_edges[pe + 1])
                    pts, nrms, wts = self._eval_polar_panel(
                        face, r0, r1, t0, t1, gs, ws, gt, wt
                    )
                    pan_face.append(face)
                    pan_bounds.append((r0, r1, t0, t1))
                    pan_kind.append(1)
                    pan_nodes.append(pts)
                    pan_normals.append(nrms)
                    pan_weights.append(wts)

            # Interior cap panels (16 azimuthal sectors x 3 radial bands)
            t_cap = np.linspace(0.0, 2.0 * math.pi, 17)
            r_cap = (0.0, 0.28 * r_split / 0.78, 0.56 * r_split / 0.78, r_split)
            for rb in range(3):
                r0, r1 = r_cap[rb], r_cap[rb + 1]
                for pe in range(16):
                    t0, t1 = float(t_cap[pe]), float(t_cap[pe + 1])
                    pts, nrms, wts = self._eval_polar_panel(
                        face, r0, r1, t0, t1, gcr, wcr, gct, wct
                    )
                    pan_face.append(face)
                    pan_bounds.append((r0, r1, t0, t1))
                    pan_kind.append(0)
                    pan_nodes.append(pts)
                    pan_normals.append(nrms)
                    pan_weights.append(wts)

        return {
            "face": np.asarray(pan_face, dtype=np.int64),
            "bounds": np.asarray(pan_bounds, dtype=np.float64),
            "kind": np.asarray(pan_kind, dtype=np.int64),
            "all_nodes": np.concatenate(pan_nodes, axis=0),
            "all_normals": np.concatenate(pan_normals, axis=0),
            "all_weights": np.concatenate(pan_weights, axis=0),
            "panel_ptrs": np.concatenate(
                [[0], np.cumsum([len(p) for p in pan_nodes])]
            ),
        }

    def _eval_polar_panel(
        self,
        face: int,
        r0: float,
        r1: float,
        t0: float,
        t1: float,
        gr: np.ndarray,
        wr: np.ndarray,
        gt: np.ndarray,
        wt: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Evaluate box-coordinate nodes, outward normals, and area weights on a
        polar
        panel.
        """
        hr, ht = 0.5 * (r1 - r0), 0.5 * (t1 - t0)
        r_vals = 0.5 * (r0 + r1) + hr * gr
        t_vals = 0.5 * (t0 + t1) + ht * gt
        rr, tt = np.meshgrid(r_vals, t_vals, indexing="ij")
        w2 = np.outer(hr * wr, ht * wt).ravel()
        rr_f, tt_f = rr.ravel(), tt.ravel()
        xb = rr_f * np.cos(tt_f)
        yb = 1.6 * rr_f * np.sin(tt_f)
        pts_box, nrm_box = self.eval_face_box(face, xb, yb)
        if face == 0:
            dz_dx = -1.1 * xb
            dz_dy = -(2.2 / 2.56) * yb
        else:
            dz_dx = 1.1 * xb
            dz_dy = np.zeros_like(xb)
        # dS_body = 1.6 * r * sqrt(1 + dz_dx^2 + dz_dy^2) dr dt, scaled by scale^2
        d_area = (self.scale**2) * 1.6 * rr_f * np.sqrt(1.0 + dz_dx**2 + dz_dy**2)
        return pts_box, nrm_box, d_area * w2

    def _closest_rt_on_face(
        self,
        face: int,
        xb: np.ndarray,
        r0: float,
        r1: float,
        t0: float,
        t1: float,
    ) -> tuple[float, float]:
        """Return exact closest elliptic-polar ``(r*, t*)`` on *face* clamped to
        panel.
        """
        x, y = float(xb[0]), float(xb[1])
        x0, y0, z0 = x, y, float(xb[2])
        for _ in range(8):
            if face == 0:
                z = 1.1 - 0.55 * x * x - (1.1 / 2.56) * y * y
                zx = -1.1 * x
                zy = -(2.2 / 2.56) * y
                zxx = -1.1
                zyy = -(2.2 / 2.56)
            else:
                z = 0.55 * x * x
                zx = 1.1 * x
                zy = 0.0
                zxx = 1.1
                zyy = 0.0
            dz = z - z0
            gx = (x - x0) + dz * zx
            gy = (y - y0) + dz * zy
            hxx = 1.0 + zx * zx + dz * zxx
            hxy = zx * zy
            hyy = 1.0 + zy * zy + dz * zyy
            det = hxx * hyy - hxy * hxy
            if det <= 1.0e-12:
                hxx = 1.0 + zx * zx
                hyy = 1.0 + zy * zy
                det = hxx * hyy - hxy * hxy
            dx = (hyy * gx - hxy * gy) / det
            dy = (hxx * gy - hxy * gx) / det
            x -= dx
            y -= dy
            if dx * dx + dy * dy < 1.0e-28:
                break
        r_val = math.hypot(x, y / 1.6)
        t_val = math.atan2(y / 1.6, x) % (2.0 * math.pi)
        t_mid = 0.5 * (t0 + t1)
        while t_val - t_mid > math.pi:
            t_val -= 2.0 * math.pi
        while t_val - t_mid < -math.pi:
            t_val += 2.0 * math.pi
        return min(max(r_val, r0), r1), min(max(t_val, t0), t1)

    def _eval_panel_sinh_duffy_d1(
        self,
        face: int,
        r0: float,
        r1: float,
        t0: float,
        t1: float,
        x_box: np.ndarray,
        *,
        duffy_order: int = 20,
    ) -> float:
        """Integrate ``D[1]`` over one polar panel via composite 1D-sinh split
        quadrature.
        """
        xb = self.box_to_body(x_box[None, :])[0]
        r_s, t_s = self._closest_rt_on_face(face, xb, r0, r1, t0, t1)

        ct, st = math.cos(t_s), math.sin(t_s)
        xs_b, ys_b = r_s * ct, 1.6 * r_s * st
        p_foot, _ = self.eval_face_box(
            face, np.array([xs_b]), np.array([ys_b])
        )
        h_dist = float(np.linalg.norm(x_box - p_foot[0]))
        dx_dr, dy_dr = ct, 1.6 * st
        dx_dt, dy_dt = -r_s * st, 1.6 * r_s * ct
        if face == 0:
            dz_dx = -1.1 * xs_b
            dz_dy = -(2.2 / 2.56) * ys_b
        else:
            dz_dx = 1.1 * xs_b
            dz_dy = 0.0
        dz_dr = dz_dx * dx_dr + dz_dy * dy_dr
        dz_dt = dz_dx * dx_dt + dz_dy * dy_dt
        norm_dr = self.scale * math.hypot(dx_dr, dy_dr, dz_dr)
        norm_dt = self.scale * math.hypot(dx_dt, dy_dt, dz_dt)
        h_r = max(h_dist / max(norm_dr, 1.0e-12), 1.0e-13)
        h_t = max(h_dist / max(norm_dt, 1.0e-12), 1.0e-13)
        n_q = int(duffy_order)
        g_d, w_d = _cached_leggauss(n_q)
        t_01 = 0.5 * (g_d + 1.0)
        wt_01 = 0.5 * w_d

        def _sinh_1d(
            a: float, b: float, c: float, sc: float
        ) -> tuple[np.ndarray, np.ndarray]:
            xs: list[np.ndarray] = []
            ws: list[np.ndarray] = []
            for sign, span in ((-1.0, c - a), (1.0, b - c)):
                if span <= 1.0e-15:
                    continue
                um = math.asinh(span / sc)
                n_sub = max(1, math.ceil(um / 2.5))
                du = um / float(n_sub)
                u_starts = np.arange(n_sub, dtype=np.float64) * du
                u = (u_starts[:, None] + du * t_01[None, :]).ravel()
                wu = np.tile(du * wt_01, n_sub)
                xs.append(c + sign * sc * np.sinh(u))
                ws.append(sc * np.cosh(u) * wu)
            if not xs:
                return np.zeros(0, dtype=np.float64), np.zeros(0, dtype=np.float64)
            return np.concatenate(xs), np.concatenate(ws)

        rv, rw = _sinh_1d(r0, r1, r_s, h_r)
        tv, tw = _sinh_1d(t0, t1, t_s, h_t)
        if len(rv) == 0 or len(tv) == 0:
            return 0.0
        rr, tt = np.meshgrid(rv, tv, indexing="ij")
        w2 = np.outer(rw, tw).ravel()
        r_all = rr.ravel()
        t_all = tt.ravel()
        xb_q = r_all * np.cos(t_all)
        yb_q = 1.6 * r_all * np.sin(t_all)
        pts_b, nrm_b = self.eval_face_box(face, xb_q, yb_q)
        if face == 0:
            dz_dx = -1.1 * xb_q
            dz_dy = -(2.2 / 2.56) * yb_q
        else:
            dz_dx = 1.1 * xb_q
            dz_dy = np.zeros_like(xb_q)
        d_area = (self.scale**2) * 1.6 * r_all * np.sqrt(1.0 + dz_dx**2 + dz_dy**2)
        diff = x_box[None, :] - pts_b
        dist = np.linalg.norm(diff, axis=1)
        k_val = np.sum(diff * nrm_b, axis=1) / (
            4.0 * math.pi * (np.maximum(dist, 1.0e-300) ** 3)
        )
        return float(np.sum(k_val * d_area * w2))

    def _get_panel_tree_cache(
        self, sq: dict[str, np.ndarray]
    ) -> tuple[np.ndarray, np.ndarray, cKDTree]:
        """Compute panel centers, bounding radii, and spatial tree."""
        all_p = sq["all_nodes"]
        ptrs = sq["panel_ptrs"]
        n_pan = len(sq["face"])
        ctrs = np.array(
            [all_p[ptrs[e] : ptrs[e + 1]].mean(axis=0) for e in range(n_pan)],
            dtype=np.float64,
        )
        rads = np.array(
            [
                float(
                    np.max(
                        np.linalg.norm(
                            all_p[ptrs[e] : ptrs[e + 1]] - ctrs[e][None, :], axis=1
                        )
                    )
                )
                for e in range(n_pan)
            ],
            dtype=np.float64,
        )
        return ctrs, rads, cKDTree(ctrs)

    def eval_d1_pair(
        self,
        targets: np.ndarray,
        target_faces: np.ndarray,
        target_heights: np.ndarray,
        target_edge_distances: np.ndarray,
        surf_quad: dict[str, np.ndarray] | None = None,
        ratio_threshold: float = 0.5,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Compute ``(d1_by_position, d1_foot_relative)`` in one shared pass."""
        tgt = np.atleast_2d(np.asarray(targets, dtype=np.float64))
        if len(tgt) == 0:
            z = np.zeros(0, dtype=np.float64)
            return z, z.copy()
        sq = self.build_surface_quadrature() if surf_quad is None else surf_quad
        all_p = sq["all_nodes"]
        all_n = sq["all_normals"]
        all_w = sq["all_weights"]
        ptrs = sq["panel_ptrs"]
        bounds = sq["bounds"]
        faces = sq["face"]
        _, pan_rads, pan_tree = self._get_panel_tree_cache(sq)
        max_rad = float(np.max(pan_rads))

        dip_one = (all_n * all_w[:, None]).T
        if len(all_p) * len(tgt) <= 1_500_000:
            base = classical_direct_eval(
                all_p.T,
                targets=tgt.T,
                dipoles=dip_one,
                kernel="laplace",
                normalization="green",
                pg=1,
            )[0]
        else:
            fmm = AdaptiveClassicalFMM(
                all_p.T, tgt.T, kernel="laplace", tol=1.0e-12, normalization="green"
            )
            base = fmm.evaluate(dipoles=dip_one, pg=1).pot

        vals_pos = base.copy()
        vals_fr = base.copy()
        near_lists = pan_tree.query_ball_point(tgt, 3.6 * max_rad)
        g24, w24 = _cached_leggauss(24)
        for i, cand in enumerate(near_lists):
            x_i = tgt[i]
            own_f = int(target_faces[i])
            skip_opp = float(target_heights[i]) > ratio_threshold * float(
                target_edge_distances[i]
            )
            for e in cand:
                p_slice = slice(int(ptrs[e]), int(ptrs[e + 1]))
                pe_pts = all_p[p_slice]
                diff = x_i[None, :] - pe_pts
                dist = np.linalg.norm(diff, axis=1)
                d_min = float(np.min(dist))
                rad_e = float(pan_rads[e])
                if d_min > 2.2 * rad_e:
                    continue
                naive = float(
                    np.sum(
                        (
                            np.sum(diff * all_n[p_slice], axis=1)
                            / (4.0 * math.pi * (np.maximum(dist, 1.0e-300) ** 3))
                        )
                        * all_w[p_slice]
                    )
                )
                r0, r1, t0, t1 = bounds[e]
                if d_min > 1.1 * rad_e:
                    pts_u, nrm_u, wts_u = self._eval_polar_panel(
                        int(faces[e]),
                        float(r0),
                        float(r1),
                        float(t0),
                        float(t1),
                        g24,
                        w24,
                        g24,
                        w24,
                    )
                    df_u = x_i[None, :] - pts_u
                    ds_u = np.linalg.norm(df_u, axis=1)
                    exact_e = float(
                        np.sum(
                            (
                                np.sum(df_u * nrm_u, axis=1)
                                / (4.0 * math.pi * (np.maximum(ds_u, 1.0e-300) ** 3))
                            )
                            * wts_u
                        )
                    )
                else:
                    exact_e = self._eval_panel_sinh_duffy_d1(
                        int(faces[e]),
                        float(r0),
                        float(r1),
                        float(t0),
                        float(t1),
                        x_i,
                        duffy_order=20,
                    )
                delta = exact_e - naive
                vals_pos[i] += delta
                if not (skip_opp and int(faces[e]) != own_f):
                    vals_fr[i] += delta
        return vals_pos, vals_fr

    def eval_d1_by_position(
        self,
        targets: np.ndarray,
        surf_quad: dict[str, np.ndarray] | None = None,
    ) -> np.ndarray:
        """Evaluate ``D[1](x)`` (exact ``-1`` inside) using true 3D position with
        Sinh-Duffy near panels.
        """
        tgt = np.atleast_2d(np.asarray(targets, dtype=np.float64))
        if len(tgt) == 0:
            return np.zeros(0, dtype=np.float64)
        sq = self.build_surface_quadrature() if surf_quad is None else surf_quad
        all_p = sq["all_nodes"]
        all_n = sq["all_normals"]
        all_w = sq["all_weights"]
        ptrs = sq["panel_ptrs"]
        bounds = sq["bounds"]
        faces = sq["face"]
        _, pan_rads, pan_tree = self._get_panel_tree_cache(sq)
        max_rad = float(np.max(pan_rads))

        dip_one = (all_n * all_w[:, None]).T
        if len(all_p) * len(tgt) <= 1_500_000:
            vals = classical_direct_eval(
                all_p.T,
                targets=tgt.T,
                dipoles=dip_one,
                kernel="laplace",
                normalization="green",
                pg=1,
            )[0]
        else:
            fmm = AdaptiveClassicalFMM(
                all_p.T, tgt.T, kernel="laplace", tol=1.0e-12, normalization="green"
            )
            vals = fmm.evaluate(dipoles=dip_one, pg=1).pot

        near_lists = pan_tree.query_ball_point(tgt, 3.6 * max_rad)
        g24, w24 = _cached_leggauss(24)
        for i, cand in enumerate(near_lists):
            x_i = tgt[i]
            for e in cand:
                p_slice = slice(int(ptrs[e]), int(ptrs[e + 1]))
                pe_pts = all_p[p_slice]
                diff = x_i[None, :] - pe_pts
                dist = np.linalg.norm(diff, axis=1)
                d_min = float(np.min(dist))
                rad_e = float(pan_rads[e])
                if d_min > 2.5 * rad_e:
                    continue
                naive = float(
                    np.sum(
                        (
                            np.sum(diff * all_n[p_slice], axis=1)
                            / (4.0 * math.pi * (np.maximum(dist, 1.0e-300) ** 3))
                        )
                        * all_w[p_slice]
                    )
                )
                r0, r1, t0, t1 = bounds[e]
                if d_min > 1.1 * rad_e:
                    pts_u, nrm_u, wts_u = self._eval_polar_panel(
                        int(faces[e]),
                        float(r0),
                        float(r1),
                        float(t0),
                        float(t1),
                        g24,
                        w24,
                        g24,
                        w24,
                    )
                    df_u = x_i[None, :] - pts_u
                    ds_u = np.linalg.norm(df_u, axis=1)
                    exact_e = float(
                        np.sum(
                            (
                                np.sum(df_u * nrm_u, axis=1)
                                / (4.0 * math.pi * (np.maximum(ds_u, 1.0e-300) ** 3))
                            )
                            * wts_u
                        )
                    )
                else:
                    exact_e = self._eval_panel_sinh_duffy_d1(
                        int(faces[e]),
                        float(r0),
                        float(r1),
                        float(t0),
                        float(t1),
                        x_i,
                        duffy_order=20,
                    )
                vals[i] += exact_e - naive
        return vals

    def eval_d1_foot_relative(
        self,
        targets: np.ndarray,
        target_faces: np.ndarray,
        target_foot_params: np.ndarray,
        target_heights: np.ndarray,
        surf_quad: dict[str, np.ndarray] | None = None,
        target_edge_distances: np.ndarray | None = None,
    ) -> np.ndarray:
        """Evaluate ``D[1](x)`` using the Section 9.5 foot-relative opposite-face
        rule.
        """
        tgt = np.atleast_2d(np.asarray(targets, dtype=np.float64))
        if len(tgt) == 0:
            return np.zeros(0, dtype=np.float64)
        sq = self.build_surface_quadrature() if surf_quad is None else surf_quad
        all_p = sq["all_nodes"]
        all_n = sq["all_normals"]
        all_w = sq["all_weights"]
        ptrs = sq["panel_ptrs"]
        bounds = sq["bounds"]
        faces = sq["face"]
        _, pan_rads, pan_tree = self._get_panel_tree_cache(sq)
        max_rad = float(np.max(pan_rads))

        if target_edge_distances is None:
            r_f = target_foot_params[:, 0]
            t_f = target_foot_params[:, 1]
            # Vectorized distance to edge for all feet
            foot_pts = np.empty((len(tgt), 3), dtype=np.float64)
            for f_id in (0, 1):
                m_f = target_faces == f_id
                if m_f.any():
                    fp, _ = self.eval_face_box(
                        f_id,
                        r_f[m_f] * np.cos(t_f[m_f]),
                        1.6 * r_f[m_f] * np.sin(t_f[m_f]),
                    )
                    foot_pts[m_f] = fp
            edists = self.distance_to_edge_box(foot_pts)[0]
        else:
            edists = np.asarray(target_edge_distances, dtype=np.float64)

        dip_one = (all_n * all_w[:, None]).T
        if len(all_p) * len(tgt) <= 1_500_000:
            vals = classical_direct_eval(
                all_p.T,
                targets=tgt.T,
                dipoles=dip_one,
                kernel="laplace",
                normalization="green",
                pg=1,
            )[0]
        else:
            fmm = AdaptiveClassicalFMM(
                all_p.T, tgt.T, kernel="laplace", tol=1.0e-12, normalization="green"
            )
            vals = fmm.evaluate(dipoles=dip_one, pg=1).pot

        near_lists = pan_tree.query_ball_point(tgt, 3.6 * max_rad)
        g24, w24 = _cached_leggauss(24)
        for i, cand in enumerate(near_lists):
            x_i = tgt[i]
            own_f = int(target_faces[i])
            d_edge_foot = float(edists[i])
            h_i = float(target_heights[i])
            for e in cand:
                p_slice = slice(int(ptrs[e]), int(ptrs[e + 1]))
                pe_pts = all_p[p_slice]
                diff = x_i[None, :] - pe_pts
                dist = np.linalg.norm(diff, axis=1)
                d_min = float(np.min(dist))
                rad_e = float(pan_rads[e])
                if d_min > 2.5 * rad_e:
                    continue
                if int(faces[e]) != own_f and h_i > 0.5 * d_edge_foot:
                    continue
                naive = float(
                    np.sum(
                        (
                            np.sum(diff * all_n[p_slice], axis=1)
                            / (4.0 * math.pi * (np.maximum(dist, 1.0e-300) ** 3))
                        )
                        * all_w[p_slice]
                    )
                )
                r0, r1, t0, t1 = bounds[e]
                if d_min > 1.1 * rad_e:
                    pts_u, nrm_u, wts_u = self._eval_polar_panel(
                        int(faces[e]),
                        float(r0),
                        float(r1),
                        float(t0),
                        float(t1),
                        g24,
                        w24,
                        g24,
                        w24,
                    )
                    df_u = x_i[None, :] - pts_u
                    ds_u = np.linalg.norm(df_u, axis=1)
                    exact_e = float(
                        np.sum(
                            (
                                np.sum(df_u * nrm_u, axis=1)
                                / (4.0 * math.pi * (np.maximum(ds_u, 1.0e-300) ** 3))
                            )
                            * wts_u
                        )
                    )
                else:
                    exact_e = self._eval_panel_sinh_duffy_d1(
                        int(faces[e]),
                        float(r0),
                        float(r1),
                        float(t0),
                        float(t1),
                        x_i,
                        duffy_order=20,
                    )
                vals[i] += exact_e - naive
        return vals


@dataclass(frozen=True)
class LensTargetSet:
    """One random draw of interior and near-edge targets on the fixed lens (Section
    9.4).
    """

    seed: int
    ring_targets: (
        np.ndarray
    )  # (n_ring, 3) wall targets whose feet lie in the edge ring
    ring_faces: np.ndarray  # (n_ring,) 0 = upper, 1 = lower
    ring_foot_params: np.ndarray  # (n_ring, 2) (r_foot, t_foot)
    ring_heights: np.ndarray  # (n_ring,) depth along inward normal
    ring_edge_distances: np.ndarray  # (n_ring,) foot distance to edge
    smooth_wall_targets: np.ndarray  # (n_smooth, 3)
    wedge_targets: np.ndarray  # (n_wedge, 3) within 0.3 h of edge
    interior_targets: np.ndarray  # (n_int, 3) interior grid nodes


def draw_lens_target_set(
    lens: LensDomain3D,
    h: float = 1.0 / 16.0,
    seed: int = 1000,
    *,
    n_ring_feet: int = 130,
    n_smooth_feet: int = 270,
    n_wedge: int = 300,
    n_interior: int = 400,
) -> LensTargetSet:
    """Draw one random target set on the fixed :class:`LensDomain3D` (Section 9.4).

    The lens body stays fixed; only the target points vary with *seed*.
    Generates wall targets at depths ``[1e-10, 1e-8, 1e-6, 1e-4, 1e-2, 0.1, 0.3] *
    h``
    from random ring feet (``w = 0.22``) and smooth-cap feet, retaining only
    feet for which all seven depths remain inside the lens.
    """
    rng = np.random.default_rng(int(seed))
    depths = np.array(
        [1.0e-10, 1.0e-8, 1.0e-6, 1.0e-4, 1.0e-2, 0.1, 0.3], dtype=np.float64
    ) * float(h)

    # Ring feet: (X, Y) = (1 - w s)(cos t, 1.6 sin t), s ~ U(1e-3, 1), t ~ U(0, 2pi)
    ring_pts: list[np.ndarray] = []
    ring_faces: list[int] = []
    ring_params: list[tuple[float, float]] = []
    ring_heights: list[float] = []
    ring_edists: list[float] = []

    collected = 0
    while collected < n_ring_feet:
        batch = max(128, (n_ring_feet - collected) * 2)
        f_draw = rng.integers(0, 2, size=batch)
        t_draw = rng.uniform(0.0, 2.0 * math.pi, size=batch)
        s_draw = rng.uniform(1.0e-3, 1.0, size=batch)
        r_draw = 1.0 - lens.ring_width * s_draw
        feet = np.empty((batch, 3), dtype=np.float64)
        nrms = np.empty((batch, 3), dtype=np.float64)
        for f_id in (0, 1):
            m_f = f_draw == f_id
            if m_f.any():
                fp, fn = lens.eval_face_box(
                    f_id,
                    r_draw[m_f] * np.cos(t_draw[m_f]),
                    1.6 * r_draw[m_f] * np.sin(t_draw[m_f]),
                )
                feet[m_f], nrms[m_f] = fp, fn
        # Check all 7 depths vectorized
        pts_all = feet[:, None, :] - depths[None, :, None] * nrms[:, None, :]
        ok_all = (
            lens.contains(pts_all.reshape(-1, 3))
            .reshape(batch, len(depths))
            .all(axis=1)
        )
        keep_ids = np.flatnonzero(ok_all)[: n_ring_feet - collected]
        if len(keep_ids) > 0:
            ed_batch = lens.distance_to_edge_box(feet[keep_ids])[0]
            for loc_i, k in enumerate(keep_ids):
                ring_pts.append(pts_all[k])
                ring_faces.extend([int(f_draw[k])] * len(depths))
                ring_params.extend(
                    [(float(r_draw[k]), float(t_draw[k]))] * len(depths)
                )
                ring_heights.extend(depths.tolist())
                ring_edists.extend([float(ed_batch[loc_i])] * len(depths))
            collected += len(keep_ids)

    # Smooth-cap feet (vectorized)
    smooth_pts: list[np.ndarray] = []
    r_cap_max = 1.0 - lens.ring_width
    s_coll = 0
    while s_coll < n_smooth_feet:
        batch = max(128, (n_smooth_feet - s_coll) * 2)
        f_draw = rng.integers(0, 2, size=batch)
        t_draw = rng.uniform(0.0, 2.0 * math.pi, size=batch)
        r_draw = r_cap_max * np.sqrt(rng.uniform(0.0, 1.0, size=batch))
        feet = np.empty((batch, 3), dtype=np.float64)
        nrms = np.empty((batch, 3), dtype=np.float64)
        for f_id in (0, 1):
            m_f = f_draw == f_id
            if m_f.any():
                fp, fn = lens.eval_face_box(
                    f_id,
                    r_draw[m_f] * np.cos(t_draw[m_f]),
                    1.6 * r_draw[m_f] * np.sin(t_draw[m_f]),
                )
                feet[m_f], nrms[m_f] = fp, fn
        pts_all = feet[:, None, :] - depths[None, :, None] * nrms[:, None, :]
        ok_all = (
            lens.contains(pts_all.reshape(-1, 3))
            .reshape(batch, len(depths))
            .all(axis=1)
        )
        keep_ids = np.flatnonzero(ok_all)[: n_smooth_feet - s_coll]
        if len(keep_ids) > 0:
            smooth_pts.append(pts_all[keep_ids].reshape(-1, 3))
            s_coll += len(keep_ids)

    # Wedge points within 0.3 h of the edge
    wedge_list: list[np.ndarray] = []
    while len(wedge_list) < n_wedge:
        t_w = rng.uniform(0.0, 2.0 * math.pi, size=n_wedge)
        u_w = rng.uniform(0.0, 1.0, size=n_wedge)
        dist_w = 0.3 * float(h) * (10.0 ** (-5.5 * u_w))
        ang_frac = rng.uniform(0.03, 0.97, size=n_wedge)
        e_pts = lens.edge_curve_box(t_w)
        # Inward bisector directions from upper and lower inward normals at edge
        _, n0 = lens.eval_face_box(0, np.cos(t_w), 1.6 * np.sin(t_w))
        _, n1 = lens.eval_face_box(1, np.cos(t_w), 1.6 * np.sin(t_w))
        # Tangential inward directions on upper & lower faces
        c_t, s_t = np.cos(t_w), np.sin(t_w)
        et_body = np.stack([-s_t, 1.6 * c_t, -1.1 * c_t * s_t], axis=1)
        et_box = et_body @ lens.rot.T
        et_box /= np.linalg.norm(et_box, axis=1, keepdims=True)
        in0 = np.cross(n0, et_box)
        in1 = np.cross(et_box, n1)
        # Ensure inward orientation toward lens center
        ctr_dir = lens.body_to_box(np.array([[0.0, 0.0, 0.55]])) - e_pts
        in0 = np.where((np.sum(in0 * ctr_dir, axis=1) >= 0.0)[:, None], in0, -in0)
        in1 = np.where((np.sum(in1 * ctr_dir, axis=1) >= 0.0)[:, None], in1, -in1)
        in0 /= np.linalg.norm(in0, axis=1, keepdims=True)
        in1 /= np.linalg.norm(in1, axis=1, keepdims=True)
        dir_w = (1.0 - ang_frac)[:, None] * in0 + ang_frac[:, None] * in1
        dir_w /= np.linalg.norm(dir_w, axis=1, keepdims=True)
        cand_w = e_pts + dist_w[:, None] * dir_w
        ok_w = lens.contains(cand_w)
        for pt in cand_w[ok_w]:
            if len(wedge_list) < n_wedge:
                wedge_list.append(pt)

    # Interior random points inside the lens
    int_list: list[np.ndarray] = []
    while len(int_list) < n_interior:
        cand_i = rng.uniform(-0.9, 0.9, size=(n_interior * 3, 3))
        ok_i = lens.contains(cand_i)
        for pt in cand_i[ok_i]:
            if len(int_list) < n_interior:
                int_list.append(pt)

    return LensTargetSet(
        seed=int(seed),
        ring_targets=(
            np.concatenate(ring_pts, axis=0)
            if ring_pts
            else np.zeros((0, 3), dtype=np.float64)
        ),
        ring_faces=np.asarray(ring_faces, dtype=np.int64),
        ring_foot_params=(
            np.asarray(ring_params, dtype=np.float64).reshape(-1, 2)
            if ring_params
            else np.zeros((0, 2), dtype=np.float64)
        ),
        ring_heights=np.asarray(ring_heights, dtype=np.float64),
        ring_edge_distances=np.asarray(ring_edists, dtype=np.float64),
        smooth_wall_targets=(
            np.concatenate(smooth_pts, axis=0)
            if smooth_pts
            else np.zeros((0, 3), dtype=np.float64)
        ),
        wedge_targets=(
            np.asarray(wedge_list, dtype=np.float64).reshape(-1, 3)
            if wedge_list
            else np.zeros((0, 3), dtype=np.float64)
        ),
        interior_targets=(
            np.asarray(int_list, dtype=np.float64).reshape(-1, 3)
            if int_list
            else np.zeros((0, 3), dtype=np.float64)
        ),
    )


@dataclass(frozen=True)
class LensDrawAuditResult:
    """Summary of the 100-draw fixed-lens edge target suite (Section 9.5)."""

    n_draws: int
    n_high_targets_total: int
    n_low_targets_total: int
    n_bad_draws_foot_relative: int
    n_bad_points_foot_relative: int
    max_defect_foot_relative: float
    n_bad_draws_by_position: int
    max_defect_by_position: float
    n_bad_draws_ratio_cure: int
    max_defect_ratio_cure: float
    bad_seeds_foot_relative: tuple[int, ...]


def run_fixed_lens_target_draw_suite(
    lens: LensDomain3D | None = None,
    *,
    seeds: Sequence[int] = tuple(range(1000, 1100)),
    h: float = 1.0 / 16.0,
    n_ring_feet: int = 130,
    defect_threshold: float = 1.0e-9,
    ratio_threshold: float = 0.5,
) -> LensDrawAuditResult:
    """Run random target-point draws on the fixed lens and audit ``D[1] = -1``
    (Section 9.5).

    Contrasts:

    1. Foot-relative edge evaluation (fails on targets with
       ``height > 0.5 * dist_to_edge``),
    2. Position-based evaluation (always accurate), and
    3. The ratio-switch cure (switch to position-based evaluation whenever
       ``height > ratio_threshold * dist_to_edge``).
    """
    dom = LensDomain3D() if lens is None else lens
    sq = dom.build_surface_quadrature()

    n_high = 0
    n_low = 0
    bad_draws_fr = 0
    bad_pts_fr = 0
    max_def_fr = 0.0
    bad_draws_pos = 0
    max_def_pos = 0.0
    bad_draws_cure = 0
    max_def_cure = 0.0
    bad_seeds_fr: list[int] = []

    # Batch all draws together so FMM runs once across all 100 draws
    draw_pts: list[np.ndarray] = []
    draw_faces: list[np.ndarray] = []
    draw_fparams: list[np.ndarray] = []
    draw_heights: list[np.ndarray] = []
    draw_edists: list[np.ndarray] = []
    draw_slices: list[tuple[int, int, int]] = []
    offset = 0

    for seed in seeds:
        tset = draw_lens_target_set(
            dom,
            h=h,
            seed=int(seed),
            n_ring_feet=n_ring_feet,
            n_smooth_feet=0,
            n_wedge=0,
            n_interior=0,
        )
        high_mask = tset.ring_heights > ratio_threshold * tset.ring_edge_distances
        n_high += int(np.sum(high_mask))
        n_low += int(np.sum(~high_mask))

        # Audit all high-ratio targets plus a sample of deepest (0.3 h) low-ratio
        # ring targets
        deep_mask = tset.ring_heights >= 0.29 * h
        audit_mask = high_mask | deep_mask
        cnt = int(np.sum(audit_mask))
        draw_slices.append((int(seed), offset, offset + cnt))
        if cnt > 0:
            draw_pts.append(tset.ring_targets[audit_mask])
            draw_faces.append(tset.ring_faces[audit_mask])
            draw_fparams.append(tset.ring_foot_params[audit_mask])
            draw_heights.append(tset.ring_heights[audit_mask])
            draw_edists.append(tset.ring_edge_distances[audit_mask])
            offset += cnt

    if offset > 0:
        all_pts = np.concatenate(draw_pts, axis=0)
        all_faces = np.concatenate(draw_faces, axis=0)
        all_heights = np.concatenate(draw_heights, axis=0)
        all_edists = np.concatenate(draw_edists, axis=0)

        d1_pos_all, d1_fr_all = dom.eval_d1_pair(
            all_pts,
            all_faces,
            all_heights,
            all_edists,
            surf_quad=sq,
            ratio_threshold=ratio_threshold,
        )
        use_pos_all = all_heights > ratio_threshold * all_edists
        d1_cure_all = np.where(use_pos_all, d1_pos_all, d1_fr_all)

        for seed_i, s0, s1 in draw_slices:
            if s1 <= s0:
                continue
            def_fr = np.abs(d1_fr_all[s0:s1] + 1.0)
            def_pos = np.abs(d1_pos_all[s0:s1] + 1.0)
            def_cure = np.abs(d1_cure_all[s0:s1] + 1.0)
            max_def_fr = max(max_def_fr, float(np.max(def_fr)))
            max_def_pos = max(max_def_pos, float(np.max(def_pos)))
            max_def_cure = max(max_def_cure, float(np.max(def_cure)))
            bad_cnt = int(np.sum(def_fr > defect_threshold))
            if bad_cnt > 0:
                bad_draws_fr += 1
                bad_pts_fr += bad_cnt
                bad_seeds_fr.append(seed_i)
            if float(np.max(def_pos)) > defect_threshold:
                bad_draws_pos += 1
            if float(np.max(def_cure)) > defect_threshold:
                bad_draws_cure += 1

    return LensDrawAuditResult(
        n_draws=len(seeds),
        n_high_targets_total=n_high,
        n_low_targets_total=n_low,
        n_bad_draws_foot_relative=bad_draws_fr,
        n_bad_points_foot_relative=bad_pts_fr,
        max_defect_foot_relative=max_def_fr,
        n_bad_draws_by_position=bad_draws_pos,
        max_defect_by_position=max_def_pos,
        n_bad_draws_ratio_cure=bad_draws_cure,
        max_defect_ratio_cure=max_def_cure,
        bad_seeds_foot_relative=tuple(bad_seeds_fr),
    )
