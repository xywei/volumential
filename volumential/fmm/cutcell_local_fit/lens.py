# SPDX-License-Identifier: MIT
"""Fixed two-quadric 3D lens geometry and 100-draw edge target audit suite."""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
from scipy.spatial import KDTree as cKDTree

from volumential.fmm._cutcell_core.basis import _cached_leggauss
from volumential.fmm._cutcell_core.greens import (
    eval_global_point_or_dipole,
    eval_sl_dl_kernels,
)
from volumential.fmm._cutcell_core.sinh_duffy import _sinh_1d_split
from volumential.fmm.cutcell_local_fit.benchmarks import (
    _DEFAULT_OFFSET_CENTER,
    _DEFAULT_TORUS_ROTATION,
)


class LensDomain3D:
    """Two-quadric rotated 3D lens with a smooth curved edge (Section 9.1)."""

    def __init__(self) -> None:
        self.c0 = _DEFAULT_OFFSET_CENTER.copy()
        self.rot = _DEFAULT_TORUS_ROTATION.copy()
        self.scale = 0.55
        self.body_shift = np.array([0.0, 0.0, 0.5], dtype=np.float64)
        self.ring_width = 0.22
        self.exact_volume = (1.1 * math.pi * 1.6 / 2.0) * (self.scale**3)

    def body_to_box(self, x_body: np.ndarray) -> np.ndarray:
        """Map body coordinates ``(m, 3)`` to box coordinates in ``[-1, 1]^3``."""
        return self.c0 + self.scale * ((np.asarray(
            x_body, dtype=np.float64
        ) - self.body_shift) @ self.rot.T)

    def box_to_body(self, x_box: np.ndarray) -> np.ndarray:
        """Map box coordinates ``(m, 3)`` back to lens body coordinates."""
        return ((np.asarray(
            x_box, dtype=np.float64
        ) - self.c0) @ self.rot) / self.scale + self.body_shift

    def quadrics_body(self, x_body: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Evaluate ``(q1, q2)`` in body coordinates (both negative inside)."""
        xb = np.asarray(x_body, dtype=np.float64)
        x, y, z = xb[..., 0], xb[..., 1], xb[..., 2]
        return 0.55 * x * x + (1.1 / 2.56) * y * y + z - 1.1, 0.55 * x * x - z

    def contains(self, x_box: np.ndarray) -> np.ndarray:
        """Return boolean mask of box-coordinate points inside the lens."""
        q1, q2 = self.quadrics_body(self.box_to_body(x_box))
        return (q1 <= 0.0) & (q2 <= 0.0)

    def edge_curve_body(self, t: np.ndarray) -> np.ndarray:
        """Evaluate edge curve ``(cos t, 1.6 sin t, 0.55 cos^2 t)`` in body."""
        c, s = np.cos(np.asarray(
            t, dtype=np.float64
        )), np.sin(np.asarray(t, dtype=np.float64))
        return np.stack([c, 1.6 * s, 0.55 * c * c], axis=-1)

    def edge_curve_box(self, t: np.ndarray) -> np.ndarray:
        """Evaluate edge curve in box coordinates."""
        return self.body_to_box(self.edge_curve_body(t))

    def _face_slopes(
        self, face: int, x: np.ndarray, y: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray]:
        return (-1.1 if face == 0 else 1.1) * x, (
            -(2.2 / 2.56) * y if face == 0 else np.zeros_like(x)
        )

    def eval_face_body(
        self, face: int, x_val: np.ndarray, y_val: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray]:
        """Evaluate point and outward unit normal on upper (``0``) or lower (``1``)
        face."""
        x, y = np.asarray(
            x_val, dtype=np.float64
        ), np.asarray(y_val, dtype=np.float64)
        dz_x, dz_y = self._face_slopes(face, x, y)
        z = (
            1.1 - 0.55 * x * x - (1.1 / 2.56) * y * y
        ) if face == 0 else (0.55 * x * x)
        sgn = 1.0 if face == 0 else -1.0
        g = np.stack([-sgn * dz_x, -sgn * dz_y, np.full_like(x, sgn)], axis=-1)
        return np.stack([x, y, z], axis=-1), g / np.linalg.norm(
            g, axis=-1, keepdims=True
        )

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
        normal."""
        rad, ta = 1.0 - self.ring_width * np.asarray(
            s, dtype=np.float64
        ), np.asarray(t, dtype=np.float64)
        return self.eval_face_box(face, rad * np.cos(ta), rad * 1.6 * np.sin(ta))

    def distance_to_edge_box(
        self, x_box: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray]:
        """Return ``(distance, nearest_t)`` from box points to the lens edge."""
        xb = self.box_to_body(np.atleast_2d(x_box))
        t_grid = np.linspace(0.0, 2.0 * math.pi, 256, endpoint=False)
        t_cur = t_grid[np.argmin(
            np.sum(
                (xb[:, None, :] - self.edge_curve_body(t_grid)[None, :, :]) ** 2,
                axis=2
            ),
            axis=1
        )].copy()
        for _ in range(6):
            c, s = np.cos(t_cur), np.sin(t_cur)
            e0 = np.stack([c, 1.6 * s, 0.55 * c * c], axis=1)
            e1 = np.stack([-s, 1.6 * c, -1.1 * c * s], axis=1)
            e2 = np.stack([-c, -1.6 * s, -1.1 * (c * c - s * s)], axis=1)
            diff = e0 - xb
            t_cur -= np.sum(diff * e1, axis=1) / np.maximum(
                np.sum(e1 * e1 + diff * e2, axis=1), 1.0e-12
            )
        return self.scale * np.linalg.norm(
            xb - self.edge_curve_body(t_cur), axis=1
        ), t_cur % (2.0 * math.pi)

    def _eval_polar_nodes(
        self, face: int, r_all: np.ndarray, t_all: np.ndarray, w_rt: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        xb, yb = r_all * np.cos(t_all), 1.6 * r_all * np.sin(t_all)
        pts_b, nrm_b = self.eval_face_box(face, xb, yb)
        dz_x, dz_y = self._face_slopes(face, xb, yb)
        d_area = (self.scale**2) * 1.6 * r_all * np.sqrt(1.0 + dz_x**2 + dz_y**2)
        return pts_b, nrm_b, d_area * w_rt

    def _eval_polar_panel(
        self, face: int, r0: float, r1: float, t0: float, t1: float,
        gr: np.ndarray, wr: np.ndarray, gt: np.ndarray, wt: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        hr, ht = 0.5 * (r1 - r0), 0.5 * (t1 - t0)
        rr, tt = np.meshgrid(
            0.5 * (r0 + r1) + hr * gr, 0.5 * (t0 + t1) + ht * gt, indexing="ij"
        )
        return self._eval_polar_nodes(
            face, rr.ravel(), tt.ravel(), np.outer(hr * wr, ht * wt).ravel()
        )

    def build_surface_quadrature(
        self, *, n_edge_patches: int = 32, ring_order_t: int = 14,
        ring_order_s: int = 14, cap_order_r: int = 14, cap_order_t: int = 14,
    ) -> dict[str, np.ndarray]:
        """Build a closed high-order surface quadrature on upper and lower lens
        faces."""
        r_split = 1.0 - self.ring_width
        gt, wt = _cached_leggauss(ring_order_t)
        gs, ws = _cached_leggauss(ring_order_s)
        gcr, wcr = _cached_leggauss(cap_order_r)
        gct, wct = _cached_leggauss(cap_order_t)
        t_ring, r_ring = np.linspace(0.0, 2.0 * math.pi, n_edge_patches + 1), (
            r_split, r_split + 0.5 * self.ring_width, 1.0
        )
        t_cap, r_cap = np.linspace(0.0, 2.0 * math.pi, 17), (
            0.0, 0.28 * r_split / 0.78, 0.56 * r_split / 0.78, r_split
        )

        pan_face, pan_bounds, pan_kind, pan_nodes, pan_normals, pan_weights = (
            [], [], [], [], [], []
        )
        for face in (0, 1):
            for kind_id, r_e, t_e, gr, wr, gth, wth in (
                (1, r_ring, t_ring, gs, ws, gt, wt),
                (0, r_cap, t_cap, gcr, wcr, gct, wct)
            ):
                for rb in range(len(r_e) - 1):
                    r0, r1 = float(r_e[rb]), float(r_e[rb + 1])
                    for pe in range(len(t_e) - 1):
                        t0, t1 = float(t_e[pe]), float(t_e[pe + 1])
                        pts, nrms, wts = self._eval_polar_panel(
                            face, r0, r1, t0, t1, gr, wr, gth, wth
                        )
                        pan_face.append(face)
                        pan_bounds.append((r0, r1, t0, t1))
                        pan_kind.append(kind_id)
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
            "panel_ptrs": np.concatenate([
                [0], np.cumsum([len(p) for p in pan_nodes])
            ]),
        }

    def _closest_rt_on_face(
        self, face: int, xb: np.ndarray, r0: float, r1: float, t0: float, t1: float
    ) -> tuple[float, float]:
        x0, y0, z0 = float(xb[0]), float(xb[1]), float(xb[2])
        x, y = x0, y0
        for _ in range(8):
            if face == 0:
                z, zx, zy, zxx, zyy = (
                    1.1 - 0.55 * x * x - (1.1 / 2.56) * y * y, -1.1 * x,
                    -(2.2 / 2.56) * y, -1.1, -(2.2 / 2.56)
                )
            else:
                z, zx, zy, zxx, zyy = 0.55 * x * x, 1.1 * x, 0.0, 1.1, 0.0
            dz = z - z0
            gx, gy = (x - x0) + dz * zx, (y - y0) + dz * zy
            hxx, hxy, hyy = (
                1.0 + zx * zx + dz * zxx, zx * zy, 1.0 + zy * zy + dz * zyy
            )
            det = hxx * hyy - hxy * hxy
            if det <= 1.0e-12:
                hxx, hyy = 1.0 + zx * zx, 1.0 + zy * zy
                det = hxx * hyy - hxy * hxy
            dx, dy = (hyy * gx - hxy * gy) / det, (hxx * gy - hxy * gx) / det
            x -= dx
            y -= dy
            if dx * dx + dy * dy < 1.0e-28:
                break
        t_mid = 0.5 * (t0 + t1)
        t_val = t_mid + ((math.atan2(
            y / 1.6, x
        ) % (2.0 * math.pi) - t_mid + math.pi) % (2.0 * math.pi) - math.pi)
        return min(max(math.hypot(x, y / 1.6), r0), r1), min(max(t_val, t0), t1)

    def _eval_panel_sinh_duffy_d1(
        self, face: int, r0: float, r1: float, t0: float, t1: float,
        x_box: np.ndarray, *, duffy_order: int = 20
    ) -> float:
        r_s, t_s = self._closest_rt_on_face(
            face, self.box_to_body(x_box[None, :])[0], r0, r1, t0, t1
        )
        ct, st = math.cos(t_s), math.sin(t_s)
        xs_b, ys_b = r_s * ct, 1.6 * r_s * st
        h_dist = float(np.linalg.norm(x_box - self.eval_face_box(
            face, np.array([xs_b]), np.array([ys_b])
        )[0][0]))
        dz_x, dz_y = (-1.1 if face == 0 else 1.1) * xs_b, (
            -(2.2 / 2.56) * ys_b if face == 0 else 0.0
        )
        norm_dr = self.scale * math.hypot(ct, 1.6 * st, dz_x * ct + dz_y * 1.6 * st)
        norm_dt = self.scale * math.hypot(
            -r_s * st, 1.6 * r_s * ct, -dz_x * r_s * st + dz_y * 1.6 * r_s * ct
        )
        rv, rw = _sinh_1d_split(
            r0, r1, r_s, max(h_dist / max(norm_dr, 1.0e-12), 1.0e-13),
            n_per=int(duffy_order), sinh_div=2.5
        )
        tv, tw = _sinh_1d_split(
            t0, t1, t_s, max(h_dist / max(norm_dt, 1.0e-12), 1.0e-13),
            n_per=int(duffy_order), sinh_div=2.5
        )
        if len(rv) == 0 or len(tv) == 0:
            return 0.0
        rr, tt = np.meshgrid(rv, tv, indexing="ij")
        pts_b, nrm_b, wts_b = self._eval_polar_nodes(
            face, rr.ravel(), tt.ravel(), np.outer(rw, tw).ravel()
        )
        _, k_val, _, _ = eval_sl_dl_kernels(x_box[None, :] - pts_b, nrm_b, "laplace")
        assert k_val is not None
        return float(np.sum(k_val * wts_b))

    def _eval_d1_impl(
        self, targets: np.ndarray, surf_quad: dict[str, np.ndarray] | None, *,
        near_factor: float, target_faces: np.ndarray | None = None,
        skip_opposite: np.ndarray | None = None,
    ) -> tuple[np.ndarray, np.ndarray]:
        tgt = np.atleast_2d(np.asarray(targets, dtype=np.float64))
        if len(tgt) == 0:
            return np.zeros(0), np.zeros(0)
        sq = self.build_surface_quadrature() if surf_quad is None else surf_quad
        all_p, all_n, all_w, ptrs, bounds, faces = (
            sq["all_nodes"], sq["all_normals"], sq["all_weights"], sq["panel_ptrs"],
            sq["bounds"], sq["face"]
        )
        ctrs = np.array(
            [all_p[ptrs[e] : ptrs[e + 1]].mean(axis=0) for e in range(len(faces))],
            dtype=np.float64
        )
        rads = np.array([float(np.max(np.linalg.norm(
            all_p[ptrs[e] : ptrs[e + 1]] - ctrs[e], axis=1
        ))) for e in range(len(faces))])
        base, _ = eval_global_point_or_dipole(
            all_p, tgt, dipoles=(all_n * all_w[:, None]).T, kernel="laplace",
            fmm_tol=1.0e-12
        )
        vals_pos, vals_fr = base.copy(), base.copy()
        g24, w24 = _cached_leggauss(24)

        for i, cand in enumerate(cKDTree(ctrs).query_ball_point(
            tgt, 3.6 * float(np.max(rads))
        )):
            x_i = tgt[i]
            own_f = -1 if target_faces is None else int(target_faces[i])
            skip_opp = False if skip_opposite is None else bool(skip_opposite[i])
            for e in cand:
                sl = slice(int(ptrs[e]), int(ptrs[e + 1]))
                diff = x_i[None, :] - all_p[sl]
                d_min, rad_e = float(np.min(np.linalg.norm(
                    diff, axis=1
                ))), float(rads[e])
                if d_min > near_factor * rad_e:
                    continue
                _, k_nv, _, _ = eval_sl_dl_kernels(diff, all_n[sl], "laplace")
                assert k_nv is not None
                r0, r1, t0, t1 = (float(v) for v in bounds[e])
                if d_min > 1.1 * rad_e:
                    pu, nu, wu = self._eval_polar_panel(
                        int(faces[e]), r0, r1, t0, t1, g24, w24, g24, w24
                    )
                    _, k_u, _, _ = eval_sl_dl_kernels(
                        x_i[None, :] - pu, nu, "laplace"
                    )
                    assert k_u is not None
                    exact_e = float(np.sum(k_u * wu))
                else:
                    exact_e = self._eval_panel_sinh_duffy_d1(
                        int(faces[e]), r0, r1, t0, t1, x_i, duffy_order=20
                    )
                delta = exact_e - float(np.sum(k_nv * all_w[sl]))
                vals_pos[i] += delta
                if not (skip_opp and int(faces[e]) != own_f):
                    vals_fr[i] += delta
        return vals_pos, vals_fr

    def eval_d1_pair(
        self, targets: np.ndarray, target_faces: np.ndarray,
        target_heights: np.ndarray,
        target_edge_distances: np.ndarray, surf_quad: dict[
            str, np.ndarray
        ] | None = None, ratio_threshold: float = 0.5,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Compute ``(d1_by_position, d1_foot_relative)`` in one shared pass."""
        skip = np.asarray(target_heights) > float(ratio_threshold) * np.asarray(
            target_edge_distances
        )
        return self._eval_d1_impl(
            targets, surf_quad, near_factor=2.2, target_faces=target_faces,
            skip_opposite=skip
        )

    def eval_d1_by_position(
        self, targets: np.ndarray, surf_quad: dict[str, np.ndarray] | None = None
    ) -> np.ndarray:
        """Evaluate ``D[1](x)`` (exact ``-1`` inside) using true 3D position."""
        return self._eval_d1_impl(targets, surf_quad, near_factor=2.5)[0]

    def eval_d1_foot_relative(
        self, targets: np.ndarray, target_faces: np.ndarray,
        target_foot_params: np.ndarray,
        target_heights: np.ndarray, surf_quad: dict[str, np.ndarray] | None = None,
        target_edge_distances: np.ndarray | None = None,
    ) -> np.ndarray:
        """Evaluate ``D[1](x)`` using the Section 9.5 foot-relative opposite-face
        rule."""
        if target_edge_distances is None:
            r_f, t_f = target_foot_params[:, 0], target_foot_params[:, 1]
            foot_pts = np.empty((len(targets), 3), dtype=np.float64)
            for f_id in (0, 1):
                m_f = target_faces == f_id
                if m_f.any():
                    foot_pts[m_f] = self.eval_face_box(
                        f_id, r_f[m_f] * np.cos(t_f[m_f]),
                        1.6 * r_f[m_f] * np.sin(t_f[m_f])
                    )[0]
            edists = self.distance_to_edge_box(foot_pts)[0]
        else:
            edists = np.asarray(target_edge_distances, dtype=np.float64)
        return self._eval_d1_impl(
            targets, surf_quad, near_factor=2.5, target_faces=target_faces,
            skip_opposite=np.asarray(target_heights) > 0.5 * edists
        )[1]


@dataclass(frozen=True)
class LensTargetSet:
    """One random draw of interior and near-edge targets on the fixed lens."""

    seed: int
    ring_targets: np.ndarray
    ring_faces: np.ndarray
    ring_foot_params: np.ndarray
    ring_heights: np.ndarray
    ring_edge_distances: np.ndarray
    smooth_wall_targets: np.ndarray
    wedge_targets: np.ndarray
    interior_targets: np.ndarray


def _draw_wall_feet(
    lens: LensDomain3D, rng: np.random.Generator, n_feet: int, depths: np.ndarray, *,
    is_ring: bool
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    pts_l, faces_l, params_l, heights_l, edists_l = [], [], [], [], []
    r_cap_max, collected = 1.0 - lens.ring_width, 0
    while collected < n_feet:
        batch = max(128, (n_feet - collected) * 2)
        f_d = rng.integers(0, 2, size=batch)
        t_d = rng.uniform(0.0, 2.0 * math.pi, size=batch)
        r_d = (1.0 - lens.ring_width * rng.uniform(
            1.0e-3, 1.0, size=batch
        )) if is_ring else r_cap_max * np.sqrt(rng.uniform(0.0, 1.0, size=batch))
        feet, nrms = np.empty((batch, 3)), np.empty((batch, 3))
        for f_id in (0, 1):
            mf = f_d == f_id
            if mf.any():
                feet[mf], nrms[mf] = lens.eval_face_box(
                    f_id, r_d[mf] * np.cos(t_d[mf]), 1.6 * r_d[mf] * np.sin(t_d[mf])
                )
        pts_all = feet[:, None, :] - depths[None, :, None] * nrms[:, None, :]
        keep = np.flatnonzero(lens.contains(pts_all.reshape(-1, 3)).reshape(
            batch, len(depths)
        ).all(axis=1))[: n_feet - collected]
        if len(keep):
            if is_ring:
                ed_b = lens.distance_to_edge_box(feet[keep])[0]
                for loc_i, k in enumerate(keep):
                    pts_l.append(pts_all[k])
                    faces_l.extend([int(f_d[k])] * len(depths))
                    params_l.extend([(float(r_d[k]), float(t_d[k]))] * len(depths))
                    heights_l.extend(depths.tolist())
                    edists_l.extend([float(ed_b[loc_i])] * len(depths))
            else:
                pts_l.append(pts_all[keep].reshape(-1, 3))
            collected += len(keep)
    return (
        np.concatenate(pts_l, axis=0) if pts_l else np.zeros((0, 3)),
        np.asarray(faces_l, dtype=np.int64),
        np.asarray(
            params_l, dtype=np.float64
        ).reshape(-1, 2) if params_l else np.zeros((0, 2)),
        np.asarray(heights_l, dtype=np.float64),
        np.asarray(edists_l, dtype=np.float64),
    )


def draw_lens_target_set(
    lens: LensDomain3D, h: float = 1.0 / 16.0, seed: int = 1000, *,
    n_ring_feet: int = 130, n_smooth_feet: int = 270, n_wedge: int = 300,
    n_interior: int = 400,
) -> LensTargetSet:
    """Draw one random target set on the fixed :class:`LensDomain3D`."""
    rng = np.random.default_rng(int(seed))
    depths = np.array(
        [1e-10, 1e-8, 1e-6, 1e-4, 1e-2, 0.1, 0.3], dtype=np.float64
    ) * float(h)
    r_pts, r_faces, r_params, r_heights, r_edists = _draw_wall_feet(
        lens, rng, n_ring_feet, depths, is_ring=True
    )
    s_pts = _draw_wall_feet(lens, rng, n_smooth_feet, depths, is_ring=False)[0]

    wedge_list: list[np.ndarray] = []
    while len(wedge_list) < n_wedge:
        t_w = rng.uniform(0.0, 2.0 * math.pi, size=n_wedge)
        dist_w = 0.3 * float(h) * (10.0 ** (-5.5 * rng.uniform(
            0.0, 1.0, size=n_wedge
        )))
        ang_f = rng.uniform(0.03, 0.97, size=n_wedge)
        e_pts, c_t, s_t = lens.edge_curve_box(t_w), np.cos(t_w), np.sin(t_w)
        _, n0 = lens.eval_face_box(0, c_t, 1.6 * s_t)
        _, n1 = lens.eval_face_box(1, c_t, 1.6 * s_t)
        et = np.stack([-s_t, 1.6 * c_t, -1.1 * c_t * s_t], axis=1) @ lens.rot.T
        et /= np.linalg.norm(et, axis=1, keepdims=True)
        cdir = lens.body_to_box(np.array([[0.0, 0.0, 0.55]])) - e_pts
        in0, in1 = np.cross(n0, et), np.cross(et, n1)
        in0 = np.where((np.sum(in0 * cdir, axis=1) >= 0.0)[:, None], in0, -in0)
        in1 = np.where((np.sum(in1 * cdir, axis=1) >= 0.0)[:, None], in1, -in1)
        dir_w = (1.0 - ang_f)[:, None] * (in0 / np.linalg.norm(
            in0, axis=1, keepdims=True
        )) + ang_f[:, None] * (in1 / np.linalg.norm(in1, axis=1, keepdims=True))
        cand_w = e_pts + dist_w[:, None] * (dir_w / np.linalg.norm(
            dir_w, axis=1, keepdims=True
        ))
        wedge_list.extend(cand_w[lens.contains(cand_w)][: n_wedge - len(wedge_list)])

    int_list: list[np.ndarray] = []
    while len(int_list) < n_interior:
        cand_i = rng.uniform(-0.9, 0.9, size=(n_interior * 3, 3))
        int_list.extend(cand_i[lens.contains(cand_i)][: n_interior - len(int_list)])

    return LensTargetSet(
        int(seed), r_pts, r_faces, r_params, r_heights, r_edists, s_pts,
        np.asarray(
            wedge_list, dtype=np.float64
        ).reshape(-1, 3) if wedge_list else np.zeros((0, 3)),
        np.asarray(
            int_list, dtype=np.float64
        ).reshape(-1, 3) if int_list else np.zeros((0, 3)),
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
    lens: LensDomain3D | None = None, *, seeds: Sequence[int] = tuple(range(
        1000, 1100
    )),
    h: float = 1.0 / 16.0, n_ring_feet: int = 130, defect_threshold: float = 1.0e-9,
    ratio_threshold: float = 0.5,
) -> LensDrawAuditResult:
    """Run random target-point draws on the fixed lens and audit ``D[1] = -1``."""
    dom = LensDomain3D() if lens is None else lens
    sq = dom.build_surface_quadrature()
    n_high = n_low = bad_fr = bad_pts = bad_pos = bad_cure = offset = 0
    max_fr = max_pos = max_cure = 0.0
    bad_seeds: list[int] = []
    draw_pts, draw_faces, draw_h, draw_ed, slices = [], [], [], [], []

    for seed in seeds:
        tset = draw_lens_target_set(
            dom, h=h, seed=int(seed), n_ring_feet=n_ring_feet, n_smooth_feet=0,
            n_wedge=0, n_interior=0
        )
        high_m = tset.ring_heights > ratio_threshold * tset.ring_edge_distances
        n_high += int(high_m.sum())
        n_low += int((~high_m).sum())
        audit_m = high_m | (tset.ring_heights >= 0.29 * h)
        cnt = int(audit_m.sum())
        slices.append((int(seed), offset, offset + cnt))
        if cnt:
            draw_pts.append(tset.ring_targets[audit_m])
            draw_faces.append(tset.ring_faces[audit_m])
            draw_h.append(tset.ring_heights[audit_m])
            draw_ed.append(tset.ring_edge_distances[audit_m])
            offset += cnt

    if offset:
        all_h, all_ed = np.concatenate(draw_h), np.concatenate(draw_ed)
        d1_pos, d1_fr = dom.eval_d1_pair(
            np.concatenate(draw_pts), np.concatenate(draw_faces), all_h, all_ed,
            surf_quad=sq, ratio_threshold=ratio_threshold
        )
        d1_cure = np.where(all_h > ratio_threshold * all_ed, d1_pos, d1_fr)
        for seed_i, s0, s1 in slices:
            if s1 <= s0:
                continue
            df_fr, df_pos, df_c = (
                np.abs(d1_fr[s0:s1] + 1.0), np.abs(d1_pos[s0:s1] + 1.0),
                np.abs(d1_cure[s0:s1] + 1.0)
            )
            max_fr, max_pos, max_cure = max(max_fr, float(df_fr.max())), max(
                max_pos, float(df_pos.max())
            ), max(max_cure, float(df_c.max()))
            if (bc := int(np.sum(df_fr > defect_threshold))) > 0:
                bad_fr += 1
                bad_pts += bc
                bad_seeds.append(seed_i)
            bad_pos += int(float(df_pos.max()) > defect_threshold)
            bad_cure += int(float(df_c.max()) > defect_threshold)

    return LensDrawAuditResult(
        len(seeds), n_high, n_low, bad_fr, bad_pts, max_fr, bad_pos, max_pos,
        bad_cure, max_cure, tuple(bad_seeds)
    )
