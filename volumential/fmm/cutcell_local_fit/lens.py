# SPDX-License-Identifier: MIT
"""Fixed two-quadric 3D lens geometry and 100-draw edge target audit suite."""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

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
        self.scale, self.ring_width = 0.55, 0.22
        self.body_shift = np.array([0.0, 0.0, 0.5], dtype=np.float64)
        self.exact_volume = (1.1 * math.pi * 1.6 / 2.0) * (self.scale**3)

    def body_to_box(self, x_body: np.ndarray) -> np.ndarray:
        """Map body coordinates ``(m, 3)`` to box coordinates in ``[-1, 1]^3``."""
        xb = np.asarray(x_body, np.float64)
        return self.c0 + self.scale * ((xb - self.body_shift) @ self.rot.T)

    def box_to_body(self, x_box: np.ndarray) -> np.ndarray:
        """Map box coordinates ``(m, 3)`` back to lens body coordinates."""
        xb = np.asarray(x_box, np.float64)
        return ((xb - self.c0) @ self.rot) / self.scale + self.body_shift

    def quadrics_body(self, x_body: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Evaluate ``(q1, q2)`` in body coordinates (both negative inside)."""
        xb = np.asarray(x_body, np.float64)
        x, y, z = xb[..., 0], xb[..., 1], xb[..., 2]
        return 0.55 * x * x + (1.1 / 2.56) * y * y + z - 1.1, 0.55 * x * x - z

    def contains(self, x_box: np.ndarray) -> np.ndarray:
        """Return boolean mask of box-coordinate points inside the lens."""
        q1, q2 = self.quadrics_body(self.box_to_body(x_box))
        return (q1 <= 0.0) & (q2 <= 0.0)

    def edge_curve_body(self, t: np.ndarray) -> np.ndarray:
        """Evaluate edge curve ``(cos t, 1.6 sin t, 0.55 cos^2 t)`` in body."""
        c, s = np.cos(ta := np.asarray(t, float)), np.sin(ta)
        return np.stack([c, 1.6 * s, 0.55 * c * c], axis=-1)

    def edge_curve_box(self, t: np.ndarray) -> np.ndarray:
        """Evaluate edge curve in box coordinates."""
        return self.body_to_box(self.edge_curve_body(t))

    def _face_z_grad(
        self, face: int, x: np.ndarray | float, y: np.ndarray | float
    ) -> tuple[Any, Any, Any]:
        if face == 0:
            return (
                1.1 - 0.55 * x * x - (1.1 / 2.56) * y * y,
                -1.1 * x, -(2.2 / 2.56) * y,
            )
        return 0.55 * x * x, 1.1 * x, 0.0 * x

    def eval_face_body(
        self, face: int, x_val: np.ndarray, y_val: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray]:
        """Evaluate point and outward unit normal on face ``0`` or ``1``."""
        x, y = np.asarray(x_val, float), np.asarray(y_val, float)
        z, zx, zy = self._face_z_grad(face, x, y)
        sgn = 1.0 if face == 0 else -1.0
        g = np.stack([-sgn * zx, -sgn * zy, np.full_like(x, sgn)], axis=-1)
        return np.stack([x, y, z], -1), g / np.linalg.norm(g, axis=-1, keepdims=True)

    def eval_face_box(
        self, face: int, x_val: np.ndarray, y_val: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray]:
        """Evaluate face point and outward unit normal in box coordinates."""
        pb, nb = self.eval_face_body(face, x_val, y_val)
        return self.body_to_box(pb), nb @ self.rot.T

    def ring_point_box(
        self, face: int, t: np.ndarray, s: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray]:
        """Evaluate ring point ``(X, Y) = (1 - w s)(cos t, 1.6 sin t)`` & normal."""
        rad, ta = 1.0 - self.ring_width * np.asarray(s, float), np.asarray(t, float)
        return self.eval_face_box(face, rad * np.cos(ta), rad * 1.6 * np.sin(ta))

    def distance_to_edge_box(
        self, x_box: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray]:
        """Return ``(distance, nearest_t)`` from box points to the lens edge."""
        xb = self.box_to_body(np.atleast_2d(x_box))
        t_g = np.linspace(0.0, 2.0 * math.pi, 256, endpoint=False)
        ec = self.edge_curve_body(t_g)
        d2 = np.sum((xb[:, None, :] - ec[None, :, :]) ** 2, axis=2)
        t_c = t_g[np.argmin(d2, axis=1)].copy()
        for _ in range(6):
            c, s = np.cos(t_c), np.sin(t_c)
            diff = np.stack([c, 1.6 * s, 0.55 * c * c], 1) - xb
            e1 = np.stack([-s, 1.6 * c, -1.1 * c * s], 1)
            e2 = np.stack([-c, -1.6 * s, -1.1 * (c * c - s * s)], 1)
            den = np.maximum(np.sum(e1 * e1 + diff * e2, 1), 1e-12)
            t_c -= np.sum(diff * e1, 1) / den
        d = self.scale * np.linalg.norm(xb - self.edge_curve_body(t_c), axis=1)
        return d, t_c % (2.0 * math.pi)

    def _eval_polar_nodes(
        self, face: int, r_a: np.ndarray, t_a: np.ndarray, w_rt: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        xb, yb = r_a * np.cos(t_a), 1.6 * r_a * np.sin(t_a)
        pts_b, nrm_b = self.eval_face_box(face, xb, yb)
        _, zx, zy = self._face_z_grad(face, xb, yb)
        jac = (self.scale**2) * 1.6 * r_a * np.sqrt(1.0 + zx * zx + zy * zy)
        return pts_b, nrm_b, jac * w_rt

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
        """Build a closed high-order surface quadrature on lens faces."""
        r_sp = 1.0 - self.ring_width
        gt, wt = _cached_leggauss(ring_order_t)
        gs, ws = _cached_leggauss(ring_order_s)
        gcr, wcr = _cached_leggauss(cap_order_r)
        gct, wct = _cached_leggauss(cap_order_t)
        t_r = np.linspace(0.0, 2.0 * math.pi, n_edge_patches + 1)
        t_c = np.linspace(0.0, 2.0 * math.pi, 17)
        specs = (
            (1, (r_sp, r_sp + 0.5 * self.ring_width, 1.0), t_r, gs, ws, gt, wt),
            (
                0, (0.0, 0.28 * r_sp / 0.78, 0.56 * r_sp / 0.78, r_sp),
                t_c, gcr, wcr, gct, wct,
            ),
        )
        p_f, p_b, p_k, p_n, p_nr, p_w = [], [], [], [], [], []
        for face in (0, 1):
            for kid, r_e, t_e, gr, wr, gth, wth in specs:
                for rb in range(len(r_e) - 1):
                    r0, r1 = float(r_e[rb]), float(r_e[rb + 1])
                    for pe in range(len(t_e) - 1):
                        t0, t1 = float(t_e[pe]), float(t_e[pe + 1])
                        pts, nrms, wts = self._eval_polar_panel(
                            face, r0, r1, t0, t1, gr, wr, gth, wth
                        )
                        p_f.append(face)
                        p_b.append((r0, r1, t0, t1))
                        p_k.append(kid)
                        p_n.append(pts)
                        p_nr.append(nrms)
                        p_w.append(wts)
        return {
            "face": np.asarray(p_f, np.int64), "bounds": np.asarray(p_b, float),
            "kind": np.asarray(p_k, np.int64), "all_nodes": np.concatenate(p_n),
            "all_normals": np.concatenate(p_nr), "all_weights": np.concatenate(p_w),
            "panel_ptrs": np.concatenate([[0], np.cumsum([len(p) for p in p_n])]),
        }

    def _eval_panel_sinh_duffy_d1(
        self, face: int, r0: float, r1: float, t0: float, t1: float,
        x_box: np.ndarray, *, duffy_order: int = 20,
    ) -> float:
        xb = self.box_to_body(x_box[None, :])[0]
        x0, y0, z0 = float(xb[0]), float(xb[1]), float(xb[2])
        x, y = x0, y0
        for _ in range(8):
            z, zx, zy = self._face_z_grad(face, x, y)
            zxx, zyy = (-1.1, -(2.2 / 2.56)) if face == 0 else (1.1, 0.0)
            dz = z - z0
            gx, gy = (x - x0) + dz * zx, (y - y0) + dz * zy
            hxx, hxy = 1.0 + zx * zx + dz * zxx, zx * zy
            hyy = 1.0 + zy * zy + dz * zyy
            if (det := hxx * hyy - hxy * hxy) <= 1e-12:
                hxx, hyy = 1.0 + zx * zx, 1.0 + zy * zy
                det = hxx * hyy - hxy * hxy
            dx, dy = (hyy * gx - hxy * gy) / det, (hxx * gy - hxy * gx) / det
            x, y = x - dx, y - dy
            if dx * dx + dy * dy < 1e-28:
                break
        t_m, twopi = 0.5 * (t0 + t1), 2.0 * math.pi
        dt_w = (math.atan2(y / 1.6, x) % twopi - t_m + math.pi) % twopi - math.pi
        t_v = t_m + dt_w
        r_s, t_s = min(max(math.hypot(x, y / 1.6), r0), r1), min(max(t_v, t0), t1)
        ct, st = math.cos(t_s), math.sin(t_s)
        xs_b, ys_b = r_s * ct, 1.6 * r_s * st
        fp = self.eval_face_box(face, np.array([xs_b]), np.array([ys_b]))[0][0]
        hd = float(np.linalg.norm(x_box - fp))
        _, zx, zy = self._face_z_grad(face, xs_b, ys_b)
        ndr = self.scale * math.hypot(ct, 1.6 * st, zx * ct + zy * 1.6 * st)
        ndt = self.scale * math.hypot(
            -r_s * st, 1.6 * r_s * ct, -zx * r_s * st + zy * 1.6 * r_s * ct
        )
        rv, rw = _sinh_1d_split(
            r0, r1, r_s, max(hd / max(ndr, 1e-12), 1e-13),
            n_per=int(duffy_order), sinh_div=2.5,
        )
        tv, tw = _sinh_1d_split(
            t0, t1, t_s, max(hd / max(ndt, 1e-12), 1e-13),
            n_per=int(duffy_order), sinh_div=2.5,
        )
        if len(rv) == 0 or len(tv) == 0:
            return 0.0
        rr, tt = np.meshgrid(rv, tv, indexing="ij")
        pb, nb, wb = self._eval_polar_nodes(
            face, rr.ravel(), tt.ravel(), np.outer(rw, tw).ravel()
        )
        kv = eval_sl_dl_kernels(x_box[None, :] - pb, nb, "laplace")[1]
        assert kv is not None
        return float(np.sum(kv * wb))

    def _eval_d1_impl(
        self, targets: np.ndarray, surf_quad: dict[str, np.ndarray] | None, *,
        near_factor: float, target_faces: np.ndarray | None = None,
        skip_opposite: np.ndarray | None = None,
    ) -> tuple[np.ndarray, np.ndarray]:
        tgt = np.atleast_2d(np.asarray(targets, float))
        if len(tgt) == 0:
            return np.zeros(0), np.zeros(0)
        sq = self.build_surface_quadrature() if surf_quad is None else surf_quad
        ap, an, aw = sq["all_nodes"], sq["all_normals"], sq["all_weights"]
        ptrs, bounds, faces = sq["panel_ptrs"], sq["bounds"], sq["face"]
        ctrs = np.array(
            [ap[ptrs[e] : ptrs[e + 1]].mean(0) for e in range(len(faces))]
        )
        rads = np.array([
            float(
                np.max(np.linalg.norm(ap[ptrs[e] : ptrs[e + 1]] - ctrs[e], axis=1))
            )
            for e in range(len(faces))
        ])
        base = eval_global_point_or_dipole(
            ap, tgt, dipoles=(an * aw[:, None]).T, kernel="laplace", fmm_tol=1e-12
        )[0]
        v_pos, v_fr = base.copy(), base.copy()
        g24, w24 = _cached_leggauss(24)
        for i, cand in enumerate(
            cKDTree(ctrs).query_ball_point(tgt, 3.6 * float(np.max(rads)))
        ):
            x_i = tgt[i]
            own_f = -1 if target_faces is None else int(target_faces[i])
            sk_opp = False if skip_opposite is None else bool(skip_opposite[i])
            for e in cand:
                sl = slice(int(ptrs[e]), int(ptrs[e + 1]))
                diff = x_i[None, :] - ap[sl]
                d_min = float(np.min(np.linalg.norm(diff, axis=1)))
                rad_e = float(rads[e])
                if d_min > near_factor * rad_e:
                    continue
                k_nv = eval_sl_dl_kernels(diff, an[sl], "laplace")[1]
                assert k_nv is not None
                r0, r1, t0, t1 = (float(v) for v in bounds[e])
                if d_min > 1.1 * rad_e:
                    pu, nu, wu = self._eval_polar_panel(
                        int(faces[e]), r0, r1, t0, t1, g24, w24, g24, w24
                    )
                    k_u = eval_sl_dl_kernels(x_i[None, :] - pu, nu, "laplace")[1]
                    assert k_u is not None
                    ex_e = float(np.sum(k_u * wu))
                else:
                    ex_e = self._eval_panel_sinh_duffy_d1(
                        int(faces[e]), r0, r1, t0, t1, x_i, duffy_order=20
                    )
                delta = ex_e - float(np.sum(k_nv * aw[sl]))
                v_pos[i] += delta
                if not (sk_opp and int(faces[e]) != own_f):
                    v_fr[i] += delta
        return v_pos, v_fr

    def eval_d1_pair(
        self, targets: np.ndarray, target_faces: np.ndarray,
        target_heights: np.ndarray, target_edge_distances: np.ndarray,
        surf_quad: dict[str, np.ndarray] | None = None,
        ratio_threshold: float = 0.5,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Compute ``(d1_by_position, d1_foot_relative)`` in one shared pass."""
        skip = np.asarray(target_heights) > float(ratio_threshold) * np.asarray(
            target_edge_distances
        )
        return self._eval_d1_impl(
            targets, surf_quad, near_factor=2.2,
            target_faces=target_faces, skip_opposite=skip,
        )

    def eval_d1_by_position(
        self, targets: np.ndarray, surf_quad: dict[str, np.ndarray] | None = None
    ) -> np.ndarray:
        """Evaluate ``D[1](x)`` (exact ``-1`` inside) using true 3D position."""
        return self._eval_d1_impl(targets, surf_quad, near_factor=2.5)[0]

    def eval_d1_foot_relative(
        self, targets: np.ndarray, target_faces: np.ndarray,
        target_foot_params: np.ndarray, target_heights: np.ndarray,
        surf_quad: dict[str, np.ndarray] | None = None,
        target_edge_distances: np.ndarray | None = None,
    ) -> np.ndarray:
        """Evaluate ``D[1](x)`` using the Section 9.5 foot-relative rule."""
        if target_edge_distances is None:
            rf, tf = target_foot_params[:, 0], target_foot_params[:, 1]
            fp = np.empty((len(targets), 3))
            for fid in (0, 1):
                if (mf := target_faces == fid).any():
                    fp[mf] = self.eval_face_box(
                        fid, rf[mf] * np.cos(tf[mf]), 1.6 * rf[mf] * np.sin(tf[mf])
                    )[0]
            ed = self.distance_to_edge_box(fp)[0]
        else:
            ed = np.asarray(target_edge_distances, float)
        return self._eval_d1_impl(
            targets, surf_quad, near_factor=2.5, target_faces=target_faces,
            skip_opposite=np.asarray(target_heights) > 0.5 * ed,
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
    lens: LensDomain3D, rng: np.random.Generator, n_feet: int,
    depths: np.ndarray, *, is_ring: bool,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    pts_l, f_l, p_l, h_l, e_l = [], [], [], [], []
    r_cm, col = 1.0 - lens.ring_width, 0
    while col < n_feet:
        b = max(128, (n_feet - col) * 2)
        fd, td = rng.integers(0, 2, size=b), rng.uniform(0.0, 2.0 * math.pi, size=b)
        rd = (
            1.0 - lens.ring_width * rng.uniform(1e-3, 1.0, size=b)
            if is_ring else r_cm * np.sqrt(rng.uniform(0.0, 1.0, size=b))
        )
        feet, nrms = np.empty((b, 3)), np.empty((b, 3))
        for fid in (0, 1):
            if (mf := fd == fid).any():
                feet[mf], nrms[mf] = lens.eval_face_box(
                    fid, rd[mf] * np.cos(td[mf]), 1.6 * rd[mf] * np.sin(td[mf])
                )
        pa = feet[:, None, :] - depths[None, :, None] * nrms[:, None, :]
        ok = lens.contains(pa.reshape(-1, 3)).reshape(b, len(depths)).all(1)
        if len(keep := np.flatnonzero(ok)[: n_feet - col]):
            if is_ring:
                ed = lens.distance_to_edge_box(feet[keep])[0]
                for li, k in enumerate(keep):
                    pts_l.append(pa[k])
                    f_l.extend([int(fd[k])] * len(depths))
                    p_l.extend([(float(rd[k]), float(td[k]))] * len(depths))
                    h_l.extend(depths.tolist())
                    e_l.extend([float(ed[li])] * len(depths))
            else:
                pts_l.append(pa[keep].reshape(-1, 3))
            col += len(keep)
    return (
        np.concatenate(pts_l) if pts_l else np.zeros((0, 3)),
        np.asarray(f_l, np.int64),
        np.asarray(p_l, float).reshape(-1, 2) if p_l else np.zeros((0, 2)),
        np.asarray(h_l, float), np.asarray(e_l, float),
    )


def draw_lens_target_set(
    lens: LensDomain3D, h: float = 1.0 / 16.0, seed: int = 1000, *,
    n_ring_feet: int = 130, n_smooth_feet: int = 270,
    n_wedge: int = 300, n_interior: int = 400,
) -> LensTargetSet:
    """Draw one random target set on the fixed :class:`LensDomain3D`."""
    rng = np.random.default_rng(int(seed))
    depths = np.array([1e-10, 1e-8, 1e-6, 1e-4, 1e-2, 0.1, 0.3]) * float(h)
    rp, rf, rpar, rh, red = _draw_wall_feet(
        lens, rng, n_ring_feet, depths, is_ring=True
    )
    sp = _draw_wall_feet(lens, rng, n_smooth_feet, depths, is_ring=False)[0]
    wl: list[np.ndarray] = []
    while len(wl) < n_wedge:
        tw = rng.uniform(0.0, 2.0 * math.pi, n_wedge)
        dw = 0.3 * float(h) * (10.0 ** (-5.5 * rng.uniform(0.0, 1.0, n_wedge)))
        af = rng.uniform(0.03, 0.97, n_wedge)
        ep, ct, st = lens.edge_curve_box(tw), np.cos(tw), np.sin(tw)
        n0 = lens.eval_face_box(0, ct, 1.6 * st)[1]
        n1 = lens.eval_face_box(1, ct, 1.6 * st)[1]
        et = np.stack([-st, 1.6 * ct, -1.1 * ct * st], 1) @ lens.rot.T
        et /= np.linalg.norm(et, axis=1, keepdims=True)
        cdir = lens.body_to_box(np.array([[0.0, 0.0, 0.55]])) - ep
        in0, in1 = np.cross(n0, et), np.cross(et, n1)
        in0 = np.where((np.sum(in0 * cdir, 1) >= 0.0)[:, None], in0, -in0)
        in1 = np.where((np.sum(in1 * cdir, 1) >= 0.0)[:, None], in1, -in1)
        u0 = in0 / np.linalg.norm(in0, axis=1, keepdims=True)
        u1 = in1 / np.linalg.norm(in1, axis=1, keepdims=True)
        dv = (1.0 - af)[:, None] * u0 + af[:, None] * u1
        cw = ep + dw[:, None] * (dv / np.linalg.norm(dv, axis=1, keepdims=True))
        wl.extend(cw[lens.contains(cw)][: n_wedge - len(wl)])
    il: list[np.ndarray] = []
    while len(il) < n_interior:
        ci = rng.uniform(-0.9, 0.9, size=(n_interior * 3, 3))
        il.extend(ci[lens.contains(ci)][: n_interior - len(il)])
    return LensTargetSet(
        int(seed), rp, rf, rpar, rh, red, sp,
        np.asarray(wl, float).reshape(-1, 3) if wl else np.zeros((0, 3)),
        np.asarray(il, float).reshape(-1, 3) if il else np.zeros((0, 3)),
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
    lens: LensDomain3D | None = None, *,
    seeds: Sequence[int] = tuple(range(1000, 1100)),
    h: float = 1.0 / 16.0, n_ring_feet: int = 130,
    defect_threshold: float = 1.0e-9, ratio_threshold: float = 0.5,
) -> LensDrawAuditResult:
    """Run random target-point draws on the fixed lens and audit ``D[1] = -1``."""
    dom = LensDomain3D() if lens is None else lens
    sq = dom.build_surface_quadrature()
    nh = nl = bfr = bpts = bpos = bcure = off = 0
    mfr = mpos = mcure = 0.0
    bseeds: list[int] = []
    dpts, dfac, dh, ded, slices = [], [], [], [], []
    for sd in seeds:
        ts = draw_lens_target_set(
            dom, h=h, seed=int(sd), n_ring_feet=n_ring_feet,
            n_smooth_feet=0, n_wedge=0, n_interior=0,
        )
        hm = ts.ring_heights > ratio_threshold * ts.ring_edge_distances
        nh, nl = nh + int(hm.sum()), nl + int((~hm).sum())
        am = hm | (ts.ring_heights >= 0.29 * h)
        cnt = int(am.sum())
        slices.append((int(sd), off, off + cnt))
        if cnt:
            dpts.append(ts.ring_targets[am])
            dfac.append(ts.ring_faces[am])
            dh.append(ts.ring_heights[am])
            ded.append(ts.ring_edge_distances[am])
            off += cnt
    if off:
        ah, aed = np.concatenate(dh), np.concatenate(ded)
        d1_pos, d1_fr = dom.eval_d1_pair(
            np.concatenate(dpts), np.concatenate(dfac), ah, aed,
            surf_quad=sq, ratio_threshold=ratio_threshold,
        )
        d1_cure = np.where(ah > ratio_threshold * aed, d1_pos, d1_fr)
        for sdi, s0, s1 in slices:
            if s1 <= s0:
                continue
            df_fr, df_pos, df_c = (
                np.abs(a[s0:s1] + 1.0) for a in (d1_fr, d1_pos, d1_cure)
            )
            mfr, mpos, mcure = (
                max(mfr, float(df_fr.max())), max(mpos, float(df_pos.max())),
                max(mcure, float(df_c.max())),
            )
            if (bc := int(np.sum(df_fr > defect_threshold))) > 0:
                bfr, bpts = bfr + 1, bpts + bc
                bseeds.append(sdi)
            bpos += int(float(df_pos.max()) > defect_threshold)
            bcure += int(float(df_c.max()) > defect_threshold)
    return LensDrawAuditResult(
        len(seeds), nh, nl, bfr, bpts, mfr, bpos, mpos, bcure, mcure, tuple(bseeds)
    )
