# SPDX-License-Identifier: MIT
"""Intrinsic patch-native local charts and smooth 3D surface geometries."""

from __future__ import annotations

import math
from collections.abc import Callable
from dataclasses import dataclass
from functools import lru_cache

import numpy as np
from numpy.polynomial.legendre import leggauss


@lru_cache(maxsize=64)
def _cached_leggauss(n: int) -> tuple[np.ndarray, np.ndarray]:
    """Return cached read-only 1D Gauss--Legendre nodes and weights."""
    x, w = leggauss(int(n))
    x_c, w_c = (
        np.ascontiguousarray(x, dtype=np.float64),
        np.ascontiguousarray(w, dtype=np.float64),
    )
    x_c.setflags(write=False)
    w_c.setflags(write=False)
    return x_c, w_c


@lru_cache(maxsize=64)
def _cached_bary_data(
    src_bytes: bytes, n: int
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return cached ``(x, bary_weights, d_nodal)`` for 1D Lagrange nodes."""
    x = np.frombuffer(src_bytes, dtype=np.float64).reshape(n).copy()
    dx = x[:, None] - x[None, :]
    np.fill_diagonal(dx, 1.0)
    bw = 1.0 / np.prod(dx, axis=1)
    d_nod = (bw[None, :] / bw[:, None]) / dx
    np.fill_diagonal(d_nod, 0.0)
    np.fill_diagonal(d_nod, -np.sum(d_nod, axis=1))
    for arr in (x, bw, d_nod):
        arr.setflags(write=False)
    return x, bw, d_nod


def lagrange_1d_val_deriv(
    src_nodes: np.ndarray, eval_pts: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """Compute 1D barycentric Lagrange interpolation and derivative matrices."""
    x_in = np.ascontiguousarray(src_nodes, dtype=np.float64)
    x, bw, d_nod = _cached_bary_data(x_in.tobytes(), len(x_in))
    t = np.asarray(eval_pts, dtype=np.float64).ravel()
    if t.size == 0:
        return np.empty((0, x.size), dtype=np.float64), np.empty(
            (0, x.size), dtype=np.float64
        )
    dt = t[:, None] - x[None, :]
    ex = np.abs(dt) < 1e-14
    w_over_dt = bw[None, :] / np.where(ex, 1.0, dt)
    l_mat = w_over_dt / np.sum(w_over_dt, axis=1, keepdims=True)
    er = np.any(ex, axis=1)
    if np.any(er):
        l_mat[er] = ex[er].astype(np.float64)
    return np.ascontiguousarray(l_mat, dtype=np.float64), np.ascontiguousarray(
        l_mat @ d_nod, dtype=np.float64
    )


def eval_patch_tensor_grid(
    y_mat: np.ndarray,
    gl_x: np.ndarray,
    u_1d: np.ndarray,
    v_1d: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Evaluate patch chart on a 2D tensor grid ``u_1d x v_1d`` via 1D BLAS.

    Returns ``(pts_2d, nrm_2d, jac_2d, lu, lv)`` with shapes ``(nu, nv, 3)``,
    ``(nu, nv, 3)``, ``(nu, nv)``, ``(nu, q)``, and ``(nv, q)``.
    """
    q, nu = len(gl_x), len(u_1d)
    lu, du = lagrange_1d_val_deriv(gl_x, u_1d)
    lv, dv = lagrange_1d_val_deriv(gl_x, v_1d)
    tl = (lu @ y_mat).reshape(nu, q, 3).transpose(0, 2, 1)
    tdu = (du @ y_mat).reshape(nu, q, 3).transpose(0, 2, 1)
    pts = (tl @ lv.T).transpose(0, 2, 1)
    dyu = (tdu @ lv.T).transpose(0, 2, 1)
    dyv = (tl @ dv.T).transpose(0, 2, 1)
    cr = np.cross(dyu, dyv)
    jac = np.linalg.norm(cr, axis=-1)
    nrm = cr / np.maximum(jac[..., None], 1e-30)
    return pts, nrm, jac, lu, lv


def eval_intrinsic_patch_chart(
    panel_nodes: np.ndarray,
    gl_x: np.ndarray,
    u: np.ndarray,
    v: np.ndarray,
    *,
    return_factors_1d: bool = False,
) -> tuple[np.ndarray, ...]:
    """Evaluate blind patch-native geometry at intrinsic coordinates ``(u, v)``."""
    q, m = len(gl_x), len(u)
    y_mat = np.ascontiguousarray(
        np.asarray(panel_nodes, dtype=np.float64).reshape(q, q * 3)
    )
    lu, du = lagrange_1d_val_deriv(gl_x, u)
    lv, dv = lagrange_1d_val_deriv(gl_x, v)
    tmp_l = (lu @ y_mat).reshape(m, q, 3)
    tmp_du = (du @ y_mat).reshape(m, q, 3)
    coords = np.sum(tmp_l * lv[:, :, None], axis=1)
    cross = np.cross(
        np.sum(tmp_du * lv[:, :, None], axis=1),
        np.sum(tmp_l * dv[:, :, None], axis=1),
    )
    jac = np.linalg.norm(cross, axis=-1)
    nrm = cross / np.maximum(jac[:, None], 1e-30)
    return (coords, nrm, jac, lu, lv) if return_factors_1d else (coords, nrm, jac)


def eval_intrinsic_patch_chart_batched(
    panels_nodes: np.ndarray,
    lu: np.ndarray,
    du: np.ndarray,
    lv: np.ndarray,
    dv: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Batch-evaluate patch geometry across many patches sharing ``(u, v)``."""
    n_p, q, m = panels_nodes.shape[0], panels_nodes.shape[1], lu.shape[0]
    n_b = q * q
    y_mat = np.ascontiguousarray(
        panels_nodes.reshape(n_p, n_b, 3).transpose(1, 0, 2).reshape(n_b, n_p * 3)
    )
    ops = np.vstack(
        [
            (lu[:, :, None] * lv[:, None, :]).reshape(m, n_b),
            (du[:, :, None] * lv[:, None, :]).reshape(m, n_b),
            (lu[:, :, None] * dv[:, None, :]).reshape(m, n_b),
        ]
    )
    all3 = (ops @ y_mat).reshape(3, m, n_p, 3).transpose(0, 2, 1, 3)
    cross = np.cross(all3[1], all3[2])
    jac = np.linalg.norm(cross, axis=-1)
    return all3[0], cross / np.maximum(jac[..., None], 1e-30), jac


@dataclass(frozen=True)
class IntrinsicPatchSurface:
    """Closed smooth 3D surface represented as blind intrinsic quad patches."""

    name: str
    n_panels: int
    quad_order: int
    gl_x: np.ndarray
    gl_w: np.ndarray
    panel_nodes: np.ndarray
    panel_normals: np.ndarray
    panel_jacobians: np.ndarray
    panel_weights: np.ndarray
    panel_corners: np.ndarray
    panel_centers: np.ndarray
    panel_radii: np.ndarray
    panel_widths: np.ndarray
    touching_neighbors: tuple[tuple[int, ...], ...]
    metric_anisotropy: float

    @property
    def n_nodes(self) -> int:
        """Total number of surface quadrature nodes."""
        return int(self.n_panels * self.quad_order * self.quad_order)

    @property
    def n_b(self) -> int:
        """Number of nodes per patch (``quad_order ** 2``)."""
        return int(self.quad_order * self.quad_order)

    @property
    def nodes(self) -> np.ndarray:
        """Flattened surface coordinates of shape ``(n_nodes, 3)``."""
        return self.panel_nodes.reshape(-1, 3)

    @property
    def normals(self) -> np.ndarray:
        """Flattened outward unit normals of shape ``(n_nodes, 3)``."""
        return self.panel_normals.reshape(-1, 3)

    @property
    def quad_weights(self) -> np.ndarray:
        """Flattened surface quadrature weights of shape ``(n_nodes,)``."""
        return self.panel_weights.reshape(-1)

    @property
    def mean_panel_h(self) -> float:
        """Mean characteristic patch width across the surface."""
        return float(np.mean(self.panel_widths))

    @property
    def min_panel_h(self) -> float:
        """Minimum characteristic patch width across the surface."""
        return float(np.min(self.panel_widths))

    @property
    def max_panel_h(self) -> float:
        """Maximum characteristic patch width across the surface."""
        return float(np.max(self.panel_widths))


def build_intrinsic_patch_surface(
    panel_nodes: np.ndarray,
    quad_order: int,
    *,
    name: str = "blind_surface",
    near_gap_factor: float = 0.55,
) -> IntrinsicPatchSurface:
    """Construct a blind :class:`IntrinsicPatchSurface` from nodal coordinates."""
    if quad_order < 2:
        raise ValueError(f"quad_order must be >= 2, got {quad_order!r}")
    p_nodes = np.ascontiguousarray(panel_nodes, dtype=np.float64)
    n_b = quad_order * quad_order
    if p_nodes.ndim != 3 or p_nodes.shape[1] != n_b or p_nodes.shape[2] != 3:
        raise ValueError(
            f"Expected panel_nodes of shape (n_panels, {n_b}, 3), "
            f"got {p_nodes.shape}"
        )

    n_panels = int(p_nodes.shape[0])
    gl_x, gl_w = leggauss(quad_order)
    gu, gv = np.meshgrid(gl_x, gl_x, indexing="ij")
    u_ref, v_ref = gu.ravel(), gv.ravel()
    w_ref = (gl_w[:, None] * gl_w[None, :]).ravel()
    lu, du = lagrange_1d_val_deriv(gl_x, u_ref)
    lv, dv = lagrange_1d_val_deriv(gl_x, v_ref)
    p_grid = p_nodes.reshape(n_panels, quad_order, quad_order, 3)
    _, p_norms, p_jac = eval_intrinsic_patch_chart_batched(p_grid, lu, du, lv, dv)
    p_weights = p_jac * w_ref[None, :]

    if float(np.sum(np.sum(p_nodes * p_norms, axis=-1) * p_weights)) < 0.0:
        p_grid = np.ascontiguousarray(p_grid[:, :, ::-1, :])
        p_nodes = np.ascontiguousarray(p_grid.reshape(n_panels, n_b, 3))
        _, p_norms, p_jac = eval_intrinsic_patch_chart_batched(
            p_grid, lu, du, lv, dv
        )
        p_weights = p_jac * w_ref[None, :]

    y_mat = np.ascontiguousarray(
        p_nodes.transpose(1, 0, 2).reshape(n_b, n_panels * 3)
    )
    dy_du = ((du[:, :, None] * lv[:, None, :]).reshape(n_b, n_b) @ y_mat).reshape(
        n_b, n_panels, 3
    )
    dy_dv = ((lu[:, :, None] * dv[:, None, :]).reshape(n_b, n_b) @ y_mat).reshape(
        n_b, n_panels, 3
    )
    g11, g12, g22 = (
        np.sum(dy_du * dy_du, axis=-1),
        np.sum(dy_du * dy_dv, axis=-1),
        np.sum(dy_dv * dy_dv, axis=-1),
    )
    disc = np.sqrt(np.maximum(0.0, (g11 - g22) ** 2 + 4.0 * g12 * g12))
    aniso = float(
        np.sqrt(
            np.max(
                (0.5 * (g11 + g22 + disc))
                / np.maximum(0.5 * (g11 + g22 - disc), 1e-30)
            )
        )
    )

    lcu, dcu = lagrange_1d_val_deriv(gl_x, np.array([-1.0, 1.0, -1.0, 1.0]))
    lcv, dcv = lagrange_1d_val_deriv(gl_x, np.array([-1.0, -1.0, 1.0, 1.0]))
    p_corners, _, _ = eval_intrinsic_patch_chart_batched(p_grid, lcu, dcu, lcv, dcv)

    p_widths = np.sqrt(np.sum(p_weights, axis=1))
    p_centers = np.mean(p_nodes, axis=1)
    p_radii = np.maximum(
        np.max(np.linalg.norm(p_nodes - p_centers[:, None, :], axis=-1), axis=1),
        np.max(np.linalg.norm(p_corners - p_centers[:, None, :], axis=-1), axis=1),
    )

    c_dist = np.linalg.norm(p_centers[:, None, :] - p_centers[None, :, :], axis=-1)
    corner_tol = max(1e-2 * float(np.min(p_widths)), 1e-6)
    touching: list[tuple[int, ...]] = []
    for i in range(n_panels):
        max_h = np.maximum(p_widths[i], p_widths)
        cand_mask = (
            c_dist[i]
            <= p_radii[i] + p_radii + max(0.5, near_gap_factor + 0.2) * max_h
        )
        cand_mask[i] = False
        nbrs_i: list[int] = []
        ci = p_corners[i]
        for j in map(int, np.flatnonzero(cand_mask)):
            if (
                float(
                    np.min(
                        np.linalg.norm(
                            ci[:, None, :] - p_corners[j][None, :, :], axis=-1
                        )
                    )
                )
                <= corner_tol
            ):
                nbrs_i.append(j)
            elif float(
                c_dist[i, j] - p_radii[i] - p_radii[j]
            ) <= near_gap_factor * float(max_h[j]):
                d_nod = float(
                    np.min(
                        np.linalg.norm(
                            p_nodes[i][:, None, :] - p_nodes[j][None, :, :], axis=-1
                        )
                    )
                )
                if d_nod <= near_gap_factor * float(max_h[j]):
                    nbrs_i.append(j)
        touching.append(tuple(sorted(nbrs_i)))

    return IntrinsicPatchSurface(
        name=name,
        n_panels=n_panels,
        quad_order=int(quad_order),
        gl_x=np.ascontiguousarray(gl_x, dtype=np.float64),
        gl_w=np.ascontiguousarray(gl_w, dtype=np.float64),
        panel_nodes=np.ascontiguousarray(p_nodes, dtype=np.float64),
        panel_normals=np.ascontiguousarray(p_norms, dtype=np.float64),
        panel_jacobians=np.ascontiguousarray(p_jac, dtype=np.float64),
        panel_weights=np.ascontiguousarray(p_weights, dtype=np.float64),
        panel_corners=np.ascontiguousarray(p_corners, dtype=np.float64),
        panel_centers=np.ascontiguousarray(p_centers, dtype=np.float64),
        panel_radii=np.ascontiguousarray(p_radii, dtype=np.float64),
        panel_widths=np.ascontiguousarray(p_widths, dtype=np.float64),
        touching_neighbors=tuple(touching),
        metric_anisotropy=aniso,
    )


def _rhombic_dodecahedron_faces() -> np.ndarray:
    """Return the 12 outward-oriented rhombic faces covering the unit sphere."""
    faces: list[np.ndarray] = []
    for axis in range(3):
        a1, a2 = (axis + 1) % 3, (axis + 2) % 3
        for s1 in (-1.0, 1.0):
            for s2 in (-1.0, 1.0):
                c_neg = np.zeros(3)
                c_neg[axis], c_neg[a1], c_neg[a2] = -1.0, s1, s2
                c_pos = c_neg.copy()
                c_pos[axis] = 1.0
                o1 = np.zeros(3)
                o1[a1] = 2.0 * s1
                o2 = np.zeros(3)
                o2[a2] = 2.0 * s2
                n_out = np.zeros(3)
                n_out[a1], n_out[a2] = s1, s2
                v00, v10, v01, v11 = c_neg, o1, o2, c_pos
                if float(np.dot(np.cross(v10 - v00, v01 - v00), n_out)) < 0.0:
                    v10, v01 = v01, v10
                faces.append(np.stack([v00, v10, v01, v11], axis=0))
    return np.stack(faces, axis=0)


def _sample_sphere_mapped_patches(
    panels_per_face_side: int,
    quad_order: int,
    map_unit_sphere: Callable[[np.ndarray], np.ndarray],
) -> np.ndarray:
    """Sample ``12 * m^2`` blind quad patches mapped from the unit sphere."""
    if panels_per_face_side < 1:
        raise ValueError("panels_per_face_side must be >= 1")
    gl_x, _ = leggauss(quad_order)
    gu, gv = np.meshgrid(gl_x, gl_x, indexing="ij")
    u_ref, v_ref = gu.ravel(), gv.ravel()
    faces, m = _rhombic_dodecahedron_faces(), int(panels_per_face_side)
    edges = np.linspace(-1.0, 1.0, m + 1, dtype=np.float64)
    panel_nodes = np.empty(
        (12 * m * m, quad_order * quad_order, 3), dtype=np.float64
    )
    pid = 0
    for f in range(12):
        v00, v10, v01, v11 = faces[f]
        for iu in range(m):
            uu = (
                0.5 * (edges[iu] + edges[iu + 1])
                + 0.5 * (edges[iu + 1] - edges[iu]) * u_ref
            )
            om_u, op_u = 0.5 * (1.0 - uu), 0.5 * (1.0 + uu)
            for iv in range(m):
                vv = (
                    0.5 * (edges[iv] + edges[iv + 1])
                    + 0.5 * (edges[iv + 1] - edges[iv]) * v_ref
                )
                om_v, op_v = 0.5 * (1.0 - vv), 0.5 * (1.0 + vv)
                q_pt = (
                    (om_u * om_v)[:, None] * v00
                    + (op_u * om_v)[:, None] * v10
                    + (om_u * op_v)[:, None] * v01
                    + (op_u * op_v)[:, None] * v11
                )
                panel_nodes[pid] = map_unit_sphere(
                    q_pt / np.linalg.norm(q_pt, axis=-1, keepdims=True)
                )
                pid += 1
    return panel_nodes


def make_sphere_patch_surface(
    panels_per_face_side: int = 2,
    quad_order: int = 10,
    *,
    radius: float = 1.0,
) -> IntrinsicPatchSurface:
    """Build a blind intrinsic-chart 3D sphere surface with ``12 * m^2`` patches."""
    p_nodes = _sample_sphere_mapped_patches(
        panels_per_face_side, quad_order, lambda q: float(radius) * q
    )
    return build_intrinsic_patch_surface(
        p_nodes,
        quad_order,
        name=f"sphere_r{radius:g}_m{panels_per_face_side}_q{quad_order}",
    )


def make_ellipsoid_patch_surface(
    panels_per_face_side: int = 4,
    quad_order: int = 10,
    *,
    axes: tuple[float, float, float] = (1.0, 1.5, 2.5),
) -> IntrinsicPatchSurface:
    """Build a blind intrinsic-chart 3D ellipsoid with semi-axes ``(a, b, c)``."""
    ax = np.asarray(axes, dtype=np.float64)
    if ax.shape != (3,) or np.any(ax <= 0.0):
        raise ValueError(f"axes must be three positive floats, got {axes!r}")
    p_nodes = _sample_sphere_mapped_patches(
        panels_per_face_side, quad_order, lambda q: q * ax[None, :]
    )
    return build_intrinsic_patch_surface(
        p_nodes,
        quad_order,
        name=f"ellipsoid_{axes[0]:g}_{axes[1]:g}_{axes[2]:g}_m{panels_per_face_side}_q{quad_order}",
    )


def make_wavy_torus_patch_surface(
    n_u: int = 20,
    n_v: int = 14,
    quad_order: int = 12,
    *,
    major_radius: float = 1.0,
    minor_radius: float = 0.35,
    wave_amp: float = 0.06,
    wave_m: int = 3,
    wave_n: int = 2,
) -> IntrinsicPatchSurface:
    """Build a blind high-curvature wavy torus patch surface."""
    if n_u < 4 or n_v < 4:
        raise ValueError(f"n_u and n_v must be >= 4, got ({n_u}, {n_v})")
    if (
        minor_radius - abs(wave_amp) <= 0.0
        or minor_radius + abs(wave_amp) >= major_radius
    ):
        raise ValueError("Invalid wavy torus radii/amplitude")
    gl_x, _ = leggauss(quad_order)
    gu, gv = np.meshgrid(gl_x, gl_x, indexing="ij")
    u_ref, v_ref = gu.ravel(), gv.ravel()
    th_e = np.linspace(0.0, 2.0 * math.pi, n_u + 1, dtype=np.float64)
    ph_e = np.linspace(0.0, 2.0 * math.pi, n_v + 1, dtype=np.float64)
    panel_nodes = np.empty((n_u * n_v, quad_order * quad_order, 3), dtype=np.float64)
    pid = 0
    for iu in range(n_u):
        th = (
            0.5 * (th_e[iu] + th_e[iu + 1]) + 0.5 * (th_e[iu + 1] - th_e[iu]) * u_ref
        )
        for iv in range(n_v):
            ph = (
                0.5 * (ph_e[iv] + ph_e[iv + 1])
                + 0.5 * (ph_e[iv + 1] - ph_e[iv]) * v_ref
            )
            r_min = minor_radius + wave_amp * np.cos(wave_m * th + wave_n * ph)
            rho = major_radius + r_min * np.cos(ph)
            panel_nodes[pid] = np.stack(
                [rho * np.cos(th), rho * np.sin(th), r_min * np.sin(ph)], axis=-1
            )
            pid += 1
    return build_intrinsic_patch_surface(
        panel_nodes, quad_order, name=f"wavy_torus_{n_u}x{n_v}_q{quad_order}"
    )


def closest_point_on_patch_batch(
    x_targets: np.ndarray,
    panel_nodes: np.ndarray,
    gl_x: np.ndarray,
    *,
    n_iter: int = 10,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Vectorized active-set projected Gauss--Newton closest point on a patch."""
    xt = np.asarray(x_targets, dtype=np.float64)
    q = len(gl_x)
    gu, gv = np.meshgrid(gl_x, gl_x, indexing="ij")
    idx0 = np.argmin(
        np.sum((xt[:, None, :] - panel_nodes[None, :, :]) ** 2, axis=-1), axis=1
    )
    u, v = gu.ravel()[idx0].copy(), gv.ravel()[idx0].copy()
    y_mat = np.ascontiguousarray(panel_nodes.reshape(q, q * 3))

    def _eval(
        uu: np.ndarray, vv: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        m = len(uu)
        lu, du = lagrange_1d_val_deriv(gl_x, uu)
        lv, dv = lagrange_1d_val_deriv(gl_x, vv)
        tl, tdu = (lu @ y_mat).reshape(m, q, 3), (du @ y_mat).reshape(m, q, 3)
        return (
            np.sum(tl * lv[:, :, None], axis=1),
            np.sum(tdu * lv[:, :, None], axis=1),
            np.sum(tl * dv[:, :, None], axis=1),
        )

    active = np.arange(len(xt), dtype=np.int64)
    for _ in range(n_iter):
        if len(active) == 0:
            break
        ua, va = u[active], v[active]
        y, du_v, dv_v = _eval(ua, va)
        res = y - xt[active]
        g11, g12, g22 = (
            np.sum(du_v * du_v, axis=-1),
            np.sum(du_v * dv_v, axis=-1),
            np.sum(dv_v * dv_v, axis=-1),
        )
        r1, r2 = -np.sum(du_v * res, axis=-1), -np.sum(dv_v * res, axis=-1)
        u_fix = ((ua <= -1.0 + 1e-13) & (r1 < 0.0)) | (
            (ua >= 1.0 - 1e-13) & (r1 > 0.0)
        )
        v_fix = ((va <= -1.0 + 1e-13) & (r2 < 0.0)) | (
            (va >= 1.0 - 1e-13) & (r2 > 0.0)
        )
        det = g11 * g22 - g12 * g12
        sdet = np.where(det > 1e-30, det, 1.0)
        su = np.where(
            u_fix,
            0.0,
            np.where(
                v_fix,
                r1 / np.maximum(g11, 1e-30),
                np.where(det > 1e-30, (g22 * r1 - g12 * r2) / sdet, 0.0),
            ),
        )
        sv = np.where(
            v_fix,
            0.0,
            np.where(
                u_fix,
                r2 / np.maximum(g22, 1e-30),
                np.where(det > 1e-30, (-g12 * r1 + g11 * r2) / sdet, 0.0),
            ),
        )
        u_new, v_new = np.clip(ua + su, -1.0, 1.0), np.clip(va + sv, -1.0, 1.0)
        u[active], v[active] = u_new, v_new
        active = active[np.abs(u_new - ua) + np.abs(v_new - va) >= 1e-13]

    y, du_v, dv_v = _eval(u, v)
    dist = np.linalg.norm(xt - y, axis=-1)
    g11, g12, g22 = (
        np.sum(du_v * du_v, axis=-1),
        np.sum(du_v * dv_v, axis=-1),
        np.sum(dv_v * dv_v, axis=-1),
    )
    smin = np.sqrt(
        np.maximum(
            0.5
            * (
                g11
                + g22
                - np.sqrt(np.maximum(0.0, (g11 - g22) ** 2 + 4.0 * g12 * g12))
            ),
            1e-30,
        )
    )
    return u, v, dist, dist / smin
