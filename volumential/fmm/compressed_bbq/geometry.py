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
    x_c = np.ascontiguousarray(x, dtype=np.float64)
    w_c = np.ascontiguousarray(w, dtype=np.float64)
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
    """Compute 1D barycentric Lagrange interpolation and derivative matrices.

    Parameters
    ----------
    src_nodes:
        Source interpolation nodes of length :math:`q`.
    eval_pts:
        Evaluation coordinates of length :math:`M`.

    Returns
    -------
    tuple[np.ndarray, np.ndarray]
        ``(L, D)`` each of shape ``(M, q)`` where ``L[m, j] = l_j(t_m)`` and
        ``D[m, j] = l_j'(t_m)``.
    """
    x_in = np.ascontiguousarray(src_nodes, dtype=np.float64)
    x, bw, d_nod = _cached_bary_data(x_in.tobytes(), len(x_in))
    t = np.asarray(eval_pts, dtype=np.float64)

    dt = t[:, None] - x[None, :]
    ex = np.abs(dt) < 1e-13
    safe = np.where(ex, 1.0, dt)
    w_over_dt = bw[None, :] / safe
    s0 = np.sum(w_over_dt, axis=1, keepdims=True)
    l_mat = w_over_dt / s0

    inv_dt = 1.0 / safe
    s1 = np.sum(l_mat * inv_dt, axis=1, keepdims=True)
    d_mat = l_mat * (s1 - inv_dt)

    er = np.any(ex, axis=1)
    if np.any(er):
        l_mat[er] = ex[er].astype(np.float64)
        hit_idx = np.argmax(ex[er], axis=1)
        d_mat[er] = d_nod[hit_idx]

    return (
        np.ascontiguousarray(l_mat, dtype=np.float64),
        np.ascontiguousarray(d_mat, dtype=np.float64),
    )


def eval_intrinsic_patch_chart(
    panel_nodes: np.ndarray,
    gl_x: np.ndarray,
    u: np.ndarray,
    v: np.ndarray,
    *,
    return_factors_1d: bool = False,
) -> tuple[np.ndarray, ...]:
    """Evaluate blind patch-native geometry at intrinsic coordinates ``(u, v)``.

    Uses strictly intra-patch separable 1D tensor-product Lagrange
    interpolation and differentiation on :math:`[-1, 1]^2`.
    """
    q = len(gl_x)
    m = len(u)
    y_mat = np.ascontiguousarray(
        np.asarray(panel_nodes, dtype=np.float64).reshape(q, q * 3)
    )
    lu, du = lagrange_1d_val_deriv(gl_x, u)
    lv, dv = lagrange_1d_val_deriv(gl_x, v)

    tmp_l = (lu @ y_mat).reshape(m, q, 3)
    tmp_du = (du @ y_mat).reshape(m, q, 3)
    coords = np.sum(tmp_l * lv[:, :, None], axis=1)
    dy_du = np.sum(tmp_du * lv[:, :, None], axis=1)
    dy_dv = np.sum(tmp_l * dv[:, :, None], axis=1)

    cross = np.cross(dy_du, dy_dv)
    jac = np.linalg.norm(cross, axis=-1)
    nrm = cross / np.maximum(jac[:, None], 1e-30)

    if return_factors_1d:
        return coords, nrm, jac, lu, lv
    return coords, nrm, jac


def eval_intrinsic_patch_chart_batched(
    panels_nodes: np.ndarray,
    lu: np.ndarray,
    du: np.ndarray,
    lv: np.ndarray,
    dv: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Batch-evaluate patch geometry across many patches sharing ``(u, v)``."""
    n_p, q = panels_nodes.shape[0], panels_nodes.shape[1]
    n_b = q * q
    m = lu.shape[0]
    y_mat = np.ascontiguousarray(
        panels_nodes.reshape(n_p, n_b, 3)
        .transpose(1, 0, 2)
        .reshape(n_b, n_p * 3)
    )
    l2d = (lu[:, :, None] * lv[:, None, :]).reshape(m, n_b)
    du2d = (du[:, :, None] * lv[:, None, :]).reshape(m, n_b)
    dv2d = (lu[:, :, None] * dv[:, None, :]).reshape(m, n_b)
    all3 = (np.vstack([l2d, du2d, dv2d]) @ y_mat).reshape(3, m, n_p, 3)
    all3 = all3.transpose(0, 2, 1, 3)
    coords, dy_du, dy_dv = all3[0], all3[1], all3[2]
    cross = np.cross(dy_du, dy_dv)
    jac = np.linalg.norm(cross, axis=-1)
    nrm = cross / np.maximum(jac[..., None], 1e-30)
    return coords, nrm, jac


@dataclass(frozen=True)
class IntrinsicPatchSurface:
    """Closed smooth 3D surface represented as blind intrinsic quad patches.

    Every geometric quantity (normals, Jacobians, quadrature weights, corners,
    metric anisotropy, and touching 1-ring adjacency) is derived strictly from
    each patch's intrinsic :math:`[-1, 1]^2` chart without cross-seam ambient
    polynomial fitting.
    """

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
    """Construct a blind :class:`IntrinsicPatchSurface` from nodal coordinates.

    Derives outward normals, Jacobians, corners, metric anisotropy, and
    touching/close 1-ring adjacency strictly from ``(n_panels, q*q, 3)``.
    """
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
    u_ref = gu.ravel()
    v_ref = gv.ravel()
    w_ref = (gl_w[:, None] * gl_w[None, :]).ravel()

    lu, du = lagrange_1d_val_deriv(gl_x, u_ref)
    lv, dv = lagrange_1d_val_deriv(gl_x, v_ref)
    p_grid = p_nodes.reshape(n_panels, quad_order, quad_order, 3)
    _, p_norms, p_jac = eval_intrinsic_patch_chart_batched(
        p_grid, lu, du, lv, dv
    )
    p_weights = p_jac * w_ref[None, :]

    # Ensure global outward orientation via enclosed volume (1/3 int x.n dS)
    signed_vol = (
        float(np.sum(np.sum(p_nodes * p_norms, axis=-1) * p_weights)) / 3.0
    )
    if signed_vol < 0.0:
        p_grid = np.ascontiguousarray(p_grid[:, :, ::-1, :])
        p_nodes = np.ascontiguousarray(p_grid.reshape(n_panels, n_b, 3))
        _, p_norms, p_jac = eval_intrinsic_patch_chart_batched(
            p_grid, lu, du, lv, dv
        )
        p_weights = p_jac * w_ref[None, :]

    # Compute chart metric anisotropy sqrt(lam_max / lam_min)
    y_mat = np.ascontiguousarray(
        p_nodes.transpose(1, 0, 2).reshape(n_b, n_panels * 3)
    )
    du2d = (du[:, :, None] * lv[:, None, :]).reshape(n_b, n_b)
    dv2d = (lu[:, :, None] * dv[:, None, :]).reshape(n_b, n_b)
    dy_du = (du2d @ y_mat).reshape(n_b, n_panels, 3)
    dy_dv = (dv2d @ y_mat).reshape(n_b, n_panels, 3)
    g11 = np.sum(dy_du * dy_du, axis=-1)
    g12 = np.sum(dy_du * dy_dv, axis=-1)
    g22 = np.sum(dy_dv * dy_dv, axis=-1)
    disc = np.sqrt(np.maximum(0.0, (g11 - g22) ** 2 + 4.0 * g12 * g12))
    lam_max = 0.5 * (g11 + g22 + disc)
    lam_min = np.maximum(0.5 * (g11 + g22 - disc), 1e-30)
    aniso = float(np.sqrt(np.max(lam_max / lam_min)))

    c_u = np.array([-1.0, 1.0, -1.0, 1.0], dtype=np.float64)
    c_v = np.array([-1.0, -1.0, 1.0, 1.0], dtype=np.float64)
    lcu, dcu = lagrange_1d_val_deriv(gl_x, c_u)
    lcv, dcv = lagrange_1d_val_deriv(gl_x, c_v)
    p_corners, _, _ = eval_intrinsic_patch_chart_batched(
        p_grid, lcu, dcu, lcv, dcv
    )

    p_widths = np.sqrt(np.sum(p_weights, axis=1))
    p_centers = np.mean(p_nodes, axis=1)
    r_nodes = np.max(
        np.linalg.norm(p_nodes - p_centers[:, None, :], axis=-1), axis=1
    )
    r_corns = np.max(
        np.linalg.norm(p_corners - p_centers[:, None, :], axis=-1), axis=1
    )
    p_radii = np.maximum(r_nodes, r_corns)

    h_min = float(np.min(p_widths))
    c_dist = np.linalg.norm(
        p_centers[:, None, :] - p_centers[None, :, :], axis=-1
    )
    corner_tol = max(1e-2 * h_min, 1e-6)
    touching: list[tuple[int, ...]] = []
    for i in range(n_panels):
        max_h = np.maximum(p_widths[i], p_widths)
        cand_mask = c_dist[i] <= (
            p_radii[i] + p_radii + max(0.5, near_gap_factor + 0.2) * max_h
        )
        cand_mask[i] = False
        cands = np.flatnonzero(cand_mask)
        nbrs_i: list[int] = []
        ci = p_corners[i]
        for j_np in cands:
            j = int(j_np)
            min_cc = float(
                np.min(
                    np.linalg.norm(
                        ci[:, None, :] - p_corners[j][None, :, :], axis=-1
                    )
                )
            )
            if min_cc <= corner_tol:
                nbrs_i.append(j)
                continue
            gap = float(c_dist[i, j] - p_radii[i] - p_radii[j])
            if gap <= near_gap_factor * max(p_widths[i], p_widths[j]):
                d_nod = float(
                    np.min(
                        np.linalg.norm(
                            p_nodes[i][:, None, :] - p_nodes[j][None, :, :],
                            axis=-1,
                        )
                    )
                )
                if d_nod <= near_gap_factor * max(p_widths[i], p_widths[j]):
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
        a1 = (axis + 1) % 3
        a2 = (axis + 2) % 3
        for s1 in (-1.0, 1.0):
            for s2 in (-1.0, 1.0):
                c_neg = np.zeros(3, dtype=np.float64)
                c_neg[axis] = -1.0
                c_neg[a1] = s1
                c_neg[a2] = s2
                c_pos = c_neg.copy()
                c_pos[axis] = 1.0
                o1 = np.zeros(3, dtype=np.float64)
                o1[a1] = 2.0 * s1
                o2 = np.zeros(3, dtype=np.float64)
                o2[a2] = 2.0 * s2
                n_out = np.zeros(3, dtype=np.float64)
                n_out[a1] = s1
                n_out[a2] = s2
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
    u_ref = gu.ravel()
    v_ref = gv.ravel()

    faces = _rhombic_dodecahedron_faces()
    m = int(panels_per_face_side)
    edges = np.linspace(-1.0, 1.0, m + 1, dtype=np.float64)
    n_panels = 12 * m * m
    n_b = quad_order * quad_order
    panel_nodes = np.empty((n_panels, n_b, 3), dtype=np.float64)

    pid = 0
    for f in range(12):
        v00, v10, v01, v11 = faces[f]
        for iu in range(m):
            u_mid = 0.5 * (edges[iu] + edges[iu + 1])
            u_half = 0.5 * (edges[iu + 1] - edges[iu])
            for iv in range(m):
                v_mid = 0.5 * (edges[iv] + edges[iv + 1])
                v_half = 0.5 * (edges[iv + 1] - edges[iv])
                uu = u_mid + u_half * u_ref
                vv = v_mid + v_half * v_ref
                om_u = 0.5 * (1.0 - uu)
                op_u = 0.5 * (1.0 + uu)
                om_v = 0.5 * (1.0 - vv)
                op_v = 0.5 * (1.0 + vv)
                q_pt = (
                    (om_u * om_v)[:, None] * v00
                    + (op_u * om_v)[:, None] * v10
                    + (om_u * op_v)[:, None] * v01
                    + (op_u * op_v)[:, None] * v11
                )
                q_hat = q_pt / np.linalg.norm(q_pt, axis=-1, keepdims=True)
                panel_nodes[pid] = map_unit_sphere(q_hat)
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
        panels_per_face_side,
        quad_order,
        lambda q_hat: float(radius) * q_hat,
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
        panels_per_face_side,
        quad_order,
        lambda q_hat: q_hat * ax[None, :],
    )
    label = (
        f"ellipsoid_{axes[0]:g}_{axes[1]:g}_{axes[2]:g}"
        f"_m{panels_per_face_side}_q{quad_order}"
    )
    return build_intrinsic_patch_surface(p_nodes, quad_order, name=label)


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
    """Build a blind high-curvature wavy torus patch surface.

    Parameterized by
    :math:`r(\\theta, \\phi) = r_0 + a \\cos(m \\theta + n \\phi)`, then
    discarded after nodal sampling so all subsequent quadrature operates
    strictly on blind patch-native charts.
    """
    if n_u < 4 or n_v < 4:
        raise ValueError(f"n_u and n_v must be >= 4, got ({n_u}, {n_v})")
    if (
        minor_radius - abs(wave_amp) <= 0.0
        or minor_radius + abs(wave_amp) >= major_radius
    ):
        raise ValueError("Invalid wavy torus radii/amplitude")

    gl_x, _ = leggauss(quad_order)
    gu, gv = np.meshgrid(gl_x, gl_x, indexing="ij")
    u_ref = gu.ravel()
    v_ref = gv.ravel()
    th_edges = np.linspace(0.0, 2.0 * math.pi, n_u + 1, dtype=np.float64)
    ph_edges = np.linspace(0.0, 2.0 * math.pi, n_v + 1, dtype=np.float64)

    n_panels = int(n_u * n_v)
    n_b = quad_order * quad_order
    panel_nodes = np.empty((n_panels, n_b, 3), dtype=np.float64)

    pid = 0
    for iu in range(n_u):
        t_mid = 0.5 * (th_edges[iu] + th_edges[iu + 1])
        t_half = 0.5 * (th_edges[iu + 1] - th_edges[iu])
        for iv in range(n_v):
            p_mid = 0.5 * (ph_edges[iv] + ph_edges[iv + 1])
            p_half = 0.5 * (ph_edges[iv + 1] - ph_edges[iv])
            th = t_mid + t_half * u_ref
            ph = p_mid + p_half * v_ref
            r_min = minor_radius + wave_amp * np.cos(wave_m * th + wave_n * ph)
            rho = major_radius + r_min * np.cos(ph)
            panel_nodes[pid] = np.stack(
                [rho * np.cos(th), rho * np.sin(th), r_min * np.sin(ph)],
                axis=-1,
            )
            pid += 1

    return build_intrinsic_patch_surface(
        panel_nodes,
        quad_order,
        name=f"wavy_torus_{n_u}x{n_v}_q{quad_order}",
    )


def closest_point_on_patch_batch(
    x_targets: np.ndarray,
    panel_nodes: np.ndarray,
    gl_x: np.ndarray,
    *,
    n_iter: int = 10,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Vectorized active-set projected Gauss--Newton closest point on a patch.

    Returns ``(u_star, v_star, dist_phys, delta_ref)`` each of length ``m_t``.
    """
    xt = np.asarray(x_targets, dtype=np.float64)
    q = len(gl_x)
    gu, gv = np.meshgrid(gl_x, gl_x, indexing="ij")
    u_grid = gu.ravel()
    v_grid = gv.ravel()
    d2 = np.sum((xt[:, None, :] - panel_nodes[None, :, :]) ** 2, axis=-1)
    idx0 = np.argmin(d2, axis=1)
    u = u_grid[idx0].copy()
    v = v_grid[idx0].copy()
    y_mat = np.ascontiguousarray(panel_nodes.reshape(q, q * 3))

    def _eval_batch(
        uu: np.ndarray, vv: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        m = len(uu)
        lu, du = lagrange_1d_val_deriv(gl_x, uu)
        lv, dv = lagrange_1d_val_deriv(gl_x, vv)
        tmp_l = (lu @ y_mat).reshape(m, q, 3)
        tmp_du = (du @ y_mat).reshape(m, q, 3)
        y_out = np.sum(tmp_l * lv[:, :, None], axis=1)
        du_out = np.sum(tmp_du * lv[:, :, None], axis=1)
        dv_out = np.sum(tmp_l * dv[:, :, None], axis=1)
        return y_out, du_out, dv_out

    active = np.arange(len(xt), dtype=np.int64)
    for _ in range(n_iter):
        if len(active) == 0:
            break
        ua = u[active]
        va = v[active]
        y, du_v, dv_v = _eval_batch(ua, va)
        res = y - xt[active]
        g11 = np.sum(du_v * du_v, axis=-1)
        g12 = np.sum(du_v * dv_v, axis=-1)
        g22 = np.sum(dv_v * dv_v, axis=-1)
        rhs1 = -np.sum(du_v * res, axis=-1)
        rhs2 = -np.sum(dv_v * res, axis=-1)

        u_fix = ((ua <= -1.0 + 1e-13) & (rhs1 < 0.0)) | (
            (ua >= 1.0 - 1e-13) & (rhs1 > 0.0)
        )
        v_fix = ((va <= -1.0 + 1e-13) & (rhs2 < 0.0)) | (
            (va >= 1.0 - 1e-13) & (rhs2 > 0.0)
        )
        det = g11 * g22 - g12 * g12
        safe_det = np.where(det > 1e-30, det, 1.0)
        su_free = np.where(det > 1e-30, (g22 * rhs1 - g12 * rhs2) / safe_det, 0.0)
        sv_free = np.where(det > 1e-30, (-g12 * rhs1 + g11 * rhs2) / safe_det, 0.0)
        su = np.where(
            u_fix, 0.0, np.where(v_fix, rhs1 / np.maximum(g11, 1e-30), su_free)
        )
        sv = np.where(
            v_fix, 0.0, np.where(u_fix, rhs2 / np.maximum(g22, 1e-30), sv_free)
        )
        u_new = np.clip(ua + su, -1.0, 1.0)
        v_new = np.clip(va + sv, -1.0, 1.0)
        step = np.abs(u_new - ua) + np.abs(v_new - va)
        u[active] = u_new
        v[active] = v_new
        active = active[step >= 1e-13]

    y, du_v, dv_v = _eval_batch(u, v)
    dist = np.linalg.norm(xt - y, axis=-1)
    g11 = np.sum(du_v * du_v, axis=-1)
    g12 = np.sum(du_v * dv_v, axis=-1)
    g22 = np.sum(dv_v * dv_v, axis=-1)
    disc = np.maximum(0.0, (g11 - g22) ** 2 + 4.0 * g12 * g12)
    smin = np.sqrt(np.maximum(0.5 * (g11 + g22 - np.sqrt(disc)), 1e-30))
    return u, v, dist, dist / smin
