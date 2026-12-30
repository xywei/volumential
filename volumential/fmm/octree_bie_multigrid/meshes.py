# SPDX-License-Identifier: MIT
"""Curved triangular surface mesh container and benchmark mesh generators."""

from __future__ import annotations

import math
from collections.abc import (
    Callable,
    Sequence,
)
from dataclasses import dataclass

import numpy as np

from volumential.fmm.octree_bie_multigrid.quadrature import _triangle_dunavant_rule


@dataclass(frozen=True)
class TriangularSurfaceMesh:
    """Unstructured curved/projected triangular 3D surface mesh."""

    name: str
    vertices: np.ndarray
    triangles: np.ndarray
    quad_order: int
    ref_uv: np.ndarray
    ref_weights: np.ndarray
    nodes: np.ndarray
    normals: np.ndarray
    quad_weights: np.ndarray
    touching_neighbors: tuple[tuple[int, ...], ...]
    eval_curved_tri: Callable[[int, np.ndarray],
        tuple[np.ndarray, np.ndarray, np.ndarray]]

    @property
    def n_triangles(self) -> int:
        """Number of surface triangles."""
        return int(self.triangles.shape[0])

    @property
    def n_q(self) -> int:
        """Number of quadrature nodes per triangle."""
        return int(self.ref_uv.shape[0])

    @property
    def n_nodes(self) -> int:
        """Total number of surface quadrature nodes."""
        return int(self.nodes.shape[0])

    @property
    def mean_tri_h(self) -> float:
        """Mean characteristic triangle diameter ``sqrt(2 * area_mean)``."""
        return math.sqrt(2.0 * float(np.sum(self.quad_weights))
            / max(self.n_triangles, 1))


def _build_touching_tri_neighbors(triangles: np.ndarray) -> tuple[tuple[int, ...],
    ...]:
    """Return touching (vertex- or edge-sharing) neighbors per triangle."""
    v_to_tris: dict[int, list[int]] = {}
    for t_idx in range(int(triangles.shape[0])):
        for v in triangles[t_idx]:
            v_to_tris.setdefault(int(v), []).append(t_idx)
    return tuple(
        tuple(sorted({nb for v in triangles[t_idx] for nb in v_to_tris[int(v)]}
        - {t_idx}))
        for t_idx in range(int(triangles.shape[0]))
    )


def _eval_curved_tri_with_tangents(
    mesh: TriangularSurfaceMesh, t_idx: int, uv: np.ndarray, *, eps: float = 1e-7
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Return ``(x, n, jac, dx_du, dx_dv)`` on curved triangle ``t_idx``."""
    x0, n0, j0 = mesh.eval_curved_tri(t_idx, uv)
    du, dv = np.array([eps, 0.0]), np.array([0.0, eps])
    dx_du = (mesh.eval_curved_tri(t_idx, uv + du)[0] - mesh.eval_curved_tri(t_idx,
        uv - du)[0]) / (2.0 * eps)
    dx_dv = (mesh.eval_curved_tri(t_idx, uv + dv)[0] - mesh.eval_curved_tri(t_idx,
        uv - dv)[0]) / (2.0 * eps)
    return x0, n0, j0, dx_du, dx_dv


def _orient_unit_sphere_tris_outward(verts: np.ndarray, tris: np.ndarray) -> None:
    """Flip any inward-oriented triangles on the unit sphere in-place."""
    for t_idx in range(tris.shape[0]):
        v0, v1, v2 = verts[tris[t_idx]]
        if float(np.dot(np.cross(v1 - v0, v2 - v0), v0 + v1 + v2)) < 0.0:
            tris[t_idx, 1], tris[t_idx, 2] = tris[t_idx, 2], tris[t_idx, 1]


def _unit_sphere_tri_and_tangents(
    unit_verts: np.ndarray, tris: np.ndarray, t_idx: int, uv: np.ndarray
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Project reference-triangle points radially onto the sphere with tangents."""
    v0, v1, v2 = unit_verts[tris[t_idx]]
    e1, e2 = v1 - v0, v2 - v0
    p = v0[None, :] + uv[:, 0:1] * e1[None, :] + uv[:, 1:2] * e2[None, :]
    r = np.linalg.norm(p, axis=1, keepdims=True)
    q = p / r
    dq_du = (e1[None, :] - q * np.sum(q * e1[None, :], axis=1, keepdims=True)) / r
    dq_dv = (e2[None, :] - q * np.sum(q * e2[None, :], axis=1, keepdims=True)) / r
    return q, dq_du, dq_dv


def _sample_tri_mesh(
    name: str,
    vertices: np.ndarray,
    tris: np.ndarray,
    quad_order: int,
    eval_tri: Callable[[int, np.ndarray], tuple[np.ndarray, np.ndarray, np.ndarray]],
    *,
    ensure_outward_volume: bool = False,
) -> TriangularSurfaceMesh:
    """Sample Dunavant quadrature nodes/normals/weights and pack a mesh."""
    ref_uv, ref_w = _triangle_dunavant_rule(quad_order)
    n_t, n_q = int(tris.shape[0]), int(ref_uv.shape[0])
    nodes, normals = np.empty((n_t * n_q, 3)), np.empty((n_t * n_q, 3))
    weights = np.empty(n_t * n_q)
    for t_idx in range(n_t):
        xt, nt, jt = eval_tri(t_idx, ref_uv)
        sl = slice(t_idx * n_q, (t_idx + 1) * n_q)
        nodes[sl], normals[sl], weights[sl] = xt, nt, jt * ref_w
    eval_fn = eval_tri
    if ensure_outward_volume and float(np.sum(np.sum(nodes * normals,
        axis=1) * weights)) < 0.0:
        normals, orig_eval = -normals, eval_tri

        def _eval_flipped(
            ti: int, uv: np.ndarray
        ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
            p, n, j = orig_eval(ti, uv)
            return p, -n, j

        eval_fn = _eval_flipped
    return TriangularSurfaceMesh(
        name=name, vertices=vertices, triangles=tris, quad_order=quad_order,
        ref_uv=ref_uv, ref_weights=ref_w, nodes=nodes, normals=normals,
        quad_weights=weights, touching_neighbors=_build_touching_tri_neighbors(tris),
        eval_curved_tri=eval_fn,
    )


def _make_ellipsoid_eval(
    unit_verts: np.ndarray, tris: np.ndarray, ax: np.ndarray,
    rot: np.ndarray | None = None
) -> Callable[[int, np.ndarray], tuple[np.ndarray, np.ndarray, np.ndarray]]:
    """Build exact curved triangle evaluator for a radially projected ellipsoid."""
    def _eval_tri(t_idx: int, uv: np.ndarray) -> tuple[np.ndarray, np.ndarray,
        np.ndarray]:
        q, dq_du, dq_dv = _unit_sphere_tri_and_tangents(unit_verts, tris, t_idx, uv)
        x_phys = q * ax[None, :]
        cr = np.cross(dq_du * ax[None, :], dq_dv * ax[None, :])
        jac = np.linalg.norm(cr, axis=1)
        nrm = cr / jac[:, None]
        if rot is not None:
            x_phys, nrm = x_phys @ rot.T, nrm @ rot.T
        return x_phys, nrm, jac

    return _eval_tri


def _make_equilateral_trio(
    base: TriangularSurfaceMesh, radius: float, gap: float, angle_deg: float,
    name: str
) -> TriangularSurfaceMesh:
    """Place three copies of *base* on an equilateral triangle with exact *gap*."""
    circum_r = (2.0 * float(radius) + float(gap)) / math.sqrt(3.0)
    ang0 = math.radians(float(angle_deg))
    return combine_tri_meshes(
        [
            _translate_tri_mesh(
                base,
                np.array([
                    circum_r * math.cos(ang0 + 2.0 * math.pi * k / 3.0),
                    circum_r * math.sin(ang0 + 2.0 * math.pi * k / 3.0),
                    0.0,
                ]),
            )
            for k in range(3)
        ],
        name=name,
    )


def make_icosphere_tri_mesh(
    subdivisions: int = 2,
    *,
    quad_order: int = 4,
    axes: tuple[float, float, float] = (1.0, 1.0, 1.0),
) -> TriangularSurfaceMesh:
    """Build an unstructured subdivided icosphere (or ellipsoid) triangular mesh."""
    phi = 0.5 * (1.0 + math.sqrt(5.0))
    verts = np.array([
        [-1, phi, 0], [1, phi, 0], [-1, -phi, 0], [1, -phi, 0],
        [0, -1, phi], [0, 1, phi], [0, -1, -phi], [0, 1, -phi],
        [phi, 0, -1], [phi, 0, 1], [-phi, 0, -1], [-phi, 0, 1],
    ], dtype=np.float64)
    verts /= np.linalg.norm(verts, axis=1, keepdims=True)
    tris = np.array([
        [0, 11, 5], [0, 5, 1], [0, 1, 7], [0, 7, 10], [0, 10, 11],
        [1, 5, 9], [5, 11, 4], [11, 10, 2], [10, 7, 6], [7, 1, 8],
        [3, 9, 4], [3, 4, 2], [3, 2, 6], [3, 6, 8], [3, 8, 9],
        [4, 9, 5], [2, 4, 11], [6, 2, 10], [8, 6, 7], [9, 8, 1],
    ], dtype=np.int64)
    for _ in range(int(subdivisions)):
        v_list, mid_cache = list(verts), {}

        def _mid(i: int, j: int, _vl: list[np.ndarray] = v_list,
            _mc: dict[tuple[int, int], int] = mid_cache) -> int:
            key = (i, j) if i < j else (j, i)
            if key not in _mc:
                m = 0.5 * (_vl[i] + _vl[j])
                _mc[key] = len(_vl)
                _vl.append(m / np.linalg.norm(m))
            return _mc[key]

        new_tris = []
        for ti_i in range(int(tris.shape[0])):
            ai, bi, ci = (
                int(tris[ti_i, 0]), int(tris[ti_i, 1]), int(tris[ti_i, 2])
            )
            ab, bc, ca = _mid(ai, bi), _mid(bi, ci), _mid(ci, ai)
            new_tris.extend(([ai, ab, ca], [bi, bc, ab], [ci, ca, bc], [ab, bc, ca]))
        verts, tris = np.asarray(v_list, dtype=np.float64), np.asarray(new_tris,
            dtype=np.int64)

    _orient_unit_sphere_tris_outward(verts, tris)
    ax = np.asarray(axes, dtype=np.float64)
    return _sample_tri_mesh(
        f"icosphere_sub{subdivisions}_q{quad_order}_ax{axes[0]:g}_{axes[1]:g}_{axes[2]:g}",
        verts * ax[None, :], tris, quad_order,
        _make_ellipsoid_eval(verts.copy(), tris, ax),
    )


def make_triangulated_wavy_torus_mesh(
    n_u: int = 12,
    n_v: int = 8,
    *,
    quad_order: int = 4,
    major_radius: float = 1.0,
    minor_radius: float = 0.45,
    wave_amp: float = 0.06,
    wave_m: int = 3,
    wave_n: int = 2,
    jitter: float = 0.12,
    seed: int = 7,
) -> TriangularSurfaceMesh:
    """Build an unstructured jittered triangulated wavy torus surface mesh."""
    rng = np.random.default_rng(seed)
    du, dv = 2.0 * math.pi / float(n_u), 2.0 * math.pi / float(n_v)
    u_pts = np.broadcast_to(np.arange(n_u, dtype=np.float64)[:, None] * du,
        (n_u, n_v)).copy()
    v_pts = np.broadcast_to(np.arange(n_v, dtype=np.float64)[None, :] * dv,
        (n_u, n_v)).copy()
    if jitter > 0.0:
        u_pts += rng.uniform(-jitter * du, jitter * du, size=(n_u, n_v))
        v_pts += rng.uniform(-jitter * dv, jitter * dv, size=(n_u, n_v))

    def _torus_map(theta: np.ndarray, phi: np.ndarray) -> tuple[np.ndarray,
        np.ndarray, np.ndarray]:
        ang = wave_m * theta + wave_n * phi
        r_loc = minor_radius + wave_amp * np.cos(ang)
        dr_dt, dr_dp = -wave_amp * wave_m * np.sin(
            ang), -wave_amp * wave_n * np.sin(ang)
        ct, st, cp, sp = np.cos(theta), np.sin(theta), np.cos(phi), np.sin(phi)
        rad = major_radius + r_loc * cp
        drad_dt, drad_dp = dr_dt * cp, dr_dp * cp - r_loc * sp
        return (
            np.column_stack([rad * ct, rad * st, r_loc * sp]),
            np.column_stack([drad_dt * ct - rad * st, drad_dt * st + rad * ct,
            dr_dt * sp]),
            np.column_stack([drad_dp * ct, drad_dp * st, dr_dp * sp + r_loc * cp]),
        )

    verts_3d, _, _ = _torus_map(u_pts.ravel(), v_pts.ravel())
    tri_list, tri_uv_corners = [], []
    for i in range(n_u):
        i_n, uw = (i + 1) % n_u, (2.0 * math.pi if (i + 1) % n_u == 0 else 0.0)
        for j in range(n_v):
            j_n, vw = (j + 1) % n_v, (2.0 * math.pi if (j + 1) % n_v == 0 else 0.0)
            ids = (i * n_v + j, i_n * n_v + j, i_n * n_v + j_n, i * n_v + j_n)
            pts_c = (
                [u_pts[i, j], v_pts[i, j]], [u_pts[i_n, j] + uw, v_pts[i_n, j]],
                [u_pts[i_n, j_n] + uw, v_pts[i_n, j_n] + vw],
                [u_pts[i, j_n], v_pts[i, j_n] + vw],
            )
            for a, b, c in (((0, 1, 2),
                (0, 2, 3)) if (i + j) % 2 == 0 else ((0, 1, 3), (1, 2, 3))):
                tri_list.append([ids[a], ids[b], ids[c]])
                tri_uv_corners.append([pts_c[a], pts_c[b], pts_c[c]])

    tris = np.asarray(tri_list, dtype=np.int64)
    uv_corners = np.asarray(tri_uv_corners, dtype=np.float64)

    def _eval_tri(t_idx: int, uv: np.ndarray) -> tuple[np.ndarray, np.ndarray,
        np.ndarray]:
        c0 = uv_corners[t_idx, 0]
        c1 = uv_corners[t_idx, 1]
        c2 = uv_corners[t_idx, 2]
        e1, e2 = c1 - c0, c2 - c0
        tp = c0[None, :] + uv[:, 0:1] * e1[None, :] + uv[:, 1:2] * e2[None, :]
        pts_3d, dx_dt, dx_dp = _torus_map(tp[:, 0], tp[:, 1])
        cr = np.cross(e2[0] * dx_dt + e2[1] * dx_dp, e1[0] * dx_dt + e1[1] * dx_dp)
        jac = np.linalg.norm(cr, axis=1)
        return pts_3d, cr / jac[:, None], jac

    return _sample_tri_mesh(
        f"tri_wavy_torus_{n_u}x{n_v}_q{quad_order}", verts_3d, tris, quad_order,
        _eval_tri,
        ensure_outward_volume=True,
    )


def _translate_tri_mesh(
    mesh: TriangularSurfaceMesh, shift: np.ndarray, *, name: str | None = None
) -> TriangularSurfaceMesh:
    """Return a rigidly translated copy of a :class:`TriangularSurfaceMesh`."""
    sh, base_eval = np.asarray(shift,
        dtype=np.float64).reshape(3), mesh.eval_curved_tri
    def _eval_shifted(
        ti: int, uv: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        p, n, j = base_eval(ti, uv)
        return p + sh[None, :], n, j

    return TriangularSurfaceMesh(
        name=mesh.name if name is None else name,
        vertices=mesh.vertices + sh[None, :],
        triangles=mesh.triangles.copy(), quad_order=mesh.quad_order,
        ref_uv=mesh.ref_uv, ref_weights=mesh.ref_weights,
        nodes=mesh.nodes + sh[None, :], normals=mesh.normals.copy(),
        quad_weights=mesh.quad_weights.copy(),
        touching_neighbors=mesh.touching_neighbors,
        eval_curved_tri=_eval_shifted,
    )


def combine_tri_meshes(
    meshes: Sequence[TriangularSurfaceMesh], *, name: str = "combined_tri_mesh"
) -> TriangularSurfaceMesh:
    """Combine multiple disjoint :class:`TriangularSurfaceMesh` components."""
    if not meshes:
        raise ValueError("meshes must be non-empty")
    q_order = meshes[0].quad_order
    if any(m.quad_order != q_order for m in meshes[1:]):
        raise ValueError("All meshes must share the same quad_order")
    tris_list, touch_list, tri_bounds = [], [], [0]
    v_off = t_off = 0
    for m in meshes:
        tris_list.append(m.triangles + v_off)
        touch_list.extend(tuple(int(j
            + t_off) for j in nb) for nb in m.touching_neighbors)
        v_off += int(m.vertices.shape[0])
        t_off += m.n_triangles
        tri_bounds.append(t_off)
    bounds_arr = np.asarray(tri_bounds, dtype=np.int64)
    eval_fns = tuple(m.eval_curved_tri for m in meshes)
    def _eval_combined(
        ti: int, uv: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        c = int(np.searchsorted(bounds_arr, ti, side="right")) - 1
        return eval_fns[c](ti - int(bounds_arr[c]), uv)

    return TriangularSurfaceMesh(
        name=name, vertices=np.vstack([m.vertices for m in meshes]),
        triangles=np.vstack(tris_list), quad_order=q_order,
        ref_uv=meshes[0].ref_uv, ref_weights=meshes[0].ref_weights,
        nodes=np.vstack([m.nodes for m in meshes]),
        normals=np.vstack([m.normals for m in meshes]),
        quad_weights=np.concatenate([m.quad_weights for m in meshes]),
        touching_neighbors=tuple(touch_list),
        eval_curved_tri=_eval_combined,
    )


def make_two_spheres_tri_mesh(
    gap: float = 1e-2, *, subdivisions: int = 2, quad_order: int = 4,
    radius: float = 1.0
) -> TriangularSurfaceMesh:
    """Build two close-to-touching curved spheres with exact surface *gap*."""
    if gap <= 0.0:
        raise ValueError(f"gap must be > 0, got {gap!r}")
    base = make_icosphere_tri_mesh(subdivisions=subdivisions, quad_order=quad_order,
        axes=(radius, radius, radius))
    dz = radius + 0.5 * float(gap)
    return combine_tri_meshes(
        [_translate_tri_mesh(base, np.array([0.0, 0.0, -dz])),
        _translate_tri_mesh(base, np.array([0.0, 0.0, +dz]))],
        name=f"two_spheres_gap{gap:g}_sub{subdivisions}_q{quad_order}",
    )


def make_two_wavy_tori_tri_mesh(
    gap: float = 1e-2,
    *,
    n_u: int = 12,
    n_v: int = 8,
    quad_order: int = 4,
    major_radius: float = 1.0,
    minor_radius: float = 0.40,
    wave_amp: float = 0.04,
) -> TriangularSurfaceMesh:
    """Build two close-to-touching stacked curved wavy tori separated by *gap*."""
    if gap <= 0.0:
        raise ValueError(f"gap must be > 0, got {gap!r}")
    base = make_triangulated_wavy_torus_mesh(
        n_u=n_u, n_v=n_v, quad_order=quad_order, major_radius=major_radius,
        minor_radius=minor_radius, wave_amp=wave_amp, jitter=0.08,
    )
    dz = float(minor_radius + wave_amp) + 0.5 * float(gap)
    return combine_tri_meshes(
        [_translate_tri_mesh(base, np.array([0.0, 0.0, -dz])),
        _translate_tri_mesh(base, np.array([0.0, 0.0, +dz]))],
        name=f"two_wavy_tori_gap{gap:g}_{n_u}x{n_v}_q{quad_order}",
    )


def _build_ring_unit_sphere_triangulation(n_z: int,
    n_theta: int) -> tuple[np.ndarray, np.ndarray]:
    """Build outward-oriented unit-sphere triangulation with ``n_z`` bands."""
    if n_z < 3 or n_theta < 4:
        raise ValueError("n_z >= 3 and n_theta >= 4 are required")
    s_grid = np.linspace(0.0, 1.0, n_z + 1)
    z_vals = np.clip(0.65 * np.cos(math.pi * s_grid) + 0.35 * (1.0 - 2.0 * s_grid),
        -1.0, 1.0)
    z_vals[0], z_vals[-1] = 1.0, -1.0
    verts_l = [np.array([0.0, 0.0, 1.0])]
    for k in range(1, n_z):
        zk, rk = float(z_vals[k]), math.sqrt(max(1.0 - float(z_vals[k]) ** 2, 0.0))
        phi_off = (math.pi / n_theta) if (k % 2 == 1) else 0.0
        for j in range(n_theta):
            phi = phi_off + 2.0 * math.pi * j / n_theta
            verts_l.append(np.array([rk * math.cos(phi), rk * math.sin(phi), zk]))
    verts_l.append(np.array([0.0, 0.0, -1.0]))
    verts, south_id = np.asarray(verts_l, dtype=np.float64), len(verts_l) - 1
    def _rid(band: int, j: int) -> int:
        return 1 + (band - 1) * n_theta + (j % n_theta)

    tris_l = [[0, _rid(1, j), _rid(1, j + 1)] for j in range(n_theta)]
    for k in range(1, n_z - 1):
        for j in range(n_theta):
            a0, a1 = _rid(k, j), _rid(k, j + 1)
            b0, b1 = _rid(k + 1, j), _rid(k + 1, j + 1)
            tris_l.extend(([a0, b0, a1],
                [a1, b0, b1]) if k % 2 == 1 else ([a0, b0, b1], [a0, b1, a1]))
    tris_l.extend([south_id, _rid(n_z - 1, j + 1),
        _rid(n_z - 1, j)] for j in range(n_theta))
    tris = np.asarray(tris_l, dtype=np.int64)
    _orient_unit_sphere_tris_outward(verts, tris)
    return verts, tris


def make_prolate_spheroid_tri_mesh(
    aspect_ratio: float = 30.0,
    *,
    n_z: int | None = None,
    n_theta: int = 12,
    quad_order: int = 4,
    half_length: float = 1.0,
    tilt_deg: float = 0.0,
) -> TriangularSurfaceMesh:
    """Build a well-proportioned curved triangular prolate spheroid mesh."""
    if aspect_ratio < 1.0:
        raise ValueError(f"aspect_ratio must be >= 1, got {aspect_ratio!r}")
    c_len, a_rad = float(half_length), float(half_length) / float(aspect_ratio)
    nz = max(12,
        min(64,
        round(4.0 * math.sqrt(float(aspect_ratio))
        + 8.0))) if n_z is None else int(n_z)
    unit_verts, tris = _build_ring_unit_sphere_triangulation(nz, int(n_theta))
    ax = np.array([a_rad, a_rad, c_len], dtype=np.float64)
    rot: np.ndarray | None = None
    if abs(float(tilt_deg)) > 0.0:
        ang = math.radians(float(tilt_deg))
        k_ax = np.array([1.0, 0.7, 0.0]) / math.hypot(1.0, 0.7)
        kx, ky, kz = float(k_ax[0]), float(k_ax[1]), float(k_ax[2])
        k_mat = np.array([[0.0, -kz, ky], [kz, 0.0, -kx], [-ky, kx, 0.0]])
        rot = np.eye(3) + math.sin(ang) * k_mat + (2.0
            * math.sin(0.5 * ang) ** 2) * (k_mat @ k_mat)
    phys_verts = (unit_verts * ax[None,
        :]) @ rot.T if rot is not None else unit_verts * ax[None, :]
    return _sample_tri_mesh(
        f"prolate_spheroid_ar{aspect_ratio:g}_{nz}x{n_theta}_q{quad_order}",
        phys_verts, tris, quad_order,
        _make_ellipsoid_eval(unit_verts, tris, ax, rot),
    )


def make_twisted_ribbon_tri_mesh(
    *,
    length_to_width: float = 30.0,
    width_to_thickness: float = 10.0,
    bend: float = 0.25,
    twist_rad: float = 0.75 * math.pi,
    n_z: int = 36,
    n_theta: int = 12,
    quad_order: int = 4,
    half_length: float = 1.0,
) -> TriangularSurfaceMesh:
    """Build a smooth closed bent & twisted non-circular flat ribbon mesh."""
    c_len = float(half_length)
    a_w, b_t = c_len / float(length_to_width), c_len / (float(length_to_width)
        * float(width_to_thickness))
    unit_verts, tris = _build_ring_unit_sphere_triangulation(int(n_z), int(n_theta))

    def _map_and_jac(q: np.ndarray, dq_du: np.ndarray,
        dq_dv: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        x0, y0, z0, qz = a_w * q[:, 0], b_t * q[:, 1], c_len * q[:, 2], q[:, 2]
        cp, sp = np.cos(twist_rad * qz), np.sin(twist_rad * qz)
        pts_3d = np.column_stack([
            x0 * cp - y0 * sp + bend * c_len * np.cos(0.5 * math.pi * qz),
            x0 * sp + y0 * cp + 0.35 * bend * c_len * np.sin(math.pi * qz),
            z0,
        ])
        dx1_z = twist_rad * (-x0 * sp - y0
            * cp) - 0.5 * math.pi * bend * c_len * np.sin(0.5 * math.pi * qz)
        dy1_z = twist_rad * (x0 * cp - y0
            * sp) + 0.35 * math.pi * bend * c_len * np.cos(math.pi * qz)
        def _dphi(dq: np.ndarray) -> np.ndarray:
            return np.column_stack([
                a_w * cp * dq[:, 0] - b_t * sp * dq[:, 1] + dx1_z * dq[:, 2],
                a_w * sp * dq[:, 0] + b_t * cp * dq[:, 1] + dy1_z * dq[:, 2],
                c_len * dq[:, 2],
            ])

        return pts_3d, _dphi(dq_du), _dphi(dq_dv)

    def _eval_tri(t_idx: int, uv: np.ndarray) -> tuple[np.ndarray, np.ndarray,
        np.ndarray]:
        q, dq_du, dq_dv = _unit_sphere_tri_and_tangents(unit_verts, tris, t_idx, uv)
        x_phys, dx_du, dx_dv = _map_and_jac(q, dq_du, dq_dv)
        cr = np.cross(dx_du, dx_dv)
        jac = np.linalg.norm(cr, axis=1)
        return x_phys, cr / jac[:, None], jac

    z0 = np.zeros_like(unit_verts)
    return _sample_tri_mesh(
        f"twisted_ribbon_{length_to_width:g}x{width_to_thickness:g}_{n_z}x{n_theta}_q{quad_order}",
        _map_and_jac(unit_verts, z0, z0)[0], tris, quad_order, _eval_tri,
    )


def make_two_fiber_bundle_tri_mesh(
    *,
    aspect_ratio: float = 30.0,
    gap: float = 1e-2,
    n_z: int = 28,
    n_theta: int = 10,
    quad_order: int = 4,
    half_length: float = 1.0,
) -> TriangularSurfaceMesh:
    """Build a 2-fiber close-to-touching slender prolate bundle mesh."""
    if gap <= 0.0:
        raise ValueError(f"gap must be > 0, got {gap!r}")
    fiber = make_prolate_spheroid_tri_mesh(
        aspect_ratio=aspect_ratio, n_z=n_z, n_theta=n_theta, quad_order=quad_order,
        half_length=half_length
    )
    dx = float(half_length) / float(aspect_ratio) + 0.5 * float(gap)
    return combine_tri_meshes(
        [_translate_tri_mesh(fiber, np.array([-dx, 0.0, 0.0])),
        _translate_tri_mesh(fiber, np.array([+dx, 0.0, 0.0]))],
        name=f"two_fiber_bundle_ar{aspect_ratio:g}_gap{gap:g}_{n_z}x{n_theta}_q{quad_order}",
    )


def make_three_spheres_tri_mesh(
    gap: float = 1e-2,
    *,
    subdivisions: int = 2,
    quad_order: int = 4,
    radius: float = 1.0,
    angle_deg: float = 17.0,
) -> TriangularSurfaceMesh:
    """Build three close-to-touching curved spheres in an equilateral trio."""
    if gap <= 0.0:
        raise ValueError(f"gap must be > 0, got {gap!r}")
    if radius <= 0.0:
        raise ValueError(f"radius must be > 0, got {radius!r}")
    base = make_icosphere_tri_mesh(subdivisions=subdivisions, quad_order=quad_order,
        axes=(radius, radius, radius))
    return _make_equilateral_trio(base, radius, gap, angle_deg,
        f"three_spheres_gap{gap:g}_sub{subdivisions}_q{quad_order}")


def make_concentric_shells_tri_mesh(
    radii: Sequence[float] = (1.0, 1.02, 1.04),
    *,
    subdivisions: int = 2,
    quad_order: int = 4,
    axes_scale: tuple[float, float, float] = (1.0, 1.0, 1.0),
) -> TriangularSurfaceMesh:
    """Build concentric nested curved shells sharing identical outward normals."""
    r_vals = [float(r) for r in radii]
    if len(r_vals) < 2:
        raise ValueError(f"radii must specify at least 2 shells, got {radii!r}")
    if any(r <= 0.0 for r in r_vals) or len(set(r_vals)) != len(r_vals):
        raise ValueError(f"radii must be distinct positive floats, got {radii!r}")
    ax0, ax1, ax2 = (float(a) for a in axes_scale)
    if ax0 <= 0.0 or ax1 <= 0.0 or ax2 <= 0.0:
        raise ValueError(f"axes_scale entries must be > 0, got {axes_scale!r}")
    return combine_tri_meshes(
        [make_icosphere_tri_mesh(subdivisions=subdivisions, quad_order=quad_order,
        axes=(r * ax0, r * ax1, r * ax2)) for r in r_vals],
        name=(
            f"concentric_shells_{'_'.join(f'{r:g}' for r in r_vals)}"
            f"_sub{subdivisions}_q{quad_order}"
        ),
    )


def make_three_fiber_bundle_tri_mesh(
    *,
    aspect_ratio: float = 30.0,
    gap: float = 1e-2,
    n_z: int = 20,
    n_theta: int = 8,
    quad_order: int = 4,
    half_length: float = 1.0,
    angle_deg: float = 17.0,
) -> TriangularSurfaceMesh:
    """Build a 3-fiber close-to-touching slender bundle in an equilateral trio."""
    if gap <= 0.0:
        raise ValueError(f"gap must be > 0, got {gap!r}")
    if aspect_ratio < 1.0:
        raise ValueError(f"aspect_ratio must be >= 1, got {aspect_ratio!r}")
    fiber = make_prolate_spheroid_tri_mesh(
        aspect_ratio=aspect_ratio, n_z=n_z, n_theta=n_theta, quad_order=quad_order,
        half_length=half_length
    )
    return _make_equilateral_trio(
        fiber, float(half_length) / float(aspect_ratio), gap, angle_deg,
        f"three_fiber_bundle_ar{aspect_ratio:g}_gap{gap:g}_{n_z}x{n_theta}_q{quad_order}",
    )


def make_perforated_plate_tri_mesh(
    *,
    n_holes_x: int = 4,
    n_holes_y: int = 4,
    plate_width: float = 2.0,
    plate_height: float = 2.0,
    thickness: float = 0.06,
    hole_radius_ratio: float = 0.34,
    quad_order: int = 4,
    closed: bool = True,
) -> TriangularSurfaceMesh:
    """Build a triangulated thin perforated plate with ``nx*ny`` through-holes."""
    nx, ny = int(n_holes_x), int(n_holes_y)
    w_p, h_p, t_p, r_rat = float(plate_width), float(plate_height), float(
        thickness), float(hole_radius_ratio)
    if nx < 1 or ny < 1:
        raise ValueError(f"n_holes_x and n_holes_y must be >= 1, got ({nx}, {ny})")
    if w_p <= 0.0 or h_p <= 0.0 or (closed and t_p <= 0.0):
        raise ValueError(f"plate dimensions and thickness must be > 0, got {t_p!r}")
    if not (0.05 <= r_rat <= 0.45):
        raise ValueError(f"hole_radius_ratio must be in [0.05, 0.45], got {r_rat!r}")

    dx, dy, r_hole = w_p / nx, h_p / ny, r_rat * min(w_p / nx, h_p / ny)
    z_top, z_bot = (0.5 * t_p if closed else 0.0), -0.5 * t_p
    verts_l: list[tuple[float, float, float]] = []
    grid_id: tuple[dict[tuple[int, int], int], dict[tuple[int, int], int]] = ({}, {})

    def _get_gv(gx: int, gy: int, top: bool) -> int:
        tbl = grid_id[0 if top else 1]
        if (gx, gy) not in tbl:
            tbl[(gx, gy)] = len(verts_l)
            verts_l.append((-0.5 * w_p + 0.5 * gx * dx, -0.5 * h_p + 0.5 * gy * dy,
                z_top if top else z_bot))
        return tbl[(gx, gy)]

    tris_l: list[tuple[int, int, int]] = []
    outer_ccw = ((2, 1), (2, 2), (1, 2), (0, 2), (0, 1), (0, 0), (1, 0), (2, 0))
    angles = [k * (0.25 * math.pi) for k in range(8)]

    def _add_ring(cx: float, cy: float, z: float) -> list[int]:
        base = len(verts_l)
        verts_l.extend((cx + r_hole * math.cos(a), cy + r_hole * math.sin(a),
            z) for a in angles)
        return list(range(base, base + 8))

    for ix in range(nx):
        cx = -0.5 * w_p + (ix + 0.5) * dx
        for iy in range(ny):
            cy = -0.5 * h_p + (iy + 0.5) * dy
            o_top, i_top = [_get_gv(2 * ix + ox, 2 * iy + oy, True) for ox,
                oy in outer_ccw], _add_ring(cx, cy, z_top)
            for k in range(8):
                kn = (k + 1) % 8
                tris_l.extend(((i_top[k], o_top[k], o_top[kn]),
                    (i_top[k], o_top[kn], i_top[kn])))
            if closed:
                o_bot, i_bot = [_get_gv(2 * ix + ox, 2 * iy + oy, False) for ox,
                    oy in outer_ccw], _add_ring(cx, cy, z_bot)
                for k in range(8):
                    kn = (k + 1) % 8
                    tris_l.extend((
                        (i_bot[k], o_bot[kn], o_bot[k]),
                        (i_bot[k], i_bot[kn], o_bot[kn]),
                        (i_top[k], i_top[kn], i_bot[kn]),
                        (i_top[k], i_bot[kn], i_bot[k]),
                    ))

    if closed:
        perim = (
            [(gx, 0) for gx in range(2 * nx)] + [(2 * nx,
            gy) for gy in range(2 * ny)]
            + [(gx, 2 * ny) for gx in range(2 * nx, 0, -1)] + [(0,
            gy) for gy in range(2 * ny, 0, -1)]
        )
        for idx_p, ga in enumerate(perim):
            gb = perim[(idx_p + 1) % len(perim)]
            ta, tb, ba, bb = grid_id[0][ga], grid_id[0][gb], grid_id[1][
                ga], grid_id[1][gb]
            tris_l.extend(((ta, ba, bb), (ta, bb, tb)))

    verts, tris = np.asarray(verts_l, dtype=np.float64), np.asarray(tris_l,
        dtype=np.int64)
    v0_all = verts[tris[:, 0]]
    e1_all, e2_all = verts[tris[:, 1]] - v0_all, verts[tris[:, 2]] - v0_all
    cr_all = np.cross(e1_all, e2_all)
    jac_all = np.linalg.norm(cr_all, axis=1)
    nrm_all = cr_all / np.maximum(jac_all[:, None], 1e-30)

    def _eval_tri(tri_idx: int, uv: np.ndarray) -> tuple[np.ndarray, np.ndarray,
        np.ndarray]:
        x = v0_all[tri_idx : tri_idx + 1] + uv[:,
            0:1] * e1_all[tri_idx : tri_idx + 1] + uv[:,
            1:2] * e2_all[tri_idx : tri_idx + 1]
        return x, np.repeat(nrm_all[tri_idx : tri_idx + 1], uv.shape[0],
            axis=0), np.full(uv.shape[0], float(jac_all[tri_idx]))

    return _sample_tri_mesh(
        f"perforated_plate_{nx}x{ny}_"
        f"{'closed' if closed else 'open'}_t{t_p:g}_q{quad_order}",
        verts, tris, quad_order, _eval_tri,
    )
