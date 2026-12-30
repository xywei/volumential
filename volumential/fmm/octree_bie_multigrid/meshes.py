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
    """Unstructured curved/projected triangular 3D surface mesh.

    Stores triangle vertices, connectivity, exact smooth surface projection
    callable, quadrature nodes, outward unit normals, area weights, and
    touching-triangle adjacency lists.
    """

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
    eval_curved_tri: Callable[
        [int, np.ndarray], tuple[np.ndarray, np.ndarray, np.ndarray]
    ]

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
        area = float(np.sum(self.quad_weights))
        return math.sqrt(2.0 * area / max(self.n_triangles, 1))


def _build_touching_tri_neighbors(
    triangles: np.ndarray,
) -> tuple[tuple[int, ...], ...]:
    """Return touching (vertex- or edge-sharing) neighbors per triangle."""
    n_tri = int(triangles.shape[0])
    v_to_tris: dict[int, list[int]] = {}
    for t_idx in range(n_tri):
        for v in triangles[t_idx]:
            v_to_tris.setdefault(int(v), []).append(t_idx)
    neigh: list[tuple[int, ...]] = []
    for t_idx in range(n_tri):
        s: set[int] = set()
        for v in triangles[t_idx]:
            s.update(v_to_tris[int(v)])
        s.discard(t_idx)
        neigh.append(tuple(sorted(s)))
    return tuple(neigh)


def _eval_curved_tri_with_tangents(
    mesh: TriangularSurfaceMesh,
    t_idx: int,
    uv: np.ndarray,
    *,
    eps: float = 1e-7,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Return ``(x, n, jac, dx_du, dx_dv)`` on curved triangle ``t_idx``."""
    x0, n0, j0 = mesh.eval_curved_tri(t_idx, uv)
    uv_up = uv.copy()
    uv_um = uv.copy()
    uv_vp = uv.copy()
    uv_vm = uv.copy()
    uv_up[:, 0] += eps
    uv_um[:, 0] -= eps
    uv_vp[:, 1] += eps
    uv_vm[:, 1] -= eps
    xp_u, _, _ = mesh.eval_curved_tri(t_idx, uv_up)
    xm_u, _, _ = mesh.eval_curved_tri(t_idx, uv_um)
    xp_v, _, _ = mesh.eval_curved_tri(t_idx, uv_vp)
    xm_v, _, _ = mesh.eval_curved_tri(t_idx, uv_vm)
    dx_du = (xp_u - xm_u) / (2.0 * eps)
    dx_dv = (xp_v - xm_v) / (2.0 * eps)
    return x0, n0, j0, dx_du, dx_dv


def make_icosphere_tri_mesh(
    subdivisions: int = 2,
    *,
    quad_order: int = 4,
    axes: tuple[float, float, float] = (1.0, 1.0, 1.0),
) -> TriangularSurfaceMesh:
    """Build an unstructured subdivided icosphere (or ellipsoid) triangular mesh.

    Projects every quadrature point radially onto the exact ellipsoid surface
    ``(x/a)^2 + (y/b)^2 + (z/c)^2 = 1`` with exact analytic surface Jacobian
    and outward unit normal, giving high-order geometric accuracy.
    """
    phi = 0.5 * (1.0 + math.sqrt(5.0))
    verts = np.array(
        [
            [-1, phi, 0],
            [1, phi, 0],
            [-1, -phi, 0],
            [1, -phi, 0],
            [0, -1, phi],
            [0, 1, phi],
            [0, -1, -phi],
            [0, 1, -phi],
            [phi, 0, -1],
            [phi, 0, 1],
            [-phi, 0, -1],
            [-phi, 0, 1],
        ],
        dtype=np.float64,
    )
    verts /= np.linalg.norm(verts, axis=1, keepdims=True)
    tris = np.array(
        [
            [0, 11, 5],
            [0, 5, 1],
            [0, 1, 7],
            [0, 7, 10],
            [0, 10, 11],
            [1, 5, 9],
            [5, 11, 4],
            [11, 10, 2],
            [10, 7, 6],
            [7, 1, 8],
            [3, 9, 4],
            [3, 4, 2],
            [3, 2, 6],
            [3, 6, 8],
            [3, 8, 9],
            [4, 9, 5],
            [2, 4, 11],
            [6, 2, 10],
            [8, 6, 7],
            [9, 8, 1],
        ],
        dtype=np.int64,
    )

    for _ in range(int(subdivisions)):
        v_list = list(verts)
        mid_cache: dict[tuple[int, int], int] = {}

        def _mid(
            i: int,
            j: int,
            _v_list: list[np.ndarray] = v_list,
            _mid_cache: dict[tuple[int, int], int] = mid_cache,
        ) -> int:
            key = (i, j) if i < j else (j, i)
            if key not in _mid_cache:
                m = 0.5 * (_v_list[i] + _v_list[j])
                m = m / np.linalg.norm(m)
                _mid_cache[key] = len(_v_list)
                _v_list.append(m)
            return _mid_cache[key]

        new_tris: list[list[int]] = []
        for a, b, c in tris:
            ab = _mid(int(a), int(b))
            bc = _mid(int(b), int(c))
            ca = _mid(int(c), int(a))
            new_tris.append([int(a), ab, ca])
            new_tris.append([int(b), bc, ab])
            new_tris.append([int(c), ca, bc])
            new_tris.append([ab, bc, ca])
        verts = np.asarray(v_list, dtype=np.float64)
        tris = np.asarray(new_tris, dtype=np.int64)

    # Ensure every triangle is oriented outward
    for t_idx in range(tris.shape[0]):
        v0, v1, v2 = verts[tris[t_idx]]
        if float(np.dot(np.cross(v1 - v0, v2 - v0), v0 + v1 + v2)) < 0.0:
            tris[t_idx, 1], tris[t_idx, 2] = tris[t_idx, 2], tris[t_idx, 1]

    ax = np.asarray(axes, dtype=np.float64)
    unit_verts = verts.copy()
    phys_verts = verts * ax[None, :]

    def _eval_tri(
        t_idx: int, uv: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        v0, v1, v2 = unit_verts[tris[t_idx]]
        e1 = v1 - v0
        e2 = v2 - v0
        u = uv[:, 0:1]
        v = uv[:, 1:2]
        p = v0[None, :] + u * e1[None, :] + v * e2[None, :]
        r = np.linalg.norm(p, axis=1, keepdims=True)
        q = p / r
        # Exact tangent derivatives d(q)/du, d(q)/dv on unit sphere, then scale by ax
        dq_du = (
            e1[None, :] - q * np.sum(q * e1[None, :], axis=1, keepdims=True)
        ) / r
        dq_dv = (
            e2[None, :] - q * np.sum(q * e2[None, :], axis=1, keepdims=True)
        ) / r
        x_phys = q * ax[None, :]
        dx_du = dq_du * ax[None, :]
        dx_dv = dq_dv * ax[None, :]
        cr = np.cross(dx_du, dx_dv)
        jac = np.linalg.norm(cr, axis=1)
        nrm = cr / jac[:, None]
        return x_phys, nrm, jac

    ref_uv, ref_w = _triangle_dunavant_rule(quad_order)
    n_t = tris.shape[0]
    n_q = ref_uv.shape[0]
    nodes = np.empty((n_t * n_q, 3), dtype=np.float64)
    normals = np.empty((n_t * n_q, 3), dtype=np.float64)
    weights = np.empty(n_t * n_q, dtype=np.float64)
    for t_idx in range(n_t):
        x_t, n_t_arr, j_t = _eval_tri(t_idx, ref_uv)
        sl = slice(t_idx * n_q, (t_idx + 1) * n_q)
        nodes[sl] = x_t
        normals[sl] = n_t_arr
        weights[sl] = j_t * ref_w

    return TriangularSurfaceMesh(
        name=f"icosphere_sub{subdivisions}_q{quad_order}_ax{axes[0]:g}_{axes[1]:g}_{axes[2]:g}",
        vertices=phys_verts,
        triangles=tris,
        quad_order=quad_order,
        ref_uv=ref_uv,
        ref_weights=ref_w,
        nodes=nodes,
        normals=normals,
        quad_weights=weights,
        touching_neighbors=_build_touching_tri_neighbors(tris),
        eval_curved_tri=_eval_tri,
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
    """Build an unstructured jittered triangulated wavy torus surface mesh.

    Evaluates exact analytic surface coordinates, normals, and Jacobians on
    each parameter-space triangle so the triangulated surface is smooth to
    machine precision while having non-uniform unstructured triangle shapes.
    """
    rng = np.random.default_rng(seed)
    du = 2.0 * math.pi / float(n_u)
    dv = 2.0 * math.pi / float(n_v)
    u_grid = np.arange(n_u, dtype=np.float64)[:, None] * du
    v_grid = np.arange(n_v, dtype=np.float64)[None, :] * dv
    u_pts = np.broadcast_to(u_grid, (n_u, n_v)).copy()
    v_pts = np.broadcast_to(v_grid, (n_u, n_v)).copy()
    if jitter > 0.0:
        u_pts += rng.uniform(-jitter * du, jitter * du, size=(n_u, n_v))
        v_pts += rng.uniform(-jitter * dv, jitter * dv, size=(n_u, n_v))

    def _torus_map(
        theta: np.ndarray, phi: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        r_loc = minor_radius + wave_amp * np.cos(wave_m * theta + wave_n * phi)
        dr_dt = -wave_amp * wave_m * np.sin(wave_m * theta + wave_n * phi)
        dr_dp = -wave_amp * wave_n * np.sin(wave_m * theta + wave_n * phi)

        ct, st = np.cos(theta), np.sin(theta)
        cp, sp = np.cos(phi), np.sin(phi)
        rad = major_radius + r_loc * cp
        drad_dt = dr_dt * cp
        drad_dp = dr_dp * cp - r_loc * sp

        x = rad * ct
        y = rad * st
        z = r_loc * sp
        pts_3d = np.column_stack([x, y, z])

        dx_dt = np.column_stack(
            [drad_dt * ct - rad * st, drad_dt * st + rad * ct, dr_dt * sp]
        )
        dx_dp = np.column_stack(
            [drad_dp * ct, drad_dp * st, dr_dp * sp + r_loc * cp]
        )
        return pts_3d, dx_dt, dx_dp

    verts_uv = np.column_stack([u_pts.ravel(), v_pts.ravel()])
    verts_3d, _, _ = _torus_map(verts_uv[:, 0], verts_uv[:, 1])

    # Alternating-diagonal triangles with per-triangle periodic wrap shifts
    tri_list: list[list[int]] = []
    tri_uv_corners: list[np.ndarray] = []
    for i in range(n_u):
        i_next = (i + 1) % n_u
        u_wrap = 2.0 * math.pi if i_next == 0 else 0.0
        for j in range(n_v):
            j_next = (j + 1) % n_v
            v_wrap = 2.0 * math.pi if j_next == 0 else 0.0
            i00 = i * n_v + j
            i10 = i_next * n_v + j
            i11 = i_next * n_v + j_next
            i01 = i * n_v + j_next
            p00 = np.array([u_pts[i, j], v_pts[i, j]])
            p10 = np.array([u_pts[i_next, j] + u_wrap, v_pts[i_next, j]])
            p11 = np.array(
                [u_pts[i_next, j_next] + u_wrap, v_pts[i_next, j_next] + v_wrap]
            )
            p01 = np.array([u_pts[i, j_next], v_pts[i, j_next] + v_wrap])
            if (i + j) % 2 == 0:
                tri_list.append([i00, i10, i11])
                tri_uv_corners.append(np.vstack([p00, p10, p11]))
                tri_list.append([i00, i11, i01])
                tri_uv_corners.append(np.vstack([p00, p11, p01]))
            else:
                tri_list.append([i00, i10, i01])
                tri_uv_corners.append(np.vstack([p00, p10, p01]))
                tri_list.append([i10, i11, i01])
                tri_uv_corners.append(np.vstack([p10, p11, p01]))

    tris = np.asarray(tri_list, dtype=np.int64)
    uv_corners = np.asarray(tri_uv_corners, dtype=np.float64)

    def _eval_tri(
        t_idx: int, uv: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        c0, c1, c2 = uv_corners[t_idx]
        e1 = c1 - c0
        e2 = c2 - c0
        tp = c0[None, :] + uv[:, 0:1] * e1[None, :] + uv[:, 1:2] * e2[None, :]
        pts_3d, dx_dt, dx_dp = _torus_map(tp[:, 0], tp[:, 1])
        dx_du = e1[0] * dx_dt + e1[1] * dx_dp
        dx_dv = e2[0] * dx_dt + e2[1] * dx_dp
        # Torus (theta, phi): dx_dt x dx_dp points inward; flip to outward
        cr = np.cross(dx_dv, dx_du)
        jac = np.linalg.norm(cr, axis=1)
        nrm = cr / jac[:, None]
        return pts_3d, nrm, jac

    # Ensure normal sign is outward by testing enclosed volume
    ref_uv, ref_w = _triangle_dunavant_rule(quad_order)
    n_t = tris.shape[0]
    n_q = ref_uv.shape[0]
    nodes = np.empty((n_t * n_q, 3), dtype=np.float64)
    normals = np.empty((n_t * n_q, 3), dtype=np.float64)
    weights = np.empty(n_t * n_q, dtype=np.float64)
    for t_idx in range(n_t):
        x_t, n_t_arr, j_t = _eval_tri(t_idx, ref_uv)
        sl = slice(t_idx * n_q, (t_idx + 1) * n_q)
        nodes[sl] = x_t
        normals[sl] = n_t_arr
        weights[sl] = j_t * ref_w

    vol_sign = float(np.sum(np.sum(nodes * normals, axis=1) * weights))
    if vol_sign < 0.0:
        normals = -normals
        orig_eval = _eval_tri

        def _eval_tri_flipped(
            t_idx: int, uv: np.ndarray
        ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
            p, n, j = orig_eval(t_idx, uv)
            return p, -n, j

        eval_fn = _eval_tri_flipped
    else:
        eval_fn = _eval_tri

    return TriangularSurfaceMesh(
        name=f"tri_wavy_torus_{n_u}x{n_v}_q{quad_order}",
        vertices=verts_3d,
        triangles=tris,
        quad_order=quad_order,
        ref_uv=ref_uv,
        ref_weights=ref_w,
        nodes=nodes,
        normals=normals,
        quad_weights=weights,
        touching_neighbors=_build_touching_tri_neighbors(tris),
        eval_curved_tri=eval_fn,
    )


def _translate_tri_mesh(
    mesh: TriangularSurfaceMesh,
    shift: np.ndarray,
    *,
    name: str | None = None,
) -> TriangularSurfaceMesh:
    """Return a rigidly translated copy of a :class:`TriangularSurfaceMesh`."""
    sh = np.asarray(shift, dtype=np.float64).reshape(3)
    base_eval = mesh.eval_curved_tri

    def _eval_shifted(
        t_idx: int, uv: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        p, n, j = base_eval(t_idx, uv)
        return p + sh[None, :], n, j

    return TriangularSurfaceMesh(
        name=mesh.name if name is None else name,
        vertices=mesh.vertices + sh[None, :],
        triangles=mesh.triangles.copy(),
        quad_order=mesh.quad_order,
        ref_uv=mesh.ref_uv,
        ref_weights=mesh.ref_weights,
        nodes=mesh.nodes + sh[None, :],
        normals=mesh.normals.copy(),
        quad_weights=mesh.quad_weights.copy(),
        touching_neighbors=mesh.touching_neighbors,
        eval_curved_tri=_eval_shifted,
    )


def combine_tri_meshes(
    meshes: Sequence[TriangularSurfaceMesh],
    *,
    name: str = "combined_tri_mesh",
) -> TriangularSurfaceMesh:
    """Combine multiple disjoint :class:`TriangularSurfaceMesh` components."""
    if not meshes:
        raise ValueError("meshes must be non-empty")
    q_order = meshes[0].quad_order
    ref_uv = meshes[0].ref_uv
    ref_w = meshes[0].ref_weights
    for m in meshes[1:]:
        if m.quad_order != q_order:
            raise ValueError("All meshes must share the same quad_order")

    verts_list: list[np.ndarray] = []
    tris_list: list[np.ndarray] = []
    nodes_list: list[np.ndarray] = []
    nrms_list: list[np.ndarray] = []
    wts_list: list[np.ndarray] = []
    touch_list: list[tuple[int, ...]] = []
    tri_bounds: list[int] = [0]
    v_off = 0
    t_off = 0
    for m in meshes:
        verts_list.append(m.vertices)
        tris_list.append(m.triangles + v_off)
        nodes_list.append(m.nodes)
        nrms_list.append(m.normals)
        wts_list.append(m.quad_weights)
        for nb in m.touching_neighbors:
            touch_list.append(tuple(int(j + t_off) for j in nb))
        v_off += int(m.vertices.shape[0])
        t_off += m.n_triangles
        tri_bounds.append(t_off)

    bounds_arr = np.asarray(tri_bounds, dtype=np.int64)
    eval_fns = tuple(m.eval_curved_tri for m in meshes)

    def _eval_combined(
        t_idx: int, uv: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        comp = int(np.searchsorted(bounds_arr, t_idx, side="right")) - 1
        return eval_fns[comp](t_idx - int(bounds_arr[comp]), uv)

    return TriangularSurfaceMesh(
        name=name,
        vertices=np.vstack(verts_list),
        triangles=np.vstack(tris_list),
        quad_order=q_order,
        ref_uv=ref_uv,
        ref_weights=ref_w,
        nodes=np.vstack(nodes_list),
        normals=np.vstack(nrms_list),
        quad_weights=np.concatenate(wts_list),
        touching_neighbors=tuple(touch_list),
        eval_curved_tri=_eval_combined,
    )


def make_two_spheres_tri_mesh(
    gap: float = 1e-2,
    *,
    subdivisions: int = 2,
    quad_order: int = 4,
    radius: float = 1.0,
) -> TriangularSurfaceMesh:
    """Build two close-to-touching curved spheres with exact surface *gap*."""
    if gap <= 0.0:
        raise ValueError(f"gap must be > 0, got {gap!r}")
    base = make_icosphere_tri_mesh(
        subdivisions=subdivisions,
        quad_order=quad_order,
        axes=(radius, radius, radius),
    )
    dz = radius + 0.5 * float(gap)
    s1 = _translate_tri_mesh(base, np.array([0.0, 0.0, -dz]))
    s2 = _translate_tri_mesh(base, np.array([0.0, 0.0, +dz]))
    return combine_tri_meshes(
        [s1, s2], name=f"two_spheres_gap{gap:g}_sub{subdivisions}_q{quad_order}"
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
        n_u=n_u,
        n_v=n_v,
        quad_order=quad_order,
        major_radius=major_radius,
        minor_radius=minor_radius,
        wave_amp=wave_amp,
        jitter=0.08,
    )
    # Exact analytical max |z| on the wavy torus is minor_radius + wave_amp
    z_max = float(minor_radius + wave_amp)
    dz = z_max + 0.5 * float(gap)
    t1 = _translate_tri_mesh(base, np.array([0.0, 0.0, -dz]))
    t2 = _translate_tri_mesh(base, np.array([0.0, 0.0, +dz]))
    return combine_tri_meshes(
        [t1, t2], name=f"two_wavy_tori_gap{gap:g}_{n_u}x{n_v}_q{quad_order}"
    )


def _build_ring_unit_sphere_triangulation(
    n_z: int, n_theta: int
) -> tuple[np.ndarray, np.ndarray]:
    """Build outward-oriented unit-sphere triangulation with ``n_z`` bands."""
    if n_z < 3 or n_theta < 4:
        raise ValueError("n_z >= 3 and n_theta >= 4 are required")
    # Uniform z-bands with cosine-tapered polar spacing for well-shaped triangles
    s_grid = np.linspace(0.0, 1.0, n_z + 1)
    # Blend linear z and cosine-clustered z so tips stay resolved
    z_vals = 0.65 * np.cos(math.pi * s_grid) + 0.35 * (1.0 - 2.0 * s_grid)
    z_vals = np.clip(z_vals, -1.0, 1.0)
    z_vals[0] = 1.0
    z_vals[-1] = -1.0

    verts_l: list[np.ndarray] = [np.array([0.0, 0.0, 1.0], dtype=np.float64)]
    for k in range(1, n_z):
        zk = float(z_vals[k])
        rk = math.sqrt(max(1.0 - zk * zk, 0.0))
        phi_off = 0.5 * (2.0 * math.pi / n_theta) if (k % 2 == 1) else 0.0
        for j in range(n_theta):
            phi = phi_off + 2.0 * math.pi * j / n_theta
            verts_l.append(
                np.array(
                    [rk * math.cos(phi), rk * math.sin(phi), zk],
                    dtype=np.float64,
                )
            )
    verts_l.append(np.array([0.0, 0.0, -1.0], dtype=np.float64))
    verts = np.asarray(verts_l, dtype=np.float64)
    south_id = len(verts_l) - 1

    def _ring_id(band: int, j: int) -> int:
        return 1 + (band - 1) * n_theta + (j % n_theta)

    tris_l: list[list[int]] = []
    # North pole cap
    for j in range(n_theta):
        tris_l.append([0, _ring_id(1, j), _ring_id(1, j + 1)])
    # Interior bands
    for k in range(1, n_z - 1):
        for j in range(n_theta):
            a0 = _ring_id(k, j)
            a1 = _ring_id(k, j + 1)
            b0 = _ring_id(k + 1, j)
            b1 = _ring_id(k + 1, j + 1)
            if k % 2 == 1:
                tris_l.append([a0, b0, a1])
                tris_l.append([a1, b0, b1])
            else:
                tris_l.append([a0, b0, b1])
                tris_l.append([a0, b1, a1])
    # South pole cap
    for j in range(n_theta):
        tris_l.append([south_id, _ring_id(n_z - 1, j + 1), _ring_id(n_z - 1, j)])

    tris = np.asarray(tris_l, dtype=np.int64)
    # Guarantee outward orientation on unit sphere
    for t_idx in range(tris.shape[0]):
        v0, v1, v2 = verts[tris[t_idx]]
        if float(np.dot(np.cross(v1 - v0, v2 - v0), v0 + v1 + v2)) < 0.0:
            tris[t_idx, 1], tris[t_idx, 2] = tris[t_idx, 2], tris[t_idx, 1]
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
    """Build a well-proportioned curved triangular prolate spheroid mesh.

    Constructs ``(x/a)^2 + (y/a)^2 + (z/c)^2 = 1`` with ``c = half_length``
    and ``a = half_length / aspect_ratio`` using exact radial sphere-to-spheroid
    projection on every triangle (zero polar coordinate singularities), with an
    optional rigid 3D rotation by ``tilt_deg`` degrees so the axis is not
    aligned with Cartesian octree planes.
    """
    if aspect_ratio < 1.0:
        raise ValueError(f"aspect_ratio must be >= 1, got {aspect_ratio!r}")
    c_len = float(half_length)
    a_rad = c_len / float(aspect_ratio)
    nz = (
        max(12, min(64, round(4.0 * math.sqrt(float(aspect_ratio)) + 8.0)))
        if n_z is None
        else int(n_z)
    )
    unit_verts, tris = _build_ring_unit_sphere_triangulation(nz, int(n_theta))
    ax = np.array([a_rad, a_rad, c_len], dtype=np.float64)

    # Optional rigid Rodrigues rotation around normalized (1, 0.7, 0) axis
    if abs(float(tilt_deg)) > 0.0:
        ang = math.radians(float(tilt_deg))
        k_ax = np.array([1.0, 0.7, 0.0], dtype=np.float64)
        k_ax /= float(np.linalg.norm(k_ax))
        kx, ky, kz = float(k_ax[0]), float(k_ax[1]), float(k_ax[2])
        k_mat = np.array(
            [[0.0, -kz, ky], [kz, 0.0, -kx], [-ky, kx, 0.0]], dtype=np.float64
        )
        sin_half = math.sin(0.5 * ang)
        rot = (
            np.eye(3, dtype=np.float64)
            + math.sin(ang) * k_mat
            + (2.0 * sin_half * sin_half) * (k_mat @ k_mat)
        )
    else:
        rot = None

    phys_verts = unit_verts * ax[None, :]
    if rot is not None:
        phys_verts = phys_verts @ rot.T

    def _eval_tri(
        t_idx: int, uv: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        v0, v1, v2 = unit_verts[tris[t_idx]]
        e1 = v1 - v0
        e2 = v2 - v0
        p = v0[None, :] + uv[:, 0:1] * e1[None, :] + uv[:, 1:2] * e2[None, :]
        r = np.linalg.norm(p, axis=1, keepdims=True)
        q = p / r
        dq_du = (
            e1[None, :] - q * np.sum(q * e1[None, :], axis=1, keepdims=True)
        ) / r
        dq_dv = (
            e2[None, :] - q * np.sum(q * e2[None, :], axis=1, keepdims=True)
        ) / r
        x_phys = q * ax[None, :]
        dx_du = dq_du * ax[None, :]
        dx_dv = dq_dv * ax[None, :]
        cr = np.cross(dx_du, dx_dv)
        jac = np.linalg.norm(cr, axis=1)
        nrm = cr / jac[:, None]
        if rot is not None:
            x_phys = x_phys @ rot.T
            nrm = nrm @ rot.T
        return x_phys, nrm, jac

    ref_uv, ref_w = _triangle_dunavant_rule(quad_order)
    n_t = tris.shape[0]
    n_q = ref_uv.shape[0]
    nodes = np.empty((n_t * n_q, 3), dtype=np.float64)
    normals = np.empty((n_t * n_q, 3), dtype=np.float64)
    weights = np.empty(n_t * n_q, dtype=np.float64)
    for t_idx in range(n_t):
        x_t, n_t_arr, j_t = _eval_tri(t_idx, ref_uv)
        sl = slice(t_idx * n_q, (t_idx + 1) * n_q)
        nodes[sl] = x_t
        normals[sl] = n_t_arr
        weights[sl] = j_t * ref_w

    return TriangularSurfaceMesh(
        name=f"prolate_spheroid_ar{aspect_ratio:g}_{nz}x{n_theta}_q{quad_order}",
        vertices=phys_verts,
        triangles=tris,
        quad_order=quad_order,
        ref_uv=ref_uv,
        ref_weights=ref_w,
        nodes=nodes,
        normals=normals,
        quad_weights=weights,
        touching_neighbors=_build_touching_tri_neighbors(tris),
        eval_curved_tri=_eval_tri,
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
    """Build a smooth closed bent & twisted non-circular flat ribbon surface mesh.

    Maps the unit sphere through an exact :math:`C^\\infty` global diffeomorphism
    with non-circular elliptical cross-section (``width_to_thickness`` aspect),
    axial twist ``twist_rad``, and 3D centerline bend ``bend``.
    """
    c_len = float(half_length)
    a_w = c_len / float(length_to_width)
    b_t = a_w / float(width_to_thickness)
    unit_verts, tris = _build_ring_unit_sphere_triangulation(int(n_z), int(n_theta))

    def _map_and_jacobian(
        q: np.ndarray, dq_du: np.ndarray, dq_dv: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        qx, qy, qz = q[:, 0], q[:, 1], q[:, 2]
        x0 = a_w * qx
        y0 = b_t * qy
        z0 = c_len * qz
        psi = twist_rad * qz
        cp = np.cos(psi)
        sp = np.sin(psi)
        x1 = x0 * cp - y0 * sp
        y1 = x0 * sp + y0 * cp
        bx = bend * c_len * np.cos(0.5 * math.pi * qz)
        by = 0.35 * bend * c_len * np.sin(math.pi * qz)
        pts_3d = np.column_stack([x1 + bx, y1 + by, z0])

        # Exact directional derivatives via chain rule
        dbx_dqz = -0.5 * math.pi * bend * c_len * np.sin(0.5 * math.pi * qz)
        dby_dqz = 0.35 * math.pi * bend * c_len * np.cos(math.pi * qz)
        dx1_dqz = twist_rad * (-x0 * sp - y0 * cp)
        dy1_dqz = twist_rad * (x0 * cp - y0 * sp)

        def _dphi(dq: np.ndarray) -> np.ndarray:
            dqx, dqy, dqz = dq[:, 0], dq[:, 1], dq[:, 2]
            dx = a_w * cp * dqx - b_t * sp * dqy + (dx1_dqz + dbx_dqz) * dqz
            dy = a_w * sp * dqx + b_t * cp * dqy + (dy1_dqz + dby_dqz) * dqz
            dz = c_len * dqz
            return np.column_stack([dx, dy, dz])

        return pts_3d, _dphi(dq_du), _dphi(dq_dv)

    def _eval_tri(
        t_idx: int, uv: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        v0, v1, v2 = unit_verts[tris[t_idx]]
        e1 = v1 - v0
        e2 = v2 - v0
        p = v0[None, :] + uv[:, 0:1] * e1[None, :] + uv[:, 1:2] * e2[None, :]
        r = np.linalg.norm(p, axis=1, keepdims=True)
        q = p / r
        dq_du = (
            e1[None, :] - q * np.sum(q * e1[None, :], axis=1, keepdims=True)
        ) / r
        dq_dv = (
            e2[None, :] - q * np.sum(q * e2[None, :], axis=1, keepdims=True)
        ) / r
        x_phys, dx_du, dx_dv = _map_and_jacobian(q, dq_du, dq_dv)
        cr = np.cross(dx_du, dx_dv)
        jac = np.linalg.norm(cr, axis=1)
        nrm = cr / jac[:, None]
        return x_phys, nrm, jac

    z_dummy = np.zeros_like(unit_verts)
    phys_verts, _, _ = _map_and_jacobian(unit_verts, z_dummy, z_dummy)
    ref_uv, ref_w = _triangle_dunavant_rule(quad_order)
    n_t = tris.shape[0]
    n_q = ref_uv.shape[0]
    nodes = np.empty((n_t * n_q, 3), dtype=np.float64)
    normals = np.empty((n_t * n_q, 3), dtype=np.float64)
    weights = np.empty(n_t * n_q, dtype=np.float64)
    for t_idx in range(n_t):
        x_t, n_t_arr, j_t = _eval_tri(t_idx, ref_uv)
        sl = slice(t_idx * n_q, (t_idx + 1) * n_q)
        nodes[sl] = x_t
        normals[sl] = n_t_arr
        weights[sl] = j_t * ref_w

    return TriangularSurfaceMesh(
        name=(
            f"twisted_ribbon_{length_to_width:g}x{width_to_thickness:g}"
            f"_{n_z}x{n_theta}_q{quad_order}"
        ),
        vertices=phys_verts,
        triangles=tris,
        quad_order=quad_order,
        ref_uv=ref_uv,
        ref_weights=ref_w,
        nodes=nodes,
        normals=normals,
        quad_weights=weights,
        touching_neighbors=_build_touching_tri_neighbors(tris),
        eval_curved_tri=_eval_tri,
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
    a_rad = float(half_length) / float(aspect_ratio)
    fiber = make_prolate_spheroid_tri_mesh(
        aspect_ratio=aspect_ratio,
        n_z=n_z,
        n_theta=n_theta,
        quad_order=quad_order,
        half_length=half_length,
    )
    dx = a_rad + 0.5 * float(gap)
    f1 = _translate_tri_mesh(fiber, np.array([-dx, 0.0, 0.0]))
    f2 = _translate_tri_mesh(fiber, np.array([+dx, 0.0, 0.0]))
    return combine_tri_meshes(
        [f1, f2],
        name=(
            f"two_fiber_bundle_ar{aspect_ratio:g}_gap{gap:g}"
            f"_{n_z}x{n_theta}_q{quad_order}"
        ),
    )


def make_three_spheres_tri_mesh(
    gap: float = 1e-2,
    *,
    subdivisions: int = 2,
    quad_order: int = 4,
    radius: float = 1.0,
    angle_deg: float = 17.0,
) -> TriangularSurfaceMesh:
    """Build three close-to-touching curved spheres in an equilateral triple kiss.

    Places three curved spheres of radius ``radius`` at the vertices of an
    equilateral triangle with exact pairwise surface-to-surface separation
    ``gap``, forming a :math:`120^\\circ` triple junction rotated by
    ``angle_deg`` so octree split planes do not artificially bisect the gap.
    """
    if gap <= 0.0:
        raise ValueError(f"gap must be > 0, got {gap!r}")
    if radius <= 0.0:
        raise ValueError(f"radius must be > 0, got {radius!r}")
    base = make_icosphere_tri_mesh(
        subdivisions=subdivisions,
        quad_order=quad_order,
        axes=(radius, radius, radius),
    )
    circum_r = (2.0 * float(radius) + float(gap)) / math.sqrt(3.0)
    ang0 = math.radians(float(angle_deg))
    spheres = [
        _translate_tri_mesh(
            base,
            np.array(
                [
                    circum_r * math.cos(ang0 + 2.0 * math.pi * k / 3.0),
                    circum_r * math.sin(ang0 + 2.0 * math.pi * k / 3.0),
                    0.0,
                ],
                dtype=np.float64,
            ),
        )
        for k in range(3)
    ]
    return combine_tri_meshes(
        spheres,
        name=f"three_spheres_gap{gap:g}_sub{subdivisions}_q{quad_order}",
    )


def make_concentric_shells_tri_mesh(
    radii: Sequence[float] = (1.0, 1.02, 1.04),
    *,
    subdivisions: int = 2,
    quad_order: int = 4,
    axes_scale: tuple[float, float, float] = (1.0, 1.0, 1.0),
) -> TriangularSurfaceMesh:
    """Build concentric nested curved shells sharing identical outward normals.

    Constructs ``len(radii)`` nested spherical or ellipsoidal shells with
    outward unit normals (:math:`\\mathbf{n}_i \\cdot \\mathbf{n}_j = +1` across
    shells), providing a direct stress test where binary normal-hemisphere
    splitting detects zero splits while topology-general local-sheet splitting
    separates every shell cleanly.
    """
    r_vals = [float(r) for r in radii]
    if len(r_vals) < 2:
        raise ValueError(f"radii must contain at least 2 shells, got {radii!r}")
    if any(r <= 0.0 for r in r_vals):
        raise ValueError(f"all shell radii must be > 0, got {radii!r}")
    if len(set(r_vals)) != len(r_vals):
        raise ValueError(f"shell radii must be distinct, got {radii!r}")
    ax0, ax1, ax2 = (float(a) for a in axes_scale)
    if ax0 <= 0.0 or ax1 <= 0.0 or ax2 <= 0.0:
        raise ValueError(f"axes_scale entries must be > 0, got {axes_scale!r}")
    shells = [
        make_icosphere_tri_mesh(
            subdivisions=subdivisions,
            quad_order=quad_order,
            axes=(r * ax0, r * ax1, r * ax2),
        )
        for r in r_vals
    ]
    r_tag = "_".join(f"{r:g}" for r in r_vals)
    return combine_tri_meshes(
        shells,
        name=f"concentric_shells_{r_tag}_sub{subdivisions}_q{quad_order}",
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
    """Build a 3-fiber close-to-touching slender bundle in an equilateral trio.

    Arranges three curved prolate spheroids of aspect ratio ``aspect_ratio``
    in an equilateral triangle with exact equatorial pairwise separation
    ``gap``, forming a slender :math:`120^\\circ` triple-fiber bundle.
    """
    if gap <= 0.0:
        raise ValueError(f"gap must be > 0, got {gap!r}")
    if aspect_ratio < 1.0:
        raise ValueError(f"aspect_ratio must be >= 1, got {aspect_ratio!r}")
    a_rad = float(half_length) / float(aspect_ratio)
    fiber = make_prolate_spheroid_tri_mesh(
        aspect_ratio=aspect_ratio,
        n_z=n_z,
        n_theta=n_theta,
        quad_order=quad_order,
        half_length=half_length,
    )
    circum_r = (2.0 * a_rad + float(gap)) / math.sqrt(3.0)
    ang0 = math.radians(float(angle_deg))
    fibers = [
        _translate_tri_mesh(
            fiber,
            np.array(
                [
                    circum_r * math.cos(ang0 + 2.0 * math.pi * k / 3.0),
                    circum_r * math.sin(ang0 + 2.0 * math.pi * k / 3.0),
                    0.0,
                ],
                dtype=np.float64,
            ),
        )
        for k in range(3)
    ]
    return combine_tri_meshes(
        fibers,
        name=(
            f"three_fiber_bundle_ar{aspect_ratio:g}_gap{gap:g}"
            f"_{n_z}x{n_theta}_q{quad_order}"
        ),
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
    """Build a triangulated thin perforated plate with ``n_holes_x*n_holes_y`` holes.

    Constructs a clean, watertight closed genus-:math:`g` (:math:`g = n_x n_y`)
    thin plate (or an open flat screen when ``closed=False``) with regular
    octagon-in-square cells, narrow inter-hole ligaments, and outward-pointing
    unit normals. Designed to stress-test sheet-split :math:`C^0` trilinear-hat
    multigrid on high-genus perforated thin structures where coarse octree boxes
    straddle both opposite plate faces and narrow hole ligaments.

    Parameters
    ----------
    n_holes_x:
        Number of through-holes along :math:`x` (default ``4``).
    n_holes_y:
        Number of through-holes along :math:`y` (default ``4``).
    plate_width:
        Total plate extent in :math:`x` (default ``2.0``).
    plate_height:
        Total plate extent in :math:`y` (default ``2.0``).
    thickness:
        Plate thickness :math:`t > 0` along :math:`z` (default ``0.06``).
    hole_radius_ratio:
        Hole radius as a fraction of ``min(dx, dy)`` in ``(0.05, 0.45)``
        (default ``0.34``, giving narrow ligaments of width ``0.32 * dx``).
    quad_order:
        Dunavant quadrature order on each triangle (default ``4``).
    closed:
        When ``True`` (default), build a closed watertight 3D thin plate with
        top/bottom faces, cylindrical-octagonal hole walls, and outer rim walls;
        when ``False``, build a single open flat perforated sheet at :math:`z=0`.
    """
    nx = int(n_holes_x)
    ny = int(n_holes_y)
    if nx < 1 or ny < 1:
        raise ValueError(
            f"n_holes_x and n_holes_y must be >= 1, got ({nx}, {ny})"
        )
    w_p = float(plate_width)
    h_p = float(plate_height)
    t_p = float(thickness)
    r_rat = float(hole_radius_ratio)
    if w_p <= 0.0 or h_p <= 0.0:
        raise ValueError("plate_width and plate_height must be > 0")
    if closed and t_p <= 0.0:
        raise ValueError(f"thickness must be > 0 for closed plate, got {t_p!r}")
    if not (0.05 <= r_rat <= 0.45):
        raise ValueError(
            f"hole_radius_ratio must lie in [0.05, 0.45], got {r_rat!r}"
        )

    dx = w_p / nx
    dy = h_p / ny
    r_hole = r_rat * min(dx, dy)
    z_top = 0.5 * t_p if closed else 0.0
    z_bot = -0.5 * t_p

    verts_l: list[tuple[float, float, float]] = []
    grid_top_id: dict[tuple[int, int], int] = {}
    grid_bot_id: dict[tuple[int, int], int] = {}

    def _get_grid_vert(gx: int, gy: int, top: bool) -> int:
        tbl = grid_top_id if top else grid_bot_id
        key = (gx, gy)
        vid = tbl.get(key)
        if vid is None:
            vx = -0.5 * w_p + 0.5 * gx * dx
            vy = -0.5 * h_p + 0.5 * gy * dy
            vz = z_top if top else z_bot
            vid = len(verts_l)
            verts_l.append((vx, vy, vz))
            tbl[key] = vid
        return vid

    tris_l: list[tuple[int, int, int]] = []
    # 8 CCW outer grid offsets relative to (2*ix, 2*iy) aligned with angles k*pi/4
    outer_ccw = (
        (2, 1),
        (2, 2),
        (1, 2),
        (0, 2),
        (0, 1),
        (0, 0),
        (1, 0),
        (2, 0),
    )
    angles = [k * (0.25 * math.pi) for k in range(8)]

    for ix in range(nx):
        cx = -0.5 * w_p + (ix + 0.5) * dx
        for iy in range(ny):
            cy = -0.5 * h_p + (iy + 0.5) * dy
            o_top = [
                _get_grid_vert(2 * ix + ox, 2 * iy + oy, True)
                for ox, oy in outer_ccw
            ]
            i_top: list[int] = []
            for ang in angles:
                vid = len(verts_l)
                verts_l.append(
                    (cx + r_hole * math.cos(ang), cy + r_hole * math.sin(ang), z_top)
                )
                i_top.append(vid)

            # Top face triangles (outward normal +e_z)
            for k in range(8):
                kn = (k + 1) % 8
                tris_l.append((i_top[k], o_top[k], o_top[kn]))
                tris_l.append((i_top[k], o_top[kn], i_top[kn]))

            if closed:
                o_bot = [
                    _get_grid_vert(2 * ix + ox, 2 * iy + oy, False)
                    for ox, oy in outer_ccw
                ]
                i_bot: list[int] = []
                for ang in angles:
                    vid = len(verts_l)
                    verts_l.append(
                        (
                            cx + r_hole * math.cos(ang),
                            cy + r_hole * math.sin(ang),
                            z_bot,
                        )
                    )
                    i_bot.append(vid)
                # Bottom face triangles (outward normal -e_z)
                for k in range(8):
                    kn = (k + 1) % 8
                    tris_l.append((i_bot[k], o_bot[kn], o_bot[k]))
                    tris_l.append((i_bot[k], i_bot[kn], o_bot[kn]))
                # Inner hole wall triangles (normal points radially into hole)
                for k in range(8):
                    kn = (k + 1) % 8
                    tris_l.append((i_top[k], i_top[kn], i_bot[kn]))
                    tris_l.append((i_top[k], i_bot[kn], i_bot[k]))

    if closed:
        # Outer perimeter boundary loop in CCW order around the plate
        perim: list[tuple[int, int]] = []
        for gx in range(2 * nx):
            perim.append((gx, 0))
        for gy in range(2 * ny):
            perim.append((2 * nx, gy))
        for gx in range(2 * nx, 0, -1):
            perim.append((gx, 2 * ny))
        for gy in range(2 * ny, 0, -1):
            perim.append((0, gy))
        n_per = len(perim)
        for idx_p in range(n_per):
            ga = perim[idx_p]
            gb = perim[(idx_p + 1) % n_per]
            top_a = grid_top_id[ga]
            top_b = grid_top_id[gb]
            bot_a = grid_bot_id[ga]
            bot_b = grid_bot_id[gb]
            tris_l.append((top_a, bot_a, bot_b))
            tris_l.append((top_a, bot_b, top_b))

    verts = np.asarray(verts_l, dtype=np.float64)
    tris = np.asarray(tris_l, dtype=np.int64)
    n_tri = int(tris.shape[0])

    # Precompute flat triangle vertices and exact outward unit normals
    v0_all = verts[tris[:, 0]]
    v1_all = verts[tris[:, 1]]
    v2_all = verts[tris[:, 2]]
    e1_all = v1_all - v0_all
    e2_all = v2_all - v0_all
    cross_all = np.cross(e1_all, e2_all)
    jac_all = np.linalg.norm(cross_all, axis=1)
    nrm_all = cross_all / np.maximum(jac_all[:, None], 1e-30)

    def _eval_tri(
        tri_idx: int, uv: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        u = uv[:, 0:1]
        v = uv[:, 1:2]
        x = (
            v0_all[tri_idx : tri_idx + 1]
            + u * e1_all[tri_idx : tri_idx + 1]
            + v * e2_all[tri_idx : tri_idx + 1]
        )
        n_pts_loc = int(uv.shape[0])
        nrm = np.repeat(nrm_all[tri_idx : tri_idx + 1], n_pts_loc, axis=0)
        jac = np.full(n_pts_loc, float(jac_all[tri_idx]), dtype=np.float64)
        return x, nrm, jac

    ref_uv, ref_w = _triangle_dunavant_rule(quad_order)
    n_q = int(ref_uv.shape[0])
    nodes_all = np.empty((n_tri * n_q, 3), dtype=np.float64)
    normals_all = np.empty((n_tri * n_q, 3), dtype=np.float64)
    weights_all = np.empty(n_tri * n_q, dtype=np.float64)
    for ti in range(n_tri):
        xt, nt, jt = _eval_tri(ti, ref_uv)
        sl = slice(ti * n_q, (ti + 1) * n_q)
        nodes_all[sl] = xt
        normals_all[sl] = nt
        weights_all[sl] = jt * ref_w

    touching = _build_touching_tri_neighbors(tris)
    tag = "closed" if closed else "open"
    return TriangularSurfaceMesh(
        name=f"perforated_plate_{nx}x{ny}_{tag}_t{t_p:g}_q{quad_order}",
        vertices=verts,
        triangles=tris,
        quad_order=quad_order,
        ref_uv=ref_uv,
        ref_weights=ref_w,
        nodes=nodes_all,
        normals=normals_all,
        quad_weights=weights_all,
        touching_neighbors=touching,
        eval_curved_tri=_eval_tri,
    )
