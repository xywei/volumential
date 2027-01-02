# SPDX-License-Identifier: MIT
"""Curved triangular meshes, benchmark generators, and triangle quadrature."""

from __future__ import annotations

import math
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Literal

import numpy as np

from volumential.fmm._bie_common.quadrature import cached_leggauss


_TriEval = Callable[[int, np.ndarray], tuple[np.ndarray, np.ndarray, np.ndarray]]


def _triangle_dunavant_rule(order: int) -> tuple[np.ndarray, np.ndarray]:
    if order == 1:
        return np.array([[1.0 / 3.0, 1.0 / 3.0]]), np.array([0.5])
    if order == 2:
        a, b = 1.0 / 6.0, 2.0 / 3.0
        return np.array([[a, a], [b, a], [a, b]]), np.full(3, 1.0 / 6.0)
    if order == 4:
        a1, w1 = 0.44594849091596489, 0.11169079483900573
        a2, w2 = 0.09157621350977074, 0.054975871827660935
        b1, b2 = 1.0 - 2.0 * a1, 1.0 - 2.0 * a2
        return (
            np.array([[a1, a1], [b1, a1], [a1, b1], [a2, a2], [b2, a2], [a2, b2]]),
            np.array([w1, w1, w1, w2, w2, w2]),
        )
    raise ValueError(f"Unsupported triangle quad order: {order!r} (use 1, 2, or 4)")


def _tri_tensor_gl_rule(n_gl: int) -> tuple[np.ndarray, np.ndarray]:
    t, w = cached_leggauss(n_gl)
    s, ws = 0.5 * (t + 1.0), 0.5 * w
    ss, tt = np.meshgrid(s, s, indexing="ij")
    return np.column_stack([ss.ravel(), ((1.0 - ss) * tt).ravel()]), (
        (1.0 - ss) * (ws[:, None] * ws[None, :])
    ).ravel()


def _triangle_duffy_self_nodes(
    u0: float, v0: float, n_gl: int,
) -> tuple[np.ndarray, np.ndarray]:
    t, w = cached_leggauss(n_gl)
    s, ws = 0.5 * (t + 1.0), 0.5 * w
    ss, tt = np.meshgrid(s, s, indexing="ij")
    sf, tf, ww = ss.ravel(), tt.ravel(), (ws[:, None] * ws[None, :]).ravel()
    verts = np.array([[0.0, 0.0], [1.0, 0.0], [0.0, 1.0]])
    p0, uvp, wp = np.array([u0, v0], np.float64), [], []
    for k in range(3):
        da, db = verts[k] - p0, verts[(k + 1) % 3] - p0
        jac = abs(float(da[0] * db[1] - da[1] * db[0]))
        if jac >= 1e-15:
            uvp.append(
                p0 + sf[:, None] * ((1.0 - tf)[:, None] * da + tf[:, None] * db)
            )
            wp.append((jac * sf) * ww)
    return np.vstack(uvp), np.concatenate(wp)


def _triangle_closest_point_uv(
    p: np.ndarray, v0: np.ndarray, v1: np.ndarray, v2: np.ndarray,
) -> tuple[float, float, float]:
    ab, ac, ap = v1 - v0, v2 - v0, p - v0
    d1, d2 = float(np.dot(ab, ap)), float(np.dot(ac, ap))
    if d1 <= 0.0 and d2 <= 0.0:
        return 0.0, 0.0, float(np.linalg.norm(ap))
    bp = p - v1
    d3, d4 = float(np.dot(ab, bp)), float(np.dot(ac, bp))
    if d3 >= 0.0 and d4 <= d3:
        return 1.0, 0.0, float(np.linalg.norm(bp))
    vc = d1 * d4 - d3 * d2
    if vc <= 0.0 and d1 >= 0.0 and d3 <= 0.0:
        u = d1 / max(d1 - d3, 1e-30)
        return float(u), 0.0, float(np.linalg.norm(p - (v0 + u * ab)))
    cp = p - v2
    d5, d6 = float(np.dot(ab, cp)), float(np.dot(ac, cp))
    if d6 >= 0.0 and d5 <= d6:
        return 0.0, 1.0, float(np.linalg.norm(cp))
    vb = d5 * d2 - d1 * d6
    if vb <= 0.0 and d2 >= 0.0 and d6 <= 0.0:
        v = d2 / max(d2 - d6, 1e-30)
        return 0.0, float(v), float(np.linalg.norm(p - (v0 + v * ac)))
    va = d3 * d6 - d5 * d4
    if va <= 0.0 and (d4 - d3) >= 0.0 and (d5 - d6) >= 0.0:
        w = (d4 - d3) / max((d4 - d3) + (d5 - d6), 1e-30)
        return float(1.0 - w), float(w), float(
            np.linalg.norm(p - (v1 + w * (v2 - v1)))
        )
    den = max(va + vb + vc, 1e-30)
    u, v = vb / den, vc / den
    return float(u), float(v), float(np.linalg.norm(p - (v0 + u * ab + v * ac)))


def _triangle_near_singular_sinh_nodes(
    u0: float, v0: float, d_phys: float,
    v0_3: np.ndarray, v1_3: np.ndarray, v2_3: np.ndarray,
    n_r: int = 12, n_t: int = 12,
) -> tuple[np.ndarray, np.ndarray]:
    e1, e2 = v1_3 - v0_3, v2_3 - v0_3
    l1, nv = float(np.linalg.norm(e1)), np.cross(e1, e2)
    t1, a2 = e1 / max(l1, 1e-30), float(np.linalg.norm(nv))
    t2 = np.cross(nv / max(a2, 1e-30), t1)
    e2x, e2y = float(np.dot(e2, t1)), float(np.dot(e2, t2))
    ie2y = (1.0 if e2y >= 0.0 else -1.0) / max(abs(e2y), 1e-30)
    il1, ia2 = 1.0 / max(l1, 1e-30), 1.0 / max(a2, 1e-30)
    v2d = np.array([[0.0, 0.0], [l1, 0.0], [e2x, e2y]])
    p0 = np.array([u0 * l1 + v0 * e2x, v0 * e2y])
    tr, wr = cached_leggauss(n_r)
    tt, wt = cached_leggauss(n_t)
    xi, wxi, tu, wtu = 0.5 * (tr + 1.0), 0.5 * wr, 0.5 * (tt + 1.0), 0.5 * wt
    uvp, wp = [], []
    for k in range(3):
        da, db = v2d[k] - p0, v2d[(k + 1) % 3] - p0
        cr = float(da[0] * db[1] - da[1] * db[0])
        if abs(cr) < 1e-15 * a2:
            continue
        ta = math.atan2(float(da[1]), float(da[0]))
        dth = (math.atan2(float(db[1]), float(db[0])) - ta + math.pi) % (
            2.0 * math.pi
        ) - math.pi
        th, wth = ta + dth * tu, abs(dth) * wtu
        ct, st = np.cos(th), np.sin(th)
        rm = cr / ((db[1] - da[1]) * ct - (db[0] - da[0]) * st)
        eta = np.maximum(float(d_phys) / np.maximum(rm, 1e-30), 1e-8)
        als = np.arcsinh(1.0 / eta)
        arg, sc = xi[:, None] * als[None, :], rm[None, :] * eta[None, :]
        rho, drho = sc * np.sinh(arg), sc * als[None, :] * np.cosh(arg)
        vr = (p0[1] + rho * st[None, :]) * ie2y
        ur = ((p0[0] + rho * ct[None, :]) - vr * e2x) * il1
        uvp.append(np.column_stack([ur.ravel(), vr.ravel()]))
        wp.append((rho * drho * wxi[:, None] * wth[None, :] * ia2).ravel())
    return np.vstack(uvp), np.concatenate(wp)


def _triangle_lagrange_eval(uv_nodes: np.ndarray, uv_eval: np.ndarray) -> np.ndarray:
    nn, u, v = uv_nodes.shape[0], uv_eval[:, 0], uv_eval[:, 1]
    if nn == 1:
        return np.ones((uv_eval.shape[0], 1), dtype=np.float64)
    if nn not in (3, 6):
        raise ValueError(f"Unsupported triangle node count: {nn}")
    un, vn = uv_nodes[:, 0], uv_nodes[:, 1]
    cn = [np.ones(nn), un, vn] + ([un * un, un * vn, vn * vn] if nn == 6 else [])
    ce = [np.ones_like(u), u, v] + ([u * u, u * v, v * v] if nn == 6 else [])
    return np.linalg.solve(np.column_stack(cn).T, np.column_stack(ce).T).T


def _fe_triangle_basis_and_grad(
    uv: np.ndarray, fe_order: Literal[1, 2],
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    u, v = uv[:, 0], uv[:, 1]
    l0 = 1.0 - u - v
    if fe_order == 1:
        return (
            np.column_stack([l0, u, v]),
            np.broadcast_to([-1.0, 1.0, 0.0], (uv.shape[0], 3)).copy(),
            np.broadcast_to([-1.0, 0.0, 1.0], (uv.shape[0], 3)).copy(),
        )
    z = np.zeros_like(u)
    return (
        np.column_stack([
            l0 * (2.0 * l0 - 1.0), u * (2.0 * u - 1.0), v * (2.0 * v - 1.0),
            4.0 * l0 * u, 4.0 * u * v, 4.0 * v * l0,
        ]),
        np.column_stack([
            1.0 - 4.0 * l0, 4.0 * u - 1.0, z, 4.0 * (l0 - u), 4.0 * v, -4.0 * v,
        ]),
        np.column_stack([
            1.0 - 4.0 * l0, z, 4.0 * v - 1.0, -4.0 * u, 4.0 * u, 4.0 * (l0 - v),
        ]),
    )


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
    eval_curved_tri: _TriEval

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
        return math.sqrt(
            2.0 * float(np.sum(self.quad_weights)) / max(self.n_triangles, 1)
        )


def _build_touching_tri_neighbors(
    triangles: np.ndarray,
) -> tuple[tuple[int, ...], ...]:
    v2t: dict[int, list[int]] = {}
    for ti in range(int(triangles.shape[0])):
        for v in triangles[ti]:
            v2t.setdefault(int(v), []).append(ti)
    return tuple(
        tuple(sorted({nb for v in triangles[ti] for nb in v2t[int(v)]} - {ti}))
        for ti in range(int(triangles.shape[0]))
    )


def _eval_curved_tri_with_tangents(
    mesh: TriangularSurfaceMesh, t_idx: int, uv: np.ndarray, *, eps: float = 1e-7,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    x0, n0, j0 = mesh.eval_curved_tri(t_idx, uv)
    du, dv = np.array([eps, 0.0]), np.array([0.0, eps])
    dxu = (mesh.eval_curved_tri(t_idx, uv + du)[0]
           - mesh.eval_curved_tri(t_idx, uv - du)[0]) / (2.0 * eps)
    dxv = (mesh.eval_curved_tri(t_idx, uv + dv)[0]
           - mesh.eval_curved_tri(t_idx, uv - dv)[0]) / (2.0 * eps)
    return x0, n0, j0, dxu, dxv


def _orient_unit_sphere_tris_outward(verts: np.ndarray, tris: np.ndarray) -> None:
    for ti in range(tris.shape[0]):
        v0, v1, v2 = verts[tris[ti]]
        if float(np.dot(np.cross(v1 - v0, v2 - v0), v0 + v1 + v2)) < 0.0:
            tris[ti, 1], tris[ti, 2] = tris[ti, 2], tris[ti, 1]


def _unit_sphere_tri_and_tangents(
    uv_v: np.ndarray, tris: np.ndarray, ti: int, uv: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    v0, v1, v2 = uv_v[tris[ti]]
    e1, e2 = v1 - v0, v2 - v0
    p = v0[None, :] + uv[:, 0:1] * e1[None, :] + uv[:, 1:2] * e2[None, :]
    r = np.linalg.norm(p, axis=1, keepdims=True)
    q = p / r
    return (
        q,
        (e1[None, :] - q * np.sum(q * e1[None, :], axis=1, keepdims=True)) / r,
        (e2[None, :] - q * np.sum(q * e2[None, :], axis=1, keepdims=True)) / r,
    )


def _sample_tri_mesh(
    name: str, vertices: np.ndarray, tris: np.ndarray, quad_order: int,
    eval_tri: _TriEval, *, ensure_outward_volume: bool = False,
) -> TriangularSurfaceMesh:
    ruv, rw = _triangle_dunavant_rule(quad_order)
    nt, nq = int(tris.shape[0]), int(ruv.shape[0])
    nodes, nrms = np.empty((nt * nq, 3)), np.empty((nt * nq, 3))
    wts = np.empty(nt * nq)
    for ti in range(nt):
        sl = slice(ti * nq, (ti + 1) * nq)
        xt, nrm, jt = eval_tri(ti, ruv)
        nodes[sl], nrms[sl], wts[sl] = xt, nrm, jt * rw
    ev = eval_tri
    if (
        ensure_outward_volume
        and float(np.sum(np.sum(nodes * nrms, axis=1) * wts)) < 0.0
    ):
        nrms = -nrms

        def _flip(
            ti: int, uv: np.ndarray,
        ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
            p, n, j = eval_tri(ti, uv)
            return p, -n, j

        ev = _flip
    return TriangularSurfaceMesh(
        name=name, vertices=vertices, triangles=tris, quad_order=quad_order,
        ref_uv=ruv, ref_weights=rw, nodes=nodes, normals=nrms, quad_weights=wts,
        touching_neighbors=_build_touching_tri_neighbors(tris), eval_curved_tri=ev,
    )


def _make_ellipsoid_eval(
    uv_v: np.ndarray, tris: np.ndarray, ax: np.ndarray,
    rot: np.ndarray | None = None,
) -> _TriEval:
    def _eval(ti: int, uv: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        q, du, dv = _unit_sphere_tri_and_tangents(uv_v, tris, ti, uv)
        xp, cr = q * ax[None, :], np.cross(du * ax[None, :], dv * ax[None, :])
        jac = np.linalg.norm(cr, axis=1)
        nrm = cr / jac[:, None]
        return (xp @ rot.T, nrm @ rot.T, jac) if rot is not None else (xp, nrm, jac)

    return _eval


def _translate_tri_mesh(
    mesh: TriangularSurfaceMesh, shift: np.ndarray, *, name: str | None = None,
) -> TriangularSurfaceMesh:
    sh, bev = np.asarray(shift, dtype=np.float64).reshape(3), mesh.eval_curved_tri

    def _ev(ti: int, uv: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        p, n, j = bev(ti, uv)
        return p + sh[None, :], n, j

    return TriangularSurfaceMesh(
        name=mesh.name if name is None else name,
        vertices=mesh.vertices + sh[None, :], triangles=mesh.triangles.copy(),
        quad_order=mesh.quad_order, ref_uv=mesh.ref_uv, ref_weights=mesh.ref_weights,
        nodes=mesh.nodes + sh[None, :], normals=mesh.normals.copy(),
        quad_weights=mesh.quad_weights.copy(),
        touching_neighbors=mesh.touching_neighbors, eval_curved_tri=_ev,
    )


def combine_tri_meshes(
    meshes: Sequence[TriangularSurfaceMesh], *, name: str = "combined_tri_mesh",
) -> TriangularSurfaceMesh:
    """Combine multiple disjoint :class:`TriangularSurfaceMesh` components."""
    if not meshes:
        raise ValueError("meshes must be non-empty")
    qo = meshes[0].quad_order
    if any(m.quad_order != qo for m in meshes[1:]):
        raise ValueError("All meshes must share the same quad_order")
    tl, touch, bounds, vo, to = [], [], [0], 0, 0
    for m in meshes:
        tl.append(m.triangles + vo)
        touch.extend(tuple(int(j + to) for j in nb) for nb in m.touching_neighbors)
        vo, to = vo + int(m.vertices.shape[0]), to + m.n_triangles
        bounds.append(to)
    ba, evs = np.asarray(bounds, np.int64), tuple(m.eval_curved_tri for m in meshes)

    def _ev(ti: int, uv: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        c = int(np.searchsorted(ba, ti, side="right")) - 1
        return evs[c](ti - int(ba[c]), uv)

    return TriangularSurfaceMesh(
        name=name, vertices=np.vstack([m.vertices for m in meshes]),
        triangles=np.vstack(tl), quad_order=qo, ref_uv=meshes[0].ref_uv,
        ref_weights=meshes[0].ref_weights,
        nodes=np.vstack([m.nodes for m in meshes]),
        normals=np.vstack([m.normals for m in meshes]),
        quad_weights=np.concatenate([m.quad_weights for m in meshes]),
        touching_neighbors=tuple(touch), eval_curved_tri=_ev,
    )


def _make_pair_mesh(
    base: TriangularSurfaceMesh, axis: int, half_sep: float, name: str,
) -> TriangularSurfaceMesh:
    sh = np.zeros(3)
    sh[axis] = half_sep
    return combine_tri_meshes(
        [_translate_tri_mesh(base, -sh), _translate_tri_mesh(base, sh)], name=name,
    )


def _make_equilateral_trio(
    base: TriangularSurfaceMesh, radius: float, gap: float, angle_deg: float,
    name: str,
) -> TriangularSurfaceMesh:
    cr = (2.0 * float(radius) + float(gap)) / math.sqrt(3.0)
    a0 = math.radians(angle_deg)
    return combine_tri_meshes([
        _translate_tri_mesh(base, np.array([
            cr * math.cos(a0 + 2.0 * math.pi * k / 3.0),
            cr * math.sin(a0 + 2.0 * math.pi * k / 3.0), 0.0,
        ]))
        for k in range(3)
    ], name=name)


def make_icosphere_tri_mesh(
    subdivisions: int = 2, *, quad_order: int = 4,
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
        vl, mc = list(verts), {}

        def _mid(
            i: int, j: int, _vl: list[np.ndarray] = vl,
            _mc: dict[tuple[int, int], int] = mc,
        ) -> int:
            k = (i, j) if i < j else (j, i)
            if k not in _mc:
                m = 0.5 * (_vl[i] + _vl[j])
                _mc[k] = len(_vl)
                _vl.append(m / np.linalg.norm(m))
            return _mc[k]

        nt = []
        for t in range(tris.shape[0]):
            ai, bi, ci = int(tris[t, 0]), int(tris[t, 1]), int(tris[t, 2])
            ab, bc, ca = _mid(ai, bi), _mid(bi, ci), _mid(ci, ai)
            nt.extend(([ai, ab, ca], [bi, bc, ab], [ci, ca, bc], [ab, bc, ca]))
        verts, tris = np.asarray(vl, np.float64), np.asarray(nt, np.int64)
    _orient_unit_sphere_tris_outward(verts, tris)
    ax = np.asarray(axes, dtype=np.float64)
    nm = (
        f"icosphere_sub{subdivisions}_q{quad_order}"
        f"_ax{axes[0]:g}_{axes[1]:g}_{axes[2]:g}"
    )
    return _sample_tri_mesh(
        nm, verts * ax[None, :], tris, quad_order,
        _make_ellipsoid_eval(verts.copy(), tris, ax),
    )


def make_triangulated_wavy_torus_mesh(
    n_u: int = 12, n_v: int = 8, *, quad_order: int = 4,
    major_radius: float = 1.0, minor_radius: float = 0.45,
    wave_amp: float = 0.06, wave_m: int = 3, wave_n: int = 2,
    jitter: float = 0.12, seed: int = 7,
) -> TriangularSurfaceMesh:
    """Build an unstructured jittered triangulated wavy torus surface mesh."""
    rng = np.random.default_rng(seed)
    du, dv = 2.0 * math.pi / n_u, 2.0 * math.pi / n_v
    up = np.broadcast_to(np.arange(n_u)[:, None] * du, (n_u, n_v)).copy()
    vp = np.broadcast_to(np.arange(n_v)[None, :] * dv, (n_u, n_v)).copy()
    if jitter > 0.0:
        up += rng.uniform(-jitter * du, jitter * du, size=(n_u, n_v))
        vp += rng.uniform(-jitter * dv, jitter * dv, size=(n_u, n_v))

    def _tmap(
        th: np.ndarray, ph: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        ang = wave_m * th + wave_n * ph
        rl = minor_radius + wave_amp * np.cos(ang)
        drt = -wave_amp * wave_m * np.sin(ang)
        drp = -wave_amp * wave_n * np.sin(ang)
        ct, st, cp, sp = np.cos(th), np.sin(th), np.cos(ph), np.sin(ph)
        rad, dr_t, dr_p = major_radius + rl * cp, drt * cp, drp * cp - rl * sp
        return (
            np.column_stack([rad * ct, rad * st, rl * sp]),
            np.column_stack([dr_t * ct - rad * st, dr_t * st + rad * ct, drt * sp]),
            np.column_stack([dr_p * ct, dr_p * st, drp * sp + rl * cp]),
        )

    v3 = _tmap(up.ravel(), vp.ravel())[0]
    tl, uvc_l = [], []
    for i in range(n_u):
        in_, uw = (i + 1) % n_u, (2.0 * math.pi if (i + 1) % n_u == 0 else 0.0)
        for j in range(n_v):
            jn, vw = (j + 1) % n_v, (2.0 * math.pi if (j + 1) % n_v == 0 else 0.0)
            ids = (i * n_v + j, in_ * n_v + j, in_ * n_v + jn, i * n_v + jn)
            pc = (
                [up[i, j], vp[i, j]], [up[in_, j] + uw, vp[in_, j]],
                [up[in_, jn] + uw, vp[in_, jn] + vw], [up[i, jn], vp[i, jn] + vw],
            )
            sp = (
                ((0, 1, 2), (0, 2, 3)) if (i + j) % 2 == 0
                else ((0, 1, 3), (1, 2, 3))
            )
            for a, b, c in sp:
                tl.append([ids[a], ids[b], ids[c]])
                uvc_l.append([pc[a], pc[b], pc[c]])
    tris, uvc = np.asarray(tl, np.int64), np.asarray(uvc_l)

    def _ev(ti: int, uv: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        c0, e1, e2 = uvc[ti, 0], uvc[ti, 1] - uvc[ti, 0], uvc[ti, 2] - uvc[ti, 0]
        tp = c0[None, :] + uv[:, 0:1] * e1[None, :] + uv[:, 1:2] * e2[None, :]
        p3, dt, dp = _tmap(tp[:, 0], tp[:, 1])
        cr = np.cross(e2[0] * dt + e2[1] * dp, e1[0] * dt + e1[1] * dp)
        jac = np.linalg.norm(cr, axis=1)
        return p3, cr / jac[:, None], jac

    return _sample_tri_mesh(
        f"tri_wavy_torus_{n_u}x{n_v}_q{quad_order}", v3, tris, quad_order, _ev,
        ensure_outward_volume=True,
    )


def make_two_spheres_tri_mesh(
    gap: float = 1e-2, *, subdivisions: int = 2, quad_order: int = 4,
    radius: float = 1.0,
) -> TriangularSurfaceMesh:
    """Build two close-to-touching curved spheres with exact surface *gap*."""
    if gap <= 0.0:
        raise ValueError(f"gap must be > 0, got {gap!r}")
    base = make_icosphere_tri_mesh(
        subdivisions=subdivisions, quad_order=quad_order,
        axes=(radius, radius, radius),
    )
    return _make_pair_mesh(
        base, 2, radius + 0.5 * float(gap),
        f"two_spheres_gap{gap:g}_sub{subdivisions}_q{quad_order}",
    )


def make_two_wavy_tori_tri_mesh(
    gap: float = 1e-2, *, n_u: int = 12, n_v: int = 8, quad_order: int = 4,
    major_radius: float = 1.0, minor_radius: float = 0.40, wave_amp: float = 0.04,
) -> TriangularSurfaceMesh:
    """Build two close-to-touching stacked curved wavy tori separated by *gap*."""
    if gap <= 0.0:
        raise ValueError(f"gap must be > 0, got {gap!r}")
    base = make_triangulated_wavy_torus_mesh(
        n_u=n_u, n_v=n_v, quad_order=quad_order, major_radius=major_radius,
        minor_radius=minor_radius, wave_amp=wave_amp, jitter=0.08,
    )
    return _make_pair_mesh(
        base, 2, float(minor_radius + wave_amp) + 0.5 * float(gap),
        f"two_wavy_tori_gap{gap:g}_{n_u}x{n_v}_q{quad_order}",
    )


def _build_ring_unit_sphere_triangulation(
    n_z: int, n_theta: int,
) -> tuple[np.ndarray, np.ndarray]:
    if n_z < 3 or n_theta < 4:
        raise ValueError("n_z >= 3 and n_theta >= 4 are required")
    sg = np.linspace(0.0, 1.0, n_z + 1)
    zv = np.clip(0.65 * np.cos(math.pi * sg) + 0.35 * (1.0 - 2.0 * sg), -1.0, 1.0)
    zv[0], zv[-1] = 1.0, -1.0
    vl = [np.array([0.0, 0.0, 1.0])]
    for k in range(1, n_z):
        zk, rk = float(zv[k]), math.sqrt(max(1.0 - float(zv[k]) ** 2, 0.0))
        po = (math.pi / n_theta) if (k % 2 == 1) else 0.0
        vl.extend(
            np.array([
                rk * math.cos(po + 2.0 * math.pi * j / n_theta),
                rk * math.sin(po + 2.0 * math.pi * j / n_theta), zk,
            ])
            for j in range(n_theta)
        )
    vl.append(np.array([0.0, 0.0, -1.0]))
    verts, sid = np.asarray(vl), len(vl) - 1

    def _rid(b: int, j: int) -> int:
        return 1 + (b - 1) * n_theta + (j % n_theta)

    tl = [[0, _rid(1, j), _rid(1, j + 1)] for j in range(n_theta)]
    for k in range(1, n_z - 1):
        for j in range(n_theta):
            a0, a1, b0, b1 = (
                _rid(k, j), _rid(k, j + 1), _rid(k + 1, j), _rid(k + 1, j + 1),
            )
            tl.extend(
                ([a0, b0, a1], [a1, b0, b1]) if k % 2 == 1
                else ([a0, b0, b1], [a0, b1, a1])
            )
    tl.extend([sid, _rid(n_z - 1, j + 1), _rid(n_z - 1, j)] for j in range(n_theta))
    tris = np.asarray(tl, np.int64)
    _orient_unit_sphere_tris_outward(verts, tris)
    return verts, tris


def make_prolate_spheroid_tri_mesh(
    aspect_ratio: float = 30.0, *, n_z: int | None = None, n_theta: int = 12,
    quad_order: int = 4, half_length: float = 1.0, tilt_deg: float = 0.0,
) -> TriangularSurfaceMesh:
    """Build a well-proportioned curved triangular prolate spheroid mesh."""
    if aspect_ratio < 1.0:
        raise ValueError(f"aspect_ratio must be >= 1, got {aspect_ratio!r}")
    cl, ar = float(half_length), float(half_length) / float(aspect_ratio)
    nz = (
        max(12, min(64, round(4.0 * math.sqrt(float(aspect_ratio)) + 8.0)))
        if n_z is None else int(n_z)
    )
    uv, tris = _build_ring_unit_sphere_triangulation(nz, int(n_theta))
    ax, rot = np.array([ar, ar, cl]), None
    if abs(float(tilt_deg)) > 0.0:
        ang = math.radians(float(tilt_deg))
        ka = np.array([1.0, 0.7, 0.0]) / math.hypot(1.0, 0.7)
        km = np.array([
            [0.0, -ka[2], ka[1]], [ka[2], 0.0, -ka[0]], [-ka[1], ka[0], 0.0],
        ])
        rot = (
            np.eye(3) + math.sin(ang) * km
            + (2.0 * math.sin(0.5 * ang) ** 2) * (km @ km)
        )
    pv = (uv * ax[None, :]) @ rot.T if rot is not None else uv * ax[None, :]
    return _sample_tri_mesh(
        f"prolate_spheroid_ar{aspect_ratio:g}_{nz}x{n_theta}_q{quad_order}",
        pv, tris, quad_order, _make_ellipsoid_eval(uv, tris, ax, rot),
    )


def make_twisted_ribbon_tri_mesh(
    *, length_to_width: float = 30.0, width_to_thickness: float = 10.0,
    bend: float = 0.25, twist_rad: float = 0.75 * math.pi,
    n_z: int = 36, n_theta: int = 12, quad_order: int = 4, half_length: float = 1.0,
) -> TriangularSurfaceMesh:
    """Build a smooth closed bent & twisted non-circular flat ribbon mesh."""
    cl = float(half_length)
    aw, bt = cl / length_to_width, cl / (length_to_width * width_to_thickness)
    uv, tris = _build_ring_unit_sphere_triangulation(int(n_z), int(n_theta))

    def _map(
        q: np.ndarray, du: np.ndarray, dv: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        x0, y0, qz = aw * q[:, 0], bt * q[:, 1], q[:, 2]
        cp, sp = np.cos(twist_rad * qz), np.sin(twist_rad * qz)
        p3 = np.column_stack([
            x0 * cp - y0 * sp + bend * cl * np.cos(0.5 * math.pi * qz),
            x0 * sp + y0 * cp + 0.35 * bend * cl * np.sin(math.pi * qz), cl * qz,
        ])
        dxz = (
            twist_rad * (-x0 * sp - y0 * cp)
            - 0.5 * math.pi * bend * cl * np.sin(0.5 * math.pi * qz)
        )
        dyz = (
            twist_rad * (x0 * cp - y0 * sp)
            + 0.35 * math.pi * bend * cl * np.cos(math.pi * qz)
        )

        def _dp(dq: np.ndarray) -> np.ndarray:
            return np.column_stack([
                aw * cp * dq[:, 0] - bt * sp * dq[:, 1] + dxz * dq[:, 2],
                aw * sp * dq[:, 0] + bt * cp * dq[:, 1] + dyz * dq[:, 2],
                cl * dq[:, 2],
            ])

        return p3, _dp(du), _dp(dv)

    def _ev(ti: int, u: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        q, du, dv = _unit_sphere_tri_and_tangents(uv, tris, ti, u)
        xp, dxu, dxv = _map(q, du, dv)
        cr = np.cross(dxu, dxv)
        jac = np.linalg.norm(cr, axis=1)
        return xp, cr / jac[:, None], jac

    z0 = np.zeros_like(uv)
    nm = (
        f"twisted_ribbon_{length_to_width:g}x{width_to_thickness:g}"
        f"_{n_z}x{n_theta}_q{quad_order}"
    )
    return _sample_tri_mesh(nm, _map(uv, z0, z0)[0], tris, quad_order, _ev)


def make_two_fiber_bundle_tri_mesh(
    *, aspect_ratio: float = 30.0, gap: float = 1e-2, n_z: int = 28,
    n_theta: int = 10, quad_order: int = 4, half_length: float = 1.0,
) -> TriangularSurfaceMesh:
    """Build a 2-fiber close-to-touching slender prolate bundle mesh."""
    if gap <= 0.0:
        raise ValueError(f"gap must be > 0, got {gap!r}")
    fib = make_prolate_spheroid_tri_mesh(
        aspect_ratio=aspect_ratio, n_z=n_z, n_theta=n_theta,
        quad_order=quad_order, half_length=half_length,
    )
    nm = (
        f"two_fiber_bundle_ar{aspect_ratio:g}_gap{gap:g}"
        f"_{n_z}x{n_theta}_q{quad_order}"
    )
    return _make_pair_mesh(
        fib, 0, float(half_length) / float(aspect_ratio) + 0.5 * float(gap), nm,
    )


def make_three_spheres_tri_mesh(
    gap: float = 1e-2, *, subdivisions: int = 2, quad_order: int = 4,
    radius: float = 1.0, angle_deg: float = 17.0,
) -> TriangularSurfaceMesh:
    """Build three close-to-touching curved spheres in an equilateral trio."""
    if gap <= 0.0:
        raise ValueError(f"gap must be > 0, got {gap!r}")
    if radius <= 0.0:
        raise ValueError(f"radius must be > 0, got {radius!r}")
    base = make_icosphere_tri_mesh(
        subdivisions=subdivisions, quad_order=quad_order,
        axes=(radius, radius, radius),
    )
    return _make_equilateral_trio(
        base, radius, gap, angle_deg,
        f"three_spheres_gap{gap:g}_sub{subdivisions}_q{quad_order}",
    )


def make_concentric_shells_tri_mesh(
    radii: Sequence[float] = (1.0, 1.02, 1.04), *, subdivisions: int = 2,
    quad_order: int = 4, axes_scale: tuple[float, float, float] = (1.0, 1.0, 1.0),
) -> TriangularSurfaceMesh:
    """Build concentric nested curved shells sharing identical outward normals."""
    rv = [float(r) for r in radii]
    if len(rv) < 2:
        raise ValueError(f"radii must specify at least 2 shells, got {radii!r}")
    if any(r <= 0.0 for r in rv) or len(set(rv)) != len(rv):
        raise ValueError(f"radii must be positive and distinct, got {radii!r}")
    a0, a1, a2 = (float(a) for a in axes_scale)
    if a0 <= 0.0 or a1 <= 0.0 or a2 <= 0.0:
        raise ValueError(f"axes_scale entries must be > 0, got {axes_scale!r}")
    rs = "_".join(f"{r:g}" for r in rv)
    return combine_tri_meshes(
        [make_icosphere_tri_mesh(
            subdivisions=subdivisions, quad_order=quad_order,
            axes=(r * a0, r * a1, r * a2),
        ) for r in rv],
        name=f"concentric_shells_{rs}_sub{subdivisions}_q{quad_order}",
    )


def make_three_fiber_bundle_tri_mesh(
    *, aspect_ratio: float = 30.0, gap: float = 1e-2, n_z: int = 20,
    n_theta: int = 8, quad_order: int = 4, half_length: float = 1.0,
    angle_deg: float = 17.0,
) -> TriangularSurfaceMesh:
    """Build a 3-fiber close-to-touching slender bundle in an equilateral trio."""
    if gap <= 0.0:
        raise ValueError(f"gap must be > 0, got {gap!r}")
    if aspect_ratio < 1.0:
        raise ValueError(f"aspect_ratio must be >= 1, got {aspect_ratio!r}")
    fib = make_prolate_spheroid_tri_mesh(
        aspect_ratio=aspect_ratio, n_z=n_z, n_theta=n_theta,
        quad_order=quad_order, half_length=half_length,
    )
    nm = (
        f"three_fiber_bundle_ar{aspect_ratio:g}_gap{gap:g}"
        f"_{n_z}x{n_theta}_q{quad_order}"
    )
    return _make_equilateral_trio(
        fib, float(half_length) / float(aspect_ratio), gap, angle_deg, nm,
    )


def make_perforated_plate_tri_mesh(
    *, n_holes_x: int = 4, n_holes_y: int = 4, plate_width: float = 2.0,
    plate_height: float = 2.0, thickness: float = 0.06,
    hole_radius_ratio: float = 0.34, quad_order: int = 4, closed: bool = True,
) -> TriangularSurfaceMesh:
    """Build a triangulated thin perforated plate with ``nx*ny`` through-holes."""
    nx, ny = int(n_holes_x), int(n_holes_y)
    wp, hp, tp, rr = (
        float(plate_width), float(plate_height), float(thickness),
        float(hole_radius_ratio),
    )
    if nx < 1 or ny < 1:
        raise ValueError(f"n_holes_x/n_holes_y must be >= 1, got ({nx}, {ny})")
    if wp <= 0.0 or hp <= 0.0:
        raise ValueError(f"plate_width/plate_height must be > 0, got ({wp}, {hp})")
    if closed and tp <= 0.0:
        raise ValueError(f"thickness must be > 0 for closed plate, got {tp!r}")
    if not (0.05 <= rr <= 0.45):
        raise ValueError(f"hole_radius_ratio in [0.05, 0.45], got {rr!r}")
    dx, dy, rh = wp / nx, hp / ny, rr * min(wp / nx, hp / ny)
    zt, zb = (0.5 * tp if closed else 0.0), -0.5 * tp
    vl: list[tuple[float, float, float]] = []
    gid: tuple[dict[tuple[int, int], int], dict[tuple[int, int], int]] = ({}, {})

    def _gv(gx: int, gy: int, top: bool) -> int:
        tbl = gid[0 if top else 1]
        if (gx, gy) not in tbl:
            tbl[(gx, gy)] = len(vl)
            vl.append((
                -0.5 * wp + 0.5 * gx * dx, -0.5 * hp + 0.5 * gy * dy,
                zt if top else zb,
            ))
        return tbl[(gx, gy)]

    tl: list[tuple[int, int, int]] = []
    occw = ((2, 1), (2, 2), (1, 2), (0, 2), (0, 1), (0, 0), (1, 0), (2, 0))
    angs = [k * (0.25 * math.pi) for k in range(8)]

    def _ring(cx: float, cy: float, z: float) -> list[int]:
        b = len(vl)
        vl.extend((cx + rh * math.cos(a), cy + rh * math.sin(a), z) for a in angs)
        return list(range(b, b + 8))

    for ix in range(nx):
        cx = -0.5 * wp + (ix + 0.5) * dx
        for iy in range(ny):
            cy = -0.5 * hp + (iy + 0.5) * dy
            ot = [_gv(2 * ix + x, 2 * iy + y, True) for x, y in occw]
            it = _ring(cx, cy, zt)
            for k in range(8):
                kn = (k + 1) % 8
                tl.extend(((it[k], ot[k], ot[kn]), (it[k], ot[kn], it[kn])))
            if closed:
                ob = [_gv(2 * ix + x, 2 * iy + y, False) for x, y in occw]
                ib = _ring(cx, cy, zb)
                for k in range(8):
                    kn = (k + 1) % 8
                    tl.extend((
                        (ib[k], ob[kn], ob[k]), (ib[k], ib[kn], ob[kn]),
                        (it[k], it[kn], ib[kn]), (it[k], ib[kn], ib[k]),
                    ))
    if closed:
        perim = (
            [(gx, 0) for gx in range(2 * nx)]
            + [(2 * nx, gy) for gy in range(2 * ny)]
            + [(gx, 2 * ny) for gx in range(2 * nx, 0, -1)]
            + [(0, gy) for gy in range(2 * ny, 0, -1)]
        )
        for i_p, ga in enumerate(perim):
            gb = perim[(i_p + 1) % len(perim)]
            ta, tb, ba, bb = gid[0][ga], gid[0][gb], gid[1][ga], gid[1][gb]
            tl.extend(((ta, ba, bb), (ta, bb, tb)))
    verts, tris = np.asarray(vl), np.asarray(tl, np.int64)
    v0 = verts[tris[:, 0]]
    e1, e2 = verts[tris[:, 1]] - v0, verts[tris[:, 2]] - v0
    cr = np.cross(e1, e2)
    jac = np.linalg.norm(cr, axis=1)
    nrm = cr / np.maximum(jac[:, None], 1e-30)

    def _ev(ti: int, uv: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        x = (
            v0[ti : ti + 1] + uv[:, 0:1] * e1[ti : ti + 1]
            + uv[:, 1:2] * e2[ti : ti + 1]
        )
        return x, np.repeat(nrm[ti : ti + 1], uv.shape[0], axis=0), np.full(
            uv.shape[0], float(jac[ti]),
        )

    tag = "closed" if closed else "open"
    return _sample_tri_mesh(
        f"perforated_plate_{nx}x{ny}_{tag}_t{tp:g}_q{quad_order}",
        verts, tris, quad_order, _ev,
    )
