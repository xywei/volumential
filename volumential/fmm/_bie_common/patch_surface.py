# SPDX-License-Identifier: MIT
"""Shared intrinsic quad-patch surface geometry, charts, and upsampling."""

from __future__ import annotations

import math
from collections.abc import Callable
from dataclasses import dataclass
from typing import Literal

import numpy as np

from volumential.fmm._bie_common.dispatch import as_f64
from volumential.fmm._bie_common.quadrature import (
    cached_leggauss,
    eval_intrinsic_patch_chart_batched,
    lagrange_1d_val_deriv,
)


PairKind = Literal["edge_sharing", "vertex_sharing", "near_non_touching"]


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
    """Construct a blind :class:`IntrinsicPatchSurface` from nodal coords."""
    if quad_order < 2:
        raise ValueError(f"quad_order must be >= 2, got {quad_order!r}")
    pn, nb = as_f64(panel_nodes), quad_order * quad_order
    if pn.ndim != 3 or pn.shape[1:] != (nb, 3):
        raise ValueError(f"Expected (n_panels, {nb}, 3), got {pn.shape}")
    n_p = int(pn.shape[0])
    glx, glw = cached_leggauss(quad_order)
    gu, gv = np.meshgrid(glx, glx, indexing="ij")
    wr = (glw[:, None] * glw[None]).ravel()
    lu, du = lagrange_1d_val_deriv(glx, gu.ravel())
    lv, dv = lagrange_1d_val_deriv(glx, gv.ravel())
    pg = pn.reshape(n_p, quad_order, quad_order, 3)
    _, pnrm, pjac = eval_intrinsic_patch_chart_batched(pg, lu, du, lv, dv)
    pw = pjac * wr[None]
    if float(np.sum(np.sum(pn * pnrm, axis=-1) * pw)) < 0.0:
        pg = np.ascontiguousarray(pg[:, :, ::-1, :])
        pn = np.ascontiguousarray(pg.reshape(n_p, nb, 3))
        _, pnrm, pjac = eval_intrinsic_patch_chart_batched(pg, lu, du, lv, dv)
        pw = pjac * wr[None]
    ym = np.ascontiguousarray(pn.transpose(1, 0, 2).reshape(nb, n_p * 3))
    dyu = ((du[:, :, None] * lv[:, None]).reshape(nb, nb) @ ym).reshape(nb, n_p, 3)
    dyv = ((lu[:, :, None] * dv[:, None]).reshape(nb, nb) @ ym).reshape(nb, n_p, 3)
    g11, g12, g22 = (
        np.sum(dyu * dyu, -1),
        np.sum(dyu * dyv, -1),
        np.sum(dyv * dyv, -1),
    )
    disc = np.sqrt(np.maximum(0.0, (g11 - g22) ** 2 + 4.0 * g12 * g12))
    aniso = float(
        np.sqrt(np.max((g11 + g22 + disc) / np.maximum(g11 + g22 - disc, 1e-30)))
    )
    pcor = eval_intrinsic_patch_chart_batched(
        pg,
        *lagrange_1d_val_deriv(glx, np.array([-1.0, 1.0, -1.0, 1.0])),
        *lagrange_1d_val_deriv(glx, np.array([-1.0, -1.0, 1.0, 1.0])),
    )[0]
    pwid, pctr = np.sqrt(np.sum(pw, axis=1)), np.mean(pn, axis=1)
    prad = np.maximum(
        np.max(np.linalg.norm(pn - pctr[:, None], axis=-1), axis=1),
        np.max(np.linalg.norm(pcor - pctr[:, None], axis=-1), axis=1),
    )
    cd = np.linalg.norm(pctr[:, None] - pctr[None], axis=-1)
    ctol = max(1e-2 * float(np.min(pwid)), 1e-6)
    touch: list[tuple[int, ...]] = []
    pad_f = max(0.5, near_gap_factor + 0.2)
    for i in range(n_p):
        mh = np.maximum(pwid[i], pwid)
        cm = cd[i] <= prad[i] + prad + pad_f * mh
        cm[i] = False
        nbi = [
            j
            for j in map(int, np.flatnonzero(cm))
            if float(np.min(np.linalg.norm(
                pcor[i][:, None] - pcor[j][None], axis=-1
            ))) <= ctol
            or (
                float(cd[i, j] - prad[i] - prad[j]) <= near_gap_factor * float(mh[j])
                and float(np.min(np.linalg.norm(
                    pn[i][:, None] - pn[j][None], axis=-1
                ))) <= near_gap_factor * float(mh[j])
            )
        ]
        touch.append(tuple(sorted(nbi)))
    return IntrinsicPatchSurface(
        name, n_p, int(quad_order), as_f64(glx), as_f64(glw), as_f64(pn),
        as_f64(pnrm), as_f64(pjac), as_f64(pw), as_f64(pcor), as_f64(pctr),
        as_f64(prad), as_f64(pwid), tuple(touch), aniso,
    )


def _rhombic_dodecahedron_faces() -> np.ndarray:
    """Return the 12 outward-oriented rhombic faces covering the unit sphere."""
    faces = []
    for ax in range(3):
        a1, a2 = (ax + 1) % 3, (ax + 2) % 3
        for s1 in (-1.0, 1.0):
            for s2 in (-1.0, 1.0):
                c0, o1, o2, n0 = (np.zeros(3) for _ in range(4))
                c0[ax], c0[a1], c0[a2] = -1.0, s1, s2
                c1 = c0.copy()
                c1[ax] = 1.0
                o1[a1], o2[a2], n0[a1], n0[a2] = 2.0 * s1, 2.0 * s2, s1, s2
                v10, v01 = (
                    (o2, o1)
                    if float(np.dot(np.cross(o1 - c0, o2 - c0), n0)) < 0
                    else (o1, o2)
                )
                faces.append(np.stack([c0, v10, v01, c1], axis=0))
    return np.stack(faces, axis=0)


def _sample_sphere_mapped_patches(
    m: int, q: int, map_unit_sphere: Callable[[np.ndarray], np.ndarray]
) -> np.ndarray:
    if m < 1:
        raise ValueError("panels_per_face_side must be >= 1")
    glx = cached_leggauss(q)[0]
    ur, vr = (a.ravel() for a in np.meshgrid(glx, glx, indexing="ij"))
    ed = np.linspace(-1.0, 1.0, int(m) + 1)
    mid = 0.5 * (ed[:-1, None] + ed[1:, None])
    hf = 0.5 * (ed[1:, None] - ed[:-1, None])
    ua, va = mid + hf * ur, mid + hf * vr
    omu, opu = 0.5 * (1.0 - ua[:, None]), 0.5 * (1.0 + ua[:, None])
    omv, opv = 0.5 * (1.0 - va[None]), 0.5 * (1.0 + va[None])
    w4 = np.stack([omu * omv, opu * omv, omu * opv, opu * opv], -1)
    qpts = np.einsum(
        "knw,fwd->fknd", w4.reshape(m * m, -1, 4), _rhombic_dodecahedron_faces()
    ).reshape(-1, 3)
    unit = qpts / np.linalg.norm(qpts, axis=-1, keepdims=True)
    return map_unit_sphere(unit).reshape(12 * m * m, q * q, 3)


def make_sphere_patch_surface(
    panels_per_face_side: int = 2, quad_order: int = 10, *, radius: float = 1.0
) -> IntrinsicPatchSurface:
    """Build a blind intrinsic-chart 3D sphere with ``12 * m^2`` patches."""
    return build_intrinsic_patch_surface(
        _sample_sphere_mapped_patches(
            panels_per_face_side, quad_order, lambda q: float(radius) * q
        ),
        quad_order,
        name=f"sphere_r{radius:g}_m{panels_per_face_side}_q{quad_order}",
    )


def make_ellipsoid_patch_surface(
    panels_per_face_side: int = 4,
    quad_order: int = 10,
    *,
    axes: tuple[float, float, float] = (1.0, 1.5, 2.5),
) -> IntrinsicPatchSurface:
    """Build a blind intrinsic-chart 3D ellipsoid with semi-axes ``axes``."""
    ax = np.asarray(axes, dtype=np.float64)
    if ax.shape != (3,) or np.any(ax <= 0.0):
        raise ValueError(f"axes must be three positive floats, got {axes!r}")
    a0, a1, a2 = axes
    nm = f"ellipsoid_{a0:g}_{a1:g}_{a2:g}_m{panels_per_face_side}_q{quad_order}"
    return build_intrinsic_patch_surface(
        _sample_sphere_mapped_patches(
            panels_per_face_side, quad_order, lambda q: q * ax[None]
        ),
        quad_order,
        name=nm,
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
    glx = cached_leggauss(quad_order)[0]
    ur, vr = (a.ravel() for a in np.meshgrid(glx, glx, indexing="ij"))
    te = np.linspace(0.0, 2 * math.pi, n_u + 1)
    pe = np.linspace(0.0, 2 * math.pi, n_v + 1)
    th = (
        0.5 * (te[:-1, None] + te[1:, None])
        + 0.5 * (te[1:, None] - te[:-1, None]) * ur
    )[:, None, :]
    ph = (
        0.5 * (pe[:-1, None] + pe[1:, None])
        + 0.5 * (pe[1:, None] - pe[:-1, None]) * vr
    )[None, :, :]
    rm = minor_radius + wave_amp * np.cos(wave_m * th + wave_n * ph)
    rho = major_radius + rm * np.cos(ph)
    out = np.stack([rho * np.cos(th), rho * np.sin(th), rm * np.sin(ph)], -1)
    return build_intrinsic_patch_surface(
        out.reshape(n_u * n_v, quad_order * quad_order, 3),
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
    """Vectorized active-set projected Gauss--Newton closest point."""
    xt, q = np.asarray(x_targets, dtype=np.float64), len(gl_x)
    gu, gv = np.meshgrid(gl_x, gl_x, indexing="ij")
    i0 = np.argmin(np.sum((xt[:, None] - panel_nodes[None]) ** 2, -1), 1)
    u, v = gu.ravel()[i0].copy(), gv.ravel()[i0].copy()
    ym = np.ascontiguousarray(panel_nodes.reshape(q, q * 3))

    def _ev(
        uu: np.ndarray, vv: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        m = len(uu)
        lu, du = lagrange_1d_val_deriv(gl_x, uu)
        lv, dv = lagrange_1d_val_deriv(gl_x, vv)
        tl, tdu = (lu @ ym).reshape(m, q, 3), (du @ ym).reshape(m, q, 3)
        return (
            np.sum(tl * lv[:, :, None], 1),
            np.sum(tdu * lv[:, :, None], 1),
            np.sum(tl * dv[:, :, None], 1),
        )

    act = np.arange(len(xt), dtype=np.int64)
    for _ in range(n_iter):
        if len(act) == 0:
            break
        ua, va = u[act], v[act]
        y, duv, dvv = _ev(ua, va)
        res = y - xt[act]
        g11, g12, g22 = (
            np.sum(duv * duv, -1),
            np.sum(duv * dvv, -1),
            np.sum(dvv * dvv, -1),
        )
        r1, r2 = -np.sum(duv * res, -1), -np.sum(dvv * res, -1)
        uf = ((ua <= -1 + 1e-13) & (r1 < 0)) | ((ua >= 1 - 1e-13) & (r1 > 0))
        vf = ((va <= -1 + 1e-13) & (r2 < 0)) | ((va >= 1 - 1e-13) & (r2 > 0))
        det = g11 * g22 - g12 * g12
        sd = np.where(det > 1e-30, det, 1.0)
        su = np.where(
            uf,
            0.0,
            np.where(
                vf,
                r1 / np.maximum(g11, 1e-30),
                np.where(det > 1e-30, (g22 * r1 - g12 * r2) / sd, 0.0),
            ),
        )
        sv = np.where(
            vf,
            0.0,
            np.where(
                uf,
                r2 / np.maximum(g22, 1e-30),
                np.where(det > 1e-30, (-g12 * r1 + g11 * r2) / sd, 0.0),
            ),
        )
        un, vn = np.clip(ua + su, -1.0, 1.0), np.clip(va + sv, -1.0, 1.0)
        u[act], v[act] = un, vn
        act = act[np.abs(un - ua) + np.abs(vn - va) >= 1e-13]
    y, duv, dvv = _ev(u, v)
    dist = np.linalg.norm(xt - y, axis=-1)
    g11, g12, g22 = (
        np.sum(duv * duv, -1),
        np.sum(duv * dvv, -1),
        np.sum(dvv * dvv, -1),
    )
    dsq = np.sqrt(np.maximum(0.0, (g11 - g22) ** 2 + 4.0 * g12 * g12))
    return u, v, dist, dist / np.sqrt(np.maximum(0.5 * (g11 + g22 - dsq), 1e-30))


def compute_panel_corners(surface: IntrinsicPatchSurface) -> np.ndarray:
    """Return the 4 physical corners of every panel in ``surface``."""
    return surface.panel_corners


def classify_panel_pair(
    surface: IntrinsicPatchSurface,
    i: int,
    j: int,
    *,
    panel_corners: np.ndarray | None = None,
) -> PairKind:
    """Classify a pair of distinct panels ``(i, j)`` geometrically."""
    if j not in surface.touching_neighbors[i]:
        return "near_non_touching"
    cor = surface.panel_corners if panel_corners is None else panel_corners
    d = np.linalg.norm(cor[i][:, None] - cor[j][None], axis=-1)
    hm = min(float(surface.panel_widths[i]), float(surface.panel_widths[j]))
    n_sh = int(np.sum(np.min(d, axis=1) < 0.02 * max(hm, 1e-12)))
    if n_sh >= 2:
        return "edge_sharing"
    return "vertex_sharing" if n_sh == 1 else "near_non_touching"


def build_upsampling_table(
    surface: IntrinsicPatchSurface, q_out: int, *, retain_l2d: bool = False
) -> tuple[
    np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray | None, int, int
]:
    """Build panel-local upsampled chart nodes, normals, weights, and basis."""
    n_p, q, mo = surface.n_panels, surface.quad_order, q_out * q_out
    gx, gw = cached_leggauss(q_out)
    u1, _ = lagrange_1d_val_deriv(surface.gl_x, gx)
    gu, gv = np.meshgrid(gx, gx, indexing="ij")
    lu, du = lagrange_1d_val_deriv(surface.gl_x, gu.ravel())
    lv, dv = lagrange_1d_val_deriv(surface.gl_x, gv.ravel())
    pts, nrm, jac = eval_intrinsic_patch_chart_batched(
        surface.panel_nodes.reshape(n_p, q, q, 3), lu, du, lv, dv
    )
    un, unrm = as_f64(pts), as_f64(nrm)
    uw = as_f64(jac * (gw[:, None] * gw[None]).ravel()[None])
    l2d = (
        as_f64((lu[:, :, None] * lv[:, None]).reshape(mo, surface.n_b))
        if retain_l2d
        else None
    )
    sfl = int(18 * n_p * mo * surface.n_b + n_p * mo * 16)
    st = int(
        un.size + unrm.size + uw.size + u1.size + (0 if l2d is None else l2d.size)
    )
    return as_f64(u1), un, unrm, uw, l2d, sfl, st
