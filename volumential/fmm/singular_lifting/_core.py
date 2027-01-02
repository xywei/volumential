# SPDX-License-Identifier: MIT
"""Core types, iterated kernels, normal-collar collapse, and boundary meshes."""

from __future__ import annotations

import itertools
import math
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

import numpy as np
from scipy.special import roots_jacobi

from volumential.fmm._bie_common.quadrature import (
    _composite_gl,
    cached_leggauss,
    gl_sphere_quadrature,
)


_INV_2PI: float = 1.0 / (2.0 * math.pi)
_INV_4PI: float = 1.0 / (4.0 * math.pi)
_INV_8PI: float = 1.0 / (8.0 * math.pi)


def _as_points(arr: np.ndarray, ndim: int) -> np.ndarray:
    pts = np.asarray(arr, dtype=np.float64)
    if pts.ndim == 1 and pts.shape[0] == ndim:
        return pts.reshape(1, ndim)
    if pts.ndim != 2 or pts.shape[1] != ndim:
        raise ValueError(f"Expected shape (n, {ndim}), got {pts.shape}.")
    return pts


def _safe_log_s(s: np.ndarray) -> np.ndarray:
    return np.where(s > 0.0, np.log(np.where(s > 0.0, s, 1.0)), 0.0)


@dataclass(frozen=True)
class BoxField:
    """Smooth volume-box component :math:`u_{\\mathrm{box}}` of a composite field."""

    ndim: int
    eval_fn: Callable[[np.ndarray], np.ndarray]
    n_boxes: int = 0
    order: int = 0
    description: str = ""
    metadata: dict[str, Any] = field(default_factory=dict)

    def evaluate(self, targets: np.ndarray) -> np.ndarray:
        """Evaluate the smooth volume component at *targets*."""
        return np.asarray(self.eval_fn(_as_points(targets, self.ndim)))


@dataclass(frozen=True)
class SingularField:
    """Singular lifted or collapsed component :math:`u_{\\mathrm{sing}}`."""

    ndim: int
    kind: str
    eval_fn: Callable[[np.ndarray], np.ndarray]
    n_boundary_nodes: int = 0
    description: str = ""
    metadata: dict[str, Any] = field(default_factory=dict)

    def evaluate(self, targets: np.ndarray) -> np.ndarray:
        """Evaluate the singular component at *targets*."""
        return np.asarray(self.eval_fn(_as_points(targets, self.ndim)))


@dataclass(frozen=True)
class CompositeField:
    """Direct-sum field :math:`u = u_{\\mathrm{box}} \\oplus u_{\\mathrm{sing}}`."""

    box_field: BoxField | Callable[[np.ndarray], np.ndarray] | np.ndarray | None
    singular_field: (
        SingularField | Callable[[np.ndarray], np.ndarray] | np.ndarray | None
    )

    @staticmethod
    def _eval_part(part: Any, targets: np.ndarray) -> np.ndarray | None:
        if part is None:
            return None
        if isinstance(part, (BoxField, SingularField)):
            return part.evaluate(targets)
        return np.asarray(part(targets) if callable(part) else part)

    def evaluate_components(
        self, targets: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray]:
        """Evaluate ``(u_box, u_sing)`` separately at *targets*."""
        pts = np.asarray(targets, dtype=np.float64)
        ub = self._eval_part(self.box_field, pts)
        us = self._eval_part(self.singular_field, pts)
        if ub is None and us is None:
            z = np.zeros(pts.shape[0] if pts.ndim >= 2 else 1)
            return z, z.copy()
        if ub is None:
            assert us is not None
            return np.zeros_like(us), us
        return (ub, np.zeros_like(ub)) if us is None else (ub, us)

    def evaluate(self, targets: np.ndarray) -> np.ndarray:
        """Evaluate :math:`u_{\\mathrm{box}} + u_{\\mathrm{sing}}` at *targets*."""
        ub, us = self.evaluate_components(targets)
        return ub + us

    def summary(self) -> dict[str, Any]:
        """Return a structured summary of box and singular field metadata."""
        bf = self.box_field if isinstance(self.box_field, BoxField) else None
        sf = (
            self.singular_field
            if isinstance(self.singular_field, SingularField) else None
        )
        return {
            "has_box_field": self.box_field is not None,
            "has_singular_field": self.singular_field is not None,
            "n_boxes": bf.n_boxes if bf is not None else 0,
            "box_order": bf.order if bf is not None else 0,
            "n_boundary_nodes": sf.n_boundary_nodes if sf is not None else 0,
            "singular_kind": sf.kind if sf is not None else None,
            "zero_volume_grading": True,
        }


@dataclass(frozen=True)
class BoundaryMesh2D:
    """Quadrature discretization of a 2D closed curve :math:`\\partial\\Omega`."""

    points: np.ndarray
    normals: np.ndarray
    weights: np.ndarray
    curvatures: np.ndarray | None = None


@dataclass(frozen=True)
class BoundaryMesh3D:
    """Quadrature discretization of a 3D closed surface :math:`\\partial\\Omega`."""

    points: np.ndarray
    normals: np.ndarray
    weights: np.ndarray
    mean_curvature: np.ndarray | None = None
    gauss_curvature: np.ndarray | None = None


def laplace_green_2d(r: np.ndarray | float) -> np.ndarray:
    """Evaluate 2D Laplace Green's function :math:`G(r) = (2\\pi)^{-1}\\log r`."""
    return _INV_2PI * np.log(np.asarray(r, dtype=np.float64))


def laplace_iterated_kernel_2d(r: np.ndarray | float, order: int = 1) -> np.ndarray:
    """Evaluate 2D polyharmonic iterated kernel :math:`H^{(m)}(r)`."""
    if order < 0:
        raise ValueError(f"order must be >= 0, got {order}.")
    ra = np.asarray(r, dtype=np.float64)
    if order == 0:
        return laplace_green_2d(ra)
    hm = sum(1.0 / j for j in range(1, order + 1))
    den = 2.0 * math.pi * (4.0**order) * (math.factorial(order) ** 2)
    return np.where(
        ra > 0.0, (ra ** (2 * order) / den) * (_safe_log_s(ra) - hm), 0.0
    )


def laplace_green_3d(r: np.ndarray | float) -> np.ndarray:
    """Evaluate 3D Laplace Green's function :math:`G(r) = -\\frac{1}{4\\pi r}`."""
    return -_INV_4PI / np.asarray(r, dtype=np.float64)


def laplace_iterated_kernel_3d(r: np.ndarray | float, order: int = 1) -> np.ndarray:
    """Evaluate 3D polyharmonic iterated kernel :math:`H^{(m)}(r)`."""
    if order < 0:
        raise ValueError(f"order must be >= 0, got {order}.")
    ra = np.asarray(r, dtype=np.float64)
    if order == 0:
        return laplace_green_3d(ra)
    return -(ra ** (2 * order - 1)) / (4.0 * math.pi * math.factorial(2 * order))


def helmholtz_green_3d(
    r: np.ndarray | float, wavenumber: complex | float
) -> np.ndarray:
    """Evaluate 3D Helmholtz Green's function :math:`G_k(r) = -e^{ikr}/(4\\pi r)`."""
    ra = np.asarray(r, dtype=np.float64)
    return -_INV_4PI * np.exp(1j * complex(wavenumber) * ra) / ra


def helmholtz_iterated_kernel_3d(
    r: np.ndarray | float, wavenumber: complex | float
) -> tuple[np.ndarray, np.ndarray]:
    """Evaluate 3D Helmholtz iterated kernel :math:`H_k(r)` and :math:`H_k'(r)`."""
    k = complex(wavenumber)
    if k == 0.0:
        raise ValueError("wavenumber must be nonzero for Helmholtz kernel.")
    e = np.exp(1j * k * np.asarray(r, dtype=np.float64))
    return (1j * _INV_8PI / k) * e, -_INV_8PI * e


def _polyharmonic_radial_jet(ndim: int, s: np.ndarray) -> tuple[np.ndarray, ...]:
    """Return ``(f1, f1p, f2, f2p, f2pp, f3p, f3pp, f3ppp)`` in 2D or 3D."""
    if ndim == 2:
        ls, pos = _safe_log_s(s), s > 0.0
        c1, c2 = 1.0 / (16 * math.pi), 1.0 / (256 * math.pi)
        c3 = 1.0 / (9216 * math.pi)
        return (
            c1 * s * (ls - 2), np.where(pos, c1 * (ls - 1), 0.0),
            c2 * (s**2) * (ls - 3), c2 * s * (2 * ls - 5),
            np.where(pos, c2 * (2 * ls - 3), 0.0),
            c3 * (s**2) * (3 * ls - 10), c3 * s * (6 * ls - 17),
            np.where(pos, c3 * (6 * ls - 11), 0.0),
        )
    r = np.sqrt(s)
    ir, r3 = np.where(r > 0.0, 1.0 / np.where(r > 0.0, r, 1.0), 0.0), r**3
    return (
        -r * _INV_8PI, -ir / (16 * math.pi), -r3 / (96 * math.pi),
        -r / (64 * math.pi), -ir / (128 * math.pi), -r3 / (1152 * math.pi),
        -r / (768 * math.pi), -ir / (1536 * math.pi),
    )


def _iterated_green_lift_impl(
    ndim: int, targets: np.ndarray, boundary_points: np.ndarray,
    boundary_normals: np.ndarray, boundary_weights: np.ndarray,
    w_boundary: np.ndarray, dn_w_boundary: np.ndarray, *,
    kernel: str = "laplace", wavenumber: complex | float = 0.0,
) -> np.ndarray:
    x, y, nv = (
        _as_points(a, ndim) for a in (targets, boundary_points, boundary_normals)
    )
    diff = y[None, :, :] - x[:, None, :]
    s, nd = np.sum(diff * diff, axis=-1), np.sum(diff * nv[None, :, :], axis=-1)
    if ndim == 2:
        ls, c1 = _safe_log_s(s), 1.0 / (16.0 * math.pi)
        h_val = c1 * s * (ls - 2.0)
        dn_h = np.where(s > 0.0, (2.0 * c1) * (ls - 1.0) * nd, 0.0)
    else:
        r = np.sqrt(s)
        ir = np.where(r > 0.0, 1.0 / np.where(r > 0.0, r, 1.0), 0.0)
        if kernel == "laplace":
            h_val, dn_h = -_INV_8PI * r, -_INV_8PI * ir * nd
        elif kernel == "helmholtz":
            h_val, dh = helmholtz_iterated_kernel_3d(r, wavenumber)
            dn_h = dh * ir * nd
        else:
            raise ValueError(
                f"Unsupported kernel {kernel!r}; expected laplace or helmholtz."
            )
    wb, dnw = np.asarray(w_boundary), np.asarray(dn_w_boundary)
    return (dn_h * wb[None, :] - h_val * dnw[None, :]) @ np.asarray(
        boundary_weights, dtype=np.float64
    )


def iterated_green_lift_2d(
    targets: np.ndarray, boundary_points: np.ndarray, boundary_normals: np.ndarray,
    boundary_weights: np.ndarray, w_boundary: np.ndarray, dn_w_boundary: np.ndarray,
) -> np.ndarray:
    """Lift a 2D Laplace volume potential of a harmonic field onto the boundary."""
    return _iterated_green_lift_impl(
        2, targets, boundary_points, boundary_normals,
        boundary_weights, w_boundary, dn_w_boundary,
    )


def iterated_green_lift_3d(
    targets: np.ndarray, boundary_points: np.ndarray, boundary_normals: np.ndarray,
    boundary_weights: np.ndarray, w_boundary: np.ndarray, dn_w_boundary: np.ndarray,
    *, kernel: str = "laplace", wavenumber: complex | float = 0.0,
) -> np.ndarray:
    """Lift a 3D Laplace/Helmholtz volume potential onto :math:`\\partial\\Omega`."""
    return _iterated_green_lift_impl(
        3, targets, boundary_points, boundary_normals, boundary_weights,
        w_boundary, dn_w_boundary, kernel=kernel, wavenumber=wavenumber,
    )


def _build_lift_field(
    ndim: int, boundary: BoundaryMesh2D | BoundaryMesh3D,
    w_boundary: np.ndarray, dn_w_boundary: np.ndarray, *,
    kernel: str = "laplace", wavenumber: complex | float = 0.0,
    description: str, meta: dict[str, Any],
) -> SingularField:
    wb, dnw = np.asarray(w_boundary).copy(), np.asarray(dn_w_boundary).copy()
    return SingularField(
        ndim, "iterated_green_lift",
        lambda t: _iterated_green_lift_impl(
            ndim, t, boundary.points, boundary.normals, boundary.weights,
            wb, dnw, kernel=kernel, wavenumber=wavenumber,
        ),
        boundary.points.shape[0], description, meta,
    )


def build_iterated_green_lift_field_2d(
    boundary: BoundaryMesh2D, w_boundary: np.ndarray, dn_w_boundary: np.ndarray, *,
    description: str = "2D Laplace iterated-kernel Green lift",
) -> SingularField:
    """Wrap :func:`iterated_green_lift_2d` as a :class:`SingularField`."""
    return _build_lift_field(
        2, boundary, w_boundary, dn_w_boundary,
        description=description, meta={"kernel": "laplace"},
    )


def build_iterated_green_lift_field_3d(
    boundary: BoundaryMesh3D, w_boundary: np.ndarray, dn_w_boundary: np.ndarray, *,
    kernel: str = "laplace", wavenumber: complex | float = 0.0,
    description: str = "3D iterated-kernel Green lift",
) -> SingularField:
    """Wrap :func:`iterated_green_lift_3d` as a :class:`SingularField`."""
    return _build_lift_field(
        3, boundary, w_boundary, dn_w_boundary, kernel=kernel,
        wavenumber=wavenumber, description=description,
        meta={"kernel": kernel, "wavenumber": wavenumber},
    )


def _normal_collar_collapse_impl(
    ndim: int, targets: np.ndarray, boundary_points: np.ndarray,
    boundary_normals: np.ndarray, boundary_weights: np.ndarray,
    g_boundary: np.ndarray, *, alpha: float, delta: float,
    jac_fn: Callable[[float], np.ndarray],
    cutoff_fn: Callable[[np.ndarray], np.ndarray] | None = None,
    n_normal: int = 16,
) -> np.ndarray:
    if alpha <= -1.0 or delta <= 0.0:
        raise ValueError(f"Need alpha > -1 and delta > 0, got {(alpha, delta)}.")
    x, yb, nb = (
        _as_points(a, ndim) for a in (targets, boundary_points, boundary_normals)
    )
    gw = (
        np.asarray(g_boundary, dtype=np.float64)
        * np.asarray(boundary_weights, dtype=np.float64)
    )
    tn, tw = roots_jacobi(n_normal, 0.0, float(alpha))
    tau = 0.5 * (1.0 + tn)
    chi = (
        np.ones_like(tau)
        if cutoff_fn is None else np.asarray(cutoff_fn(tau), dtype=np.float64)
    )
    bw = ((0.5 * delta) ** (alpha + 1.0)) * tw * chi
    out = np.zeros(x.shape[0])
    g_fn = laplace_green_2d if ndim == 2 else laplace_green_3d
    for dk, wk in zip(delta * tau, bw, strict=True):
        diff = (yb - dk * nb)[None, :, :] - x[:, None, :]
        out += wk * (g_fn(np.linalg.norm(diff, axis=-1)) @ (jac_fn(float(dk)) * gw))
    return out


def normal_collar_collapse_2d(
    targets: np.ndarray, boundary_points: np.ndarray, boundary_normals: np.ndarray,
    boundary_weights: np.ndarray, g_boundary: np.ndarray, *, alpha: float,
    delta: float, curvatures: np.ndarray | float = 1.0,
    cutoff_fn: Callable[[np.ndarray], np.ndarray] | None = None, n_normal: int = 16,
) -> np.ndarray:
    """Collapse a 2D boundary-cusp collar volume integral onto the boundary."""
    yb = _as_points(boundary_points, 2)
    kap = np.broadcast_to(np.asarray(curvatures, dtype=np.float64), (yb.shape[0],))
    return _normal_collar_collapse_impl(
        2, targets, yb, boundary_normals, boundary_weights, g_boundary,
        alpha=alpha, delta=delta, jac_fn=lambda dk: 1.0 - kap * dk,
        cutoff_fn=cutoff_fn, n_normal=n_normal,
    )


def normal_collar_collapse_3d(
    targets: np.ndarray, boundary_points: np.ndarray, boundary_normals: np.ndarray,
    boundary_weights: np.ndarray, g_boundary: np.ndarray, *, alpha: float,
    delta: float, mean_curvature: np.ndarray | float = 1.0,
    gauss_curvature: np.ndarray | float = 1.0,
    cutoff_fn: Callable[[np.ndarray], np.ndarray] | None = None, n_normal: int = 16,
) -> np.ndarray:
    """Collapse a 3D boundary-cusp collar volume integral onto the boundary."""
    yb = _as_points(boundary_points, 3)
    hm = np.broadcast_to(
        np.asarray(mean_curvature, dtype=np.float64), (yb.shape[0],)
    )
    kg = np.broadcast_to(
        np.asarray(gauss_curvature, dtype=np.float64), (yb.shape[0],)
    )
    return _normal_collar_collapse_impl(
        3, targets, yb, boundary_normals, boundary_weights, g_boundary,
        alpha=alpha, delta=delta,
        jac_fn=lambda dk: 1.0 - 2.0 * hm * dk + kg * (dk * dk),
        cutoff_fn=cutoff_fn, n_normal=n_normal,
    )


def _make_collar_field(
    ndim: int, n_nodes: int, fn: Callable[[np.ndarray], np.ndarray],
    alpha: float, delta: float, n_normal: int,
) -> SingularField:
    return SingularField(
        ndim, "normal_collar_collapse", fn, n_nodes,
        f"{ndim}D normal-collar collapse "
        f"(alpha={alpha}, delta={delta}, n_normal={n_normal})",
        {"alpha": alpha, "delta": delta, "n_normal": n_normal},
    )


def build_normal_collar_field_2d(
    boundary: BoundaryMesh2D, g_boundary: np.ndarray, *, alpha: float, delta: float,
    cutoff_fn: Callable[[np.ndarray], np.ndarray] | None = None, n_normal: int = 16,
) -> SingularField:
    """Wrap :func:`normal_collar_collapse_2d` as a :class:`SingularField`."""
    if boundary.curvatures is None:
        raise ValueError("boundary.curvatures required for 2D collar collapse.")
    gb = np.asarray(g_boundary, dtype=np.float64).copy()
    curv = np.asarray(boundary.curvatures, dtype=np.float64).copy()
    return _make_collar_field(
        2, boundary.points.shape[0],
        lambda t: normal_collar_collapse_2d(
            t, boundary.points, boundary.normals, boundary.weights, gb,
            alpha=alpha, delta=delta, curvatures=curv,
            cutoff_fn=cutoff_fn, n_normal=n_normal,
        ), alpha, delta, n_normal,
    )


def build_normal_collar_field_3d(
    boundary: BoundaryMesh3D, g_boundary: np.ndarray, *, alpha: float, delta: float,
    cutoff_fn: Callable[[np.ndarray], np.ndarray] | None = None, n_normal: int = 16,
) -> SingularField:
    """Wrap :func:`normal_collar_collapse_3d` as a :class:`SingularField`."""
    if boundary.mean_curvature is None or boundary.gauss_curvature is None:
        raise ValueError("mean_curvature and gauss_curvature required for 3D.")
    gb = np.asarray(g_boundary, dtype=np.float64).copy()
    hm = np.asarray(boundary.mean_curvature, dtype=np.float64).copy()
    kg = np.asarray(boundary.gauss_curvature, dtype=np.float64).copy()
    return _make_collar_field(
        3, boundary.points.shape[0],
        lambda t: normal_collar_collapse_3d(
            t, boundary.points, boundary.normals, boundary.weights, gb,
            alpha=alpha, delta=delta, mean_curvature=hm, gauss_curvature=kg,
            cutoff_fn=cutoff_fn, n_normal=n_normal,
        ), alpha, delta, n_normal,
    )


def _dyadic_1d_intervals(
    length: float, n_levels: int, *,
    grade_start: bool = True, grade_end: bool = False,
) -> list[tuple[float, float]]:
    if not grade_start and not grade_end:
        return [(0.0, length)]
    if grade_end:
        sub = _dyadic_1d_intervals(
            0.5 * length if grade_start else length, n_levels, grade_start=True
        )
        rev = [(length - b, length - a) for a, b in reversed(sub)]
        return (sub + rev) if grade_start else rev
    cuts = [0.0, *(length * (2.0 ** (-k)) for k in range(n_levels, -1, -1))]
    return list(itertools.pairwise(cuts))


def _quadrature_on_segment_2d(
    p0: np.ndarray, p1: np.ndarray, normal: np.ndarray, *, n_gl: int,
    n_levels: int = 0, grade_start: bool = False, grade_end: bool = False,
    n_panels: int = 1,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    vec = p1 - p0
    length = float(np.linalg.norm(vec))
    tan = vec / length

    def _map(anc: np.ndarray, d: np.ndarray, sl: float, lv: int, rev: bool = False):
        edges = (
            np.array([0.0, *(b for _, b in _dyadic_1d_intervals(sl, lv))])
            if lv > 0 else np.linspace(0.0, sl, n_panels + 1)
        )
        s_pts, wts = _composite_gl(edges, n_gl)
        pts = anc[None, :] + s_pts[:, None] * d[None, :]
        return (pts[::-1].copy(), wts[::-1].copy()) if rev else (pts, wts)

    if grade_start and grade_end and n_levels > 0:
        pl, wl = _map(p0, tan, 0.5 * length, n_levels)
        pr, wr = _map(p1, -tan, 0.5 * length, n_levels, True)
        pts, wts = np.vstack([pl, pr]), np.concatenate([wl, wr])
    elif grade_end and not grade_start and n_levels > 0:
        pts, wts = _map(p1, -tan, length, n_levels, True)
    else:
        pts, wts = _map(p0, tan, length, n_levels if grade_start else 0)
    return pts, np.broadcast_to(normal[None, :], pts.shape).copy(), wts


def build_disk_boundary_2d(
    radius: float = 1.0, n_theta: int = 128
) -> BoundaryMesh2D:
    """Build a spectrally accurate periodic trapezoidal mesh on a circle."""
    th = np.linspace(0.0, 2.0 * math.pi, n_theta, endpoint=False)
    nrms = np.column_stack([np.cos(th), np.sin(th)])
    return BoundaryMesh2D(
        radius * nrms, nrms,
        np.full(n_theta, 2.0 * math.pi * radius / n_theta),
        np.full(n_theta, 1.0 / radius),
    )


def build_sector_boundary_2d(
    radius: float = 1.0, angle: float = 1.5 * math.pi, *, n_gl_edge: int = 16,
    n_dyadic_levels: int = 52, n_arc_panels: int = 6, n_gl_arc: int = 16,
) -> BoundaryMesh2D:
    """Build a 1D corner-graded boundary mesh for a 2D circular sector."""
    o = np.zeros(2)
    p1, n1, w1 = _quadrature_on_segment_2d(
        o, np.array([radius, 0.0]), np.array([0.0, -1.0]),
        n_gl=n_gl_edge, n_levels=n_dyadic_levels, grade_start=True,
    )
    p2, n2, w2 = _quadrature_on_segment_2d(
        o, np.array([radius * math.cos(angle), radius * math.sin(angle)]),
        np.array([-math.sin(angle), math.cos(angle)]),
        n_gl=n_gl_edge, n_levels=n_dyadic_levels, grade_start=True,
    )
    ath, aw_u = _composite_gl(np.linspace(0.0, angle, n_arc_panels + 1), n_gl_arc)
    an = np.column_stack([np.cos(ath), np.sin(ath)])
    return BoundaryMesh2D(
        np.vstack([p1, radius * an, p2]), np.vstack([n1, an, n2]),
        np.concatenate([w1, aw_u * radius, w2]),
        np.concatenate([
            np.zeros(len(p1)), np.full(len(ath), 1.0 / radius), np.zeros(len(p2))
        ]),
    )


def build_lshape_boundary_2d(
    half_size: float = 1.0, *, n_gl_edge: int = 16,
    n_dyadic_levels: int = 52, n_smooth_panels: int = 4,
) -> BoundaryMesh2D:
    """Build a 1D corner-graded boundary mesh for the L-shape domain."""
    sz = float(half_size)
    segs = [
        _quadrature_on_segment_2d(
            np.array(a), np.array(b), np.array(n), n_gl=n_gl_edge,
            n_levels=n_dyadic_levels if (gs or ge) else 0,
            grade_start=gs, grade_end=ge, n_panels=n_smooth_panels,
        )
        for a, b, n, gs, ge in (
            ([0.0, 0.0], [sz, 0.0], [0.0, 1.0], True, False),
            ([sz, 0.0], [sz, -sz], [1.0, 0.0], False, False),
            ([sz, -sz], [-sz, -sz], [0.0, -1.0], False, False),
            ([-sz, -sz], [-sz, sz], [-1.0, 0.0], False, False),
            ([-sz, sz], [0.0, sz], [0.0, 1.0], False, False),
            ([0.0, sz], [0.0, 0.0], [1.0, 0.0], False, True),
        )
    ]
    pts = np.vstack([p for p, _, _ in segs])
    return BoundaryMesh2D(
        pts, np.vstack([n for _, n, _ in segs]),
        np.concatenate([w for _, _, w in segs]), np.zeros(len(pts)),
    )


def build_lshape_uniform_boxes_2d(
    n_per_unit: int = 4, half_size: float = 1.0
) -> np.ndarray:
    """Tile :math:`[-L, L]^2 \\setminus (0, L)^2` with ``3*n_per_unit**2`` boxes."""
    if n_per_unit < 1:
        raise ValueError(f"n_per_unit must be >= 1, got {n_per_unit}.")
    sz, boxes = float(half_size), []
    for qx0, qx1, qy0, qy1 in (
        (-sz, 0.0, -sz, 0.0), (0.0, sz, -sz, 0.0), (-sz, 0.0, 0.0, sz)
    ):
        xs = np.linspace(qx0, qx1, n_per_unit + 1)
        ys = np.linspace(qy0, qy1, n_per_unit + 1)
        boxes.extend(
            [xs[ix], xs[ix + 1], ys[iy], ys[iy + 1]]
            for ix in range(n_per_unit) for iy in range(n_per_unit)
        )
    return np.asarray(boxes, dtype=np.float64)


def build_sphere_boundary_3d(
    radius: float = 1.0, n_theta: int = 24, n_phi: int = 48
) -> BoundaryMesh3D:
    """Build a tensor Gauss--Legendre / trapezoidal quadrature on a sphere."""
    nrms, w_unit = gl_sphere_quadrature(n_theta, n_phi)
    n = len(nrms)
    return BoundaryMesh3D(
        radius * nrms, nrms, (radius * radius) * w_unit,
        np.full(n, 1.0 / radius), np.full(n, 1.0 / (radius * radius)),
    )


def build_cube_boundary_3d(
    half_size: float = 1.0, n_per_axis: int = 16
) -> BoundaryMesh3D:
    """Build a 6-face tensor Gauss--Legendre surface mesh on :math:`[-L, L]^3`."""
    sz, (gx, gw) = float(half_size), cached_leggauss(n_per_axis)
    u, w1 = sz * gx, sz * gw
    uu, vv = np.meshgrid(u, u, indexing="ij")
    uf, vf, ww = uu.ravel(), vv.ravel(), (w1[:, None] * w1[None, :]).ravel()
    ones, pl, nl, wl = np.ones(uu.size), [], [], []
    for ax in range(3):
        o0, o1 = (a for a in range(3) if a != ax)
        for sgn in (-1.0, 1.0):
            cols = [ones, ones, ones]
            cols[ax], cols[o0], cols[o1] = sgn * sz * ones, uf, vf
            nrm = np.zeros(3)
            nrm[ax] = sgn
            pl.append(np.column_stack(cols))
            nl.append(np.tile(nrm, (len(uf), 1)))
            wl.append(ww.copy())
    pts = np.vstack(pl)
    z = np.zeros(len(pts))
    return BoundaryMesh3D(pts, np.vstack(nl), np.concatenate(wl), z, z.copy())
