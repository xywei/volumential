# SPDX-License-Identifier: MIT
"""Core types, iterated kernels, normal-collar collapse, and boundary meshes."""

from __future__ import annotations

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


def _as_points(arr: np.ndarray, ndim: int) -> np.ndarray:
    """Normalize point coordinates to a float64 array of shape ``(n, ndim)``."""
    pts = np.asarray(arr, dtype=np.float64)
    if pts.ndim == 1:
        if pts.shape[0] != ndim:
            raise ValueError(f"Expected {ndim}D point, got shape {pts.shape}.")
        return pts.reshape(1, ndim)
    if pts.ndim != 2 or pts.shape[1] != ndim:
        raise ValueError(f"Expected shape (n, {ndim}), got {pts.shape}.")
    return pts


def _safe_log_s(s: np.ndarray) -> np.ndarray:
    """Compute ``log(s)`` safely with 0 where ``s == 0``."""
    out = np.zeros_like(s, dtype=np.float64)
    mask = s > 0.0
    out[mask] = np.log(s[mask])
    return out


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
        """Evaluate one component of a composite field."""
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
        n_tgt = pts.shape[0] if pts.ndim >= 2 else 1
        ub = self._eval_part(self.box_field, pts)
        us = self._eval_part(self.singular_field, pts)
        if ub is None and us is None:
            z = np.zeros(n_tgt, dtype=np.float64)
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
            if isinstance(self.singular_field, SingularField)
            else None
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
    return (1.0 / (2.0 * np.pi)) * np.log(np.asarray(r, dtype=np.float64))


def laplace_iterated_kernel_2d(r: np.ndarray | float, order: int = 1) -> np.ndarray:
    """Evaluate 2D polyharmonic iterated kernel :math:`H^{(m)}(r)`."""
    if order < 0:
        raise ValueError(f"order must be >= 0, got {order}.")
    ra = np.asarray(r, dtype=np.float64)
    if order == 0:
        return laplace_green_2d(ra)
    hm = sum(1.0 / j for j in range(1, order + 1))
    den = 2.0 * np.pi * (4.0**order) * (math.factorial(order) ** 2)
    out = np.zeros_like(ra, dtype=np.float64)
    m = ra > 0.0
    out[m] = (ra[m] ** (2 * order) / den) * (np.log(ra[m]) - hm)
    return out


def laplace_green_3d(r: np.ndarray | float) -> np.ndarray:
    """Evaluate 3D Laplace Green's function :math:`G(r) = -\\frac{1}{4\\pi r}`."""
    return -1.0 / (4.0 * np.pi * np.asarray(r, dtype=np.float64))


def laplace_iterated_kernel_3d(r: np.ndarray | float, order: int = 1) -> np.ndarray:
    """Evaluate 3D polyharmonic iterated kernel :math:`H^{(m)}(r)`."""
    if order < 0:
        raise ValueError(f"order must be >= 0, got {order}.")
    ra = np.asarray(r, dtype=np.float64)
    if order == 0:
        return laplace_green_3d(ra)
    return -(ra ** (2 * order - 1)) / (4.0 * np.pi * math.factorial(2 * order))


def helmholtz_green_3d(
    r: np.ndarray | float, wavenumber: complex | float
) -> np.ndarray:
    """Evaluate 3D Helmholtz Green's function :math:`G_k(r) = -e^{ikr}/(4\\pi r)`."""
    ra = np.asarray(r, dtype=np.float64)
    return -np.exp(1j * complex(wavenumber) * ra) / (4.0 * np.pi * ra)


def helmholtz_iterated_kernel_3d(
    r: np.ndarray | float, wavenumber: complex | float
) -> tuple[np.ndarray, np.ndarray]:
    """Evaluate 3D Helmholtz iterated kernel :math:`H_k(r)` and :math:`H_k'(r)`."""
    k = complex(wavenumber)
    if k == 0.0:
        raise ValueError("wavenumber must be nonzero for Helmholtz kernel.")
    e = np.exp(1j * k * np.asarray(r, dtype=np.float64))
    return (1j / (8.0 * np.pi * k)) * e, (-1.0 / (8.0 * np.pi)) * e


def _polyharmonic_radial_jet_2d(s: np.ndarray) -> dict[str, np.ndarray]:
    """Return radial jet of :math:`f_m(s) = H_{2\\mathrm{D}}^{(m)}(\\sqrt{s})`."""
    ls, pos = _safe_log_s(s), s > 0.0
    c1, c2, c3 = (
        1.0 / (16.0 * np.pi),
        1.0 / (256.0 * np.pi),
        1.0 / (9216.0 * np.pi),
    )
    return {
        "f1": c1 * s * (ls - 2.0),
        "f1_p": np.where(pos, c1 * (ls - 1.0), 0.0),
        "f2": c2 * (s**2) * (ls - 3.0),
        "f2_p": c2 * s * (2.0 * ls - 5.0),
        "f2_pp": np.where(pos, c2 * (2.0 * ls - 3.0), 0.0),
        "f3_p": c3 * (s**2) * (3.0 * ls - 10.0),
        "f3_pp": c3 * s * (6.0 * ls - 17.0),
        "f3_ppp": np.where(pos, c3 * (6.0 * ls - 11.0), 0.0),
    }


def _polyharmonic_radial_jet_3d(s: np.ndarray) -> dict[str, np.ndarray]:
    """Return radial jet of :math:`f_m(s) = H_{3\\mathrm{D}}^{(m)}(\\sqrt{s})`."""
    r = np.sqrt(s)
    ir = np.where(r > 0.0, 1.0 / np.where(r > 0.0, r, 1.0), 0.0)
    return {
        "f1": -r / (8.0 * np.pi),
        "f1_p": -ir / (16.0 * np.pi),
        "f2": -(r**3) / (96.0 * np.pi),
        "f2_p": -r / (64.0 * np.pi),
        "f2_pp": -ir / (128.0 * np.pi),
        "f3_p": -(r**3) / (1152.0 * np.pi),
        "f3_pp": -r / (768.0 * np.pi),
        "f3_ppp": -ir / (1536.0 * np.pi),
    }


def _iterated_green_lift_impl(
    ndim: int, targets: np.ndarray, boundary_points: np.ndarray,
    boundary_normals: np.ndarray, boundary_weights: np.ndarray,
    w_boundary: np.ndarray, dn_w_boundary: np.ndarray, *,
    kernel: str = "laplace", wavenumber: complex | float = 0.0,
) -> np.ndarray:
    """Dimension-generic iterated-kernel Green lifting onto the boundary."""
    x = _as_points(targets, ndim)
    y = _as_points(boundary_points, ndim)
    nv = _as_points(boundary_normals, ndim)
    wts = np.asarray(boundary_weights, dtype=np.float64)
    wb, dnw = np.asarray(w_boundary), np.asarray(dn_w_boundary)
    diff = y[None, :, :] - x[:, None, :]
    s = np.sum(diff * diff, axis=-1)
    nd = np.sum(diff * nv[None, :, :], axis=-1)
    if ndim == 2:
        ls, c1 = _safe_log_s(s), 1.0 / (16.0 * np.pi)
        h_val = c1 * s * (ls - 2.0)
        dn_h = np.where(s > 0.0, (2.0 * c1) * (ls - 1.0) * nd, 0.0)
    else:
        r = np.sqrt(s)
        ir = np.where(r > 0.0, 1.0 / np.where(r > 0.0, r, 1.0), 0.0)
        if kernel == "laplace":
            h_val, dn_h = -r / (8.0 * np.pi), (-1.0 / (8.0 * np.pi)) * ir * nd
        elif kernel == "helmholtz":
            h_val, dh = helmholtz_iterated_kernel_3d(r, wavenumber)
            dn_h = dh * ir * nd
        else:
            raise ValueError(
                f"Unsupported kernel {kernel!r}; expected 'laplace' or 'helmholtz'."
            )
    return (dn_h * wb[None, :] - h_val * dnw[None, :]) @ wts


def iterated_green_lift_2d(
    targets: np.ndarray, boundary_points: np.ndarray,
    boundary_normals: np.ndarray, boundary_weights: np.ndarray,
    w_boundary: np.ndarray, dn_w_boundary: np.ndarray,
) -> np.ndarray:
    """Lift a 2D Laplace volume potential of a harmonic field onto the boundary."""
    return _iterated_green_lift_impl(
        2, targets, boundary_points, boundary_normals,
        boundary_weights, w_boundary, dn_w_boundary,
    )


def iterated_green_lift_3d(
    targets: np.ndarray, boundary_points: np.ndarray,
    boundary_normals: np.ndarray, boundary_weights: np.ndarray,
    w_boundary: np.ndarray, dn_w_boundary: np.ndarray, *,
    kernel: str = "laplace", wavenumber: complex | float = 0.0,
) -> np.ndarray:
    """Lift a 3D Laplace/Helmholtz volume potential onto :math:`\\partial\\Omega`."""
    return _iterated_green_lift_impl(
        3, targets, boundary_points, boundary_normals, boundary_weights,
        w_boundary, dn_w_boundary, kernel=kernel, wavenumber=wavenumber,
    )


def build_iterated_green_lift_field_2d(
    boundary: BoundaryMesh2D, w_boundary: np.ndarray, dn_w_boundary: np.ndarray, *,
    description: str = "2D Laplace iterated-kernel Green lift",
) -> SingularField:
    """Wrap :func:`iterated_green_lift_2d` as a :class:`SingularField`."""
    wb, dnw = np.asarray(w_boundary).copy(), np.asarray(dn_w_boundary).copy()
    return SingularField(
        2, "iterated_green_lift",
        lambda t: iterated_green_lift_2d(
            t, boundary.points, boundary.normals, boundary.weights, wb, dnw
        ),
        boundary.points.shape[0], description, {"kernel": "laplace"},
    )


def build_iterated_green_lift_field_3d(
    boundary: BoundaryMesh3D, w_boundary: np.ndarray, dn_w_boundary: np.ndarray, *,
    kernel: str = "laplace", wavenumber: complex | float = 0.0,
    description: str = "3D iterated-kernel Green lift",
) -> SingularField:
    """Wrap :func:`iterated_green_lift_3d` as a :class:`SingularField`."""
    wb, dnw = np.asarray(w_boundary).copy(), np.asarray(dn_w_boundary).copy()
    return SingularField(
        3, "iterated_green_lift",
        lambda t: iterated_green_lift_3d(
            t, boundary.points, boundary.normals, boundary.weights, wb, dnw,
            kernel=kernel, wavenumber=wavenumber,
        ),
        boundary.points.shape[0], description,
        {"kernel": kernel, "wavenumber": wavenumber},
    )


def _normal_collar_collapse_impl(
    ndim: int, targets: np.ndarray, boundary_points: np.ndarray,
    boundary_normals: np.ndarray, boundary_weights: np.ndarray,
    g_boundary: np.ndarray, *, alpha: float, delta: float,
    jac_fn: Callable[[float], np.ndarray],
    cutoff_fn: Callable[[np.ndarray], np.ndarray] | None = None,
    n_normal: int = 16,
) -> np.ndarray:
    """Dimension-generic Gauss--Jacobi normal-collar scale collapse."""
    if alpha <= -1.0:
        raise ValueError(f"alpha must be > -1 for integrability, got {alpha}.")
    if delta <= 0.0:
        raise ValueError(f"delta must be > 0, got {delta}.")
    x = _as_points(targets, ndim)
    yb, nb = _as_points(boundary_points, ndim), _as_points(boundary_normals, ndim)
    gw = (
        np.asarray(g_boundary, dtype=np.float64)
        * np.asarray(boundary_weights, dtype=np.float64)
    )
    tn, tw = roots_jacobi(n_normal, 0.0, float(alpha))
    tau = 0.5 * (1.0 + tn)
    chi = (
        np.ones_like(tau)
        if cutoff_fn is None
        else np.asarray(cutoff_fn(tau), dtype=np.float64)
    )
    bw = ((0.5 * delta) ** (alpha + 1.0)) * tw * chi
    out = np.zeros(x.shape[0], dtype=np.float64)
    for dk, wk in zip(delta * tau, bw, strict=True):
        diff = (yb - dk * nb)[None, :, :] - x[:, None, :]
        r = np.sqrt(np.sum(diff * diff, axis=-1))
        g = (
            (1.0 / (2.0 * np.pi)) * np.log(r)
            if ndim == 2
            else -1.0 / (4.0 * np.pi * r)
        )
        out += wk * (g @ (jac_fn(float(dk)) * gw))
    return out


def normal_collar_collapse_2d(
    targets: np.ndarray, boundary_points: np.ndarray,
    boundary_normals: np.ndarray, boundary_weights: np.ndarray,
    g_boundary: np.ndarray, *, alpha: float, delta: float,
    curvatures: np.ndarray | float = 1.0,
    cutoff_fn: Callable[[np.ndarray], np.ndarray] | None = None,
    n_normal: int = 16,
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
    targets: np.ndarray, boundary_points: np.ndarray,
    boundary_normals: np.ndarray, boundary_weights: np.ndarray,
    g_boundary: np.ndarray, *, alpha: float, delta: float,
    mean_curvature: np.ndarray | float = 1.0,
    gauss_curvature: np.ndarray | float = 1.0,
    cutoff_fn: Callable[[np.ndarray], np.ndarray] | None = None,
    n_normal: int = 16,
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


def build_normal_collar_field_2d(
    boundary: BoundaryMesh2D, g_boundary: np.ndarray, *, alpha: float,
    delta: float, cutoff_fn: Callable[[np.ndarray], np.ndarray] | None = None,
    n_normal: int = 16,
) -> SingularField:
    """Wrap :func:`normal_collar_collapse_2d` as a :class:`SingularField`."""
    if boundary.curvatures is None:
        raise ValueError("boundary.curvatures required for 2D collar collapse.")
    gb = np.asarray(g_boundary, dtype=np.float64).copy()
    curv = np.asarray(boundary.curvatures, dtype=np.float64).copy()
    return SingularField(
        2, "normal_collar_collapse",
        lambda t: normal_collar_collapse_2d(
            t, boundary.points, boundary.normals, boundary.weights, gb,
            alpha=alpha, delta=delta, curvatures=curv,
            cutoff_fn=cutoff_fn, n_normal=n_normal,
        ),
        boundary.points.shape[0],
        f"2D normal-collar collapse (alpha={alpha}, delta={delta}, "
        f"n_normal={n_normal})",
        {"alpha": alpha, "delta": delta, "n_normal": n_normal},
    )


def build_normal_collar_field_3d(
    boundary: BoundaryMesh3D, g_boundary: np.ndarray, *, alpha: float,
    delta: float, cutoff_fn: Callable[[np.ndarray], np.ndarray] | None = None,
    n_normal: int = 16,
) -> SingularField:
    """Wrap :func:`normal_collar_collapse_3d` as a :class:`SingularField`."""
    if boundary.mean_curvature is None or boundary.gauss_curvature is None:
        raise ValueError("mean_curvature and gauss_curvature required for 3D.")
    gb = np.asarray(g_boundary, dtype=np.float64).copy()
    hm = np.asarray(boundary.mean_curvature, dtype=np.float64).copy()
    kg = np.asarray(boundary.gauss_curvature, dtype=np.float64).copy()
    return SingularField(
        3, "normal_collar_collapse",
        lambda t: normal_collar_collapse_3d(
            t, boundary.points, boundary.normals, boundary.weights, gb,
            alpha=alpha, delta=delta, mean_curvature=hm, gauss_curvature=kg,
            cutoff_fn=cutoff_fn, n_normal=n_normal,
        ),
        boundary.points.shape[0],
        f"3D normal-collar collapse (alpha={alpha}, delta={delta}, "
        f"n_normal={n_normal})",
        {"alpha": alpha, "delta": delta, "n_normal": n_normal},
    )


def _dyadic_1d_intervals(
    length: float, n_levels: int, *,
    grade_start: bool = True, grade_end: bool = False,
) -> list[tuple[float, float]]:
    """Build 1D dyadic corner-graded subintervals on ``[0, length]``."""
    if grade_start and grade_end:
        left = _dyadic_1d_intervals(
            0.5 * length, n_levels, grade_start=True, grade_end=False
        )
        return left + [(length - b, length - a) for a, b in reversed(left)]
    if grade_end and not grade_start:
        left = _dyadic_1d_intervals(
            length, n_levels, grade_start=True, grade_end=False
        )
        return [(length - b, length - a) for a, b in reversed(left)]
    if not grade_start and not grade_end:
        return [(0.0, length)]
    cuts = [0.0] + [length * (2.0 ** (-k)) for k in range(n_levels, -1, -1)]
    return [(cuts[i], cuts[i + 1]) for i in range(len(cuts) - 1)]


def _quadrature_on_segment_2d(
    p0: np.ndarray, p1: np.ndarray, normal: np.ndarray, *, n_gl: int,
    n_levels: int = 0, grade_start: bool = False, grade_end: bool = False,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Build Gauss--Legendre (optionally corner-graded) nodes on a 2D segment."""
    gl_x, gl_w = cached_leggauss(n_gl)
    vec = p1 - p0
    length = float(np.linalg.norm(vec))
    tan = vec / length

    def _map(
        anc: np.ndarray, d: np.ndarray, sl: float, lv: int, *, rev: bool = False
    ) -> tuple[np.ndarray, np.ndarray]:
        ivs = (
            _dyadic_1d_intervals(sl, lv, grade_start=True, grade_end=False)
            if lv > 0
            else [(0.0, sl)]
        )
        pts = np.vstack([
            anc[None, :]
            + (0.5 * (b - a) * gl_x + 0.5 * (a + b))[:, None] * d[None, :]
            for a, b in ivs
        ])
        wts = np.concatenate([0.5 * (b - a) * gl_w for a, b in ivs])
        return (pts[::-1].copy(), wts[::-1].copy()) if rev else (pts, wts)

    if grade_start and grade_end and n_levels > 0:
        pl, wl = _map(p0, tan, 0.5 * length, n_levels)
        pr, wr = _map(p1, -tan, 0.5 * length, n_levels, rev=True)
        pts, wts = np.vstack([pl, pr]), np.concatenate([wl, wr])
    elif grade_end and not grade_start and n_levels > 0:
        pts, wts = _map(p1, -tan, length, n_levels, rev=True)
    else:
        pts, wts = _map(p0, tan, length, n_levels if grade_start else 0)
    return pts, np.broadcast_to(normal[None, :], pts.shape).copy(), wts


def build_disk_boundary_2d(
    radius: float = 1.0, n_theta: int = 128
) -> BoundaryMesh2D:
    """Build a spectrally accurate periodic trapezoidal mesh on a circle."""
    th = np.linspace(0.0, 2.0 * np.pi, n_theta, endpoint=False)
    nrms = np.column_stack([np.cos(th), np.sin(th)])
    return BoundaryMesh2D(
        radius * nrms, nrms,
        np.full(n_theta, 2.0 * np.pi * radius / n_theta, dtype=np.float64),
        np.full(n_theta, 1.0 / radius, dtype=np.float64),
    )


def build_sector_boundary_2d(
    radius: float = 1.0, angle: float = 1.5 * np.pi, *, n_gl_edge: int = 16,
    n_dyadic_levels: int = 52, n_arc_panels: int = 6, n_gl_arc: int = 16,
) -> BoundaryMesh2D:
    """Build a 1D corner-graded boundary mesh for a 2D circular sector."""
    o = np.zeros(2, dtype=np.float64)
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
    aw, an = aw_u * radius, np.column_stack([np.cos(ath), np.sin(ath)])
    return BoundaryMesh2D(
        np.vstack([p1, radius * an, p2]), np.vstack([n1, an, n2]),
        np.concatenate([w1, aw, w2]),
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
    edges = (
        ([0.0, 0.0], [sz, 0.0], [0.0, 1.0], True, False),
        ([sz, 0.0], [sz, -sz], [1.0, 0.0], False, False),
        ([sz, -sz], [-sz, -sz], [0.0, -1.0], False, False),
        ([-sz, -sz], [-sz, sz], [-1.0, 0.0], False, False),
        ([-sz, sz], [0.0, sz], [0.0, 1.0], False, False),
        ([0.0, sz], [0.0, 0.0], [1.0, 0.0], False, True),
    )
    pl, nl, wl = [], [], []
    for a, b, n, gs, ge in edges:
        p0, p1, nrm = np.array(a), np.array(b), np.array(n)
        if gs or ge:
            p, nv, w = _quadrature_on_segment_2d(
                p0, p1, nrm, n_gl=n_gl_edge, n_levels=n_dyadic_levels,
                grade_start=gs, grade_end=ge,
            )
            pl.append(p)
            nl.append(nv)
            wl.append(w)
        else:
            ts = np.linspace(0.0, 1.0, n_smooth_panels + 1)
            for j in range(n_smooth_panels):
                p, nv, w = _quadrature_on_segment_2d(
                    (1.0 - ts[j]) * p0 + ts[j] * p1,
                    (1.0 - ts[j + 1]) * p0 + ts[j + 1] * p1,
                    nrm, n_gl=n_gl_edge,
                )
                pl.append(p)
                nl.append(nv)
                wl.append(w)
    pts = np.vstack(pl)
    return BoundaryMesh2D(pts, np.vstack(nl), np.concatenate(wl), np.zeros(len(pts)))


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
    sz = float(half_size)
    gx, gw = cached_leggauss(n_per_axis)
    u, w1 = sz * gx, sz * gw
    uu, vv = np.meshgrid(u, u, indexing="ij")
    uf, vf = uu.ravel(), vv.ravel()
    ww, ones = (w1[:, None] * w1[None, :]).ravel(), np.ones(uu.size)
    pl, nl, wl = [], [], []
    for ax in range(3):
        oth = [a for a in range(3) if a != ax]
        for sgn in (-1.0, 1.0):
            c: list[np.ndarray] = [ones, ones, ones]
            c[ax], c[oth[0]], c[oth[1]] = sgn * sz * ones, uf, vf
            nrm = np.zeros(3)
            nrm[ax] = sgn
            pl.append(np.column_stack(c))
            nl.append(np.tile(nrm, (len(uf), 1)))
            wl.append(ww.copy())
    pts = np.vstack(pl)
    z = np.zeros(len(pts), dtype=np.float64)
    return BoundaryMesh3D(pts, np.vstack(nl), np.concatenate(wl), z, z.copy())
