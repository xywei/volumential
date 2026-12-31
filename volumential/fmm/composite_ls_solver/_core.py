# SPDX-License-Identifier: MIT
"""Iterated Green kernels, Gaussian box quadrature, GMRES, and collar collapse."""

from __future__ import annotations

import itertools
import math
import time
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any, cast

import numpy as np
from numpy.polynomial.legendre import leggauss, legvander
from scipy.sparse.linalg import LinearOperator, gmres
from scipy.special import roots_jacobi


type _Arr = np.ndarray
type _Curve6 = tuple[_Arr, _Arr, _Arr, _Arr, _Arr, _Arr]
_GAUSS_CACHE: dict[int, tuple[_Arr, _Arr]] = {}
_GL_CACHE: dict[int, tuple[_Arr, _Arr, _Arr]] = {}


def _ang(n: int) -> _Arr:
    """Return ``n`` uniform periodic angles on ``[0, 2 pi)``."""
    return np.linspace(0.0, 2.0 * np.pi, n, endpoint=False)


@dataclass(frozen=True)
class QuadraticCoeff:
    """Quadratic coefficient ``c(x) = c0 + c1.x + c2 |x|^2`` in 2D or 3D."""

    c0: float
    c1: tuple[float, ...]
    c2: float

    @property
    def dim(self) -> int:
        """Spatial dimension inferred from ``c1``."""
        return len(self.c1)

    def eval_points(self, pts: _Arr) -> _Arr:
        """Evaluate ``c(x)`` on points of shape ``(..., dim)``."""
        c1 = np.asarray(self.c1, dtype=np.float64)
        return self.c0 + pts @ c1 + self.c2 * np.sum(pts * pts, axis=-1)

    def eval_2d(self, x: _Arr, y: _Arr) -> _Arr:
        """Evaluate ``c(x, y)`` for separate 2D coordinate arrays."""
        return self.c0 + self.c1[0] * x + self.c1[1] * y + self.c2 * (x * x + y * y)


def laplace_2d_iterated_kernel(r: _Arr | float, order: int = 1) -> _Arr:
    """Evaluate 2D Laplace fundamental/iterated kernel ``H^(m)(r)``."""
    if order < 0:
        raise ValueError(f"order must be non-negative, got {order}")
    ra, rs = np.asarray(r, dtype=np.float64), np.maximum(r, 1e-300)
    if order == 0:
        return (-0.5 / np.pi) * np.log(rs)
    hm = sum(1.0 / j for j in range(1, order + 1))
    den = 2.0 * np.pi * (4**order) * (math.factorial(order) ** 2)
    return np.where(
        ra == 0.0, 0.0, (-1.0 / den) * (rs ** (2 * order)) * (np.log(rs) - hm)
    )


def laplace_3d_iterated_kernel(r: _Arr | float, order: int = 1) -> _Arr:
    """Evaluate 3D Laplace fundamental/iterated kernel ``H^(m)(r)``."""
    if order < 0:
        raise ValueError(f"order must be non-negative, got {order}")
    ra = np.asarray(r, dtype=np.float64)
    if order == 0:
        return 1.0 / (4.0 * np.pi * np.maximum(ra, 1e-300))
    den = 4.0 * np.pi * math.factorial(2 * order)
    return ((-1.0 if order % 2 == 1 else 1.0) / den) * (ra ** (2 * order - 1))


def helmholtz_3d_iterated_kernel(
    r: _Arr | float, wavenumber: float, order: int = 1
) -> _Arr:
    """Evaluate 3D Helmholtz fundamental/iterated kernel ``H_k^(m)(r)``."""
    if wavenumber <= 0.0:
        raise ValueError(f"wavenumber must be positive, got {wavenumber}")
    ra = np.asarray(r, dtype=np.float64)
    kr, e = wavenumber * ra, np.exp(1j * wavenumber * ra)
    if order == 0:
        return e / (4.0 * np.pi * np.maximum(ra, 1e-300))
    polys = {
        1: (-1j, 8.0, 1), 2: (-(kr + 1j), 32.0, 3),
        3: (1j * kr * kr - 3.0 * kr - 3j, 192.0, 5),
    }
    if order not in polys:
        raise ValueError(f"order must be in {{0, 1, 2, 3}}, got {order}")
    num, den, pw = polys[order]
    return (num / (den * np.pi * wavenumber**pw)) * e


def verify_iterated_kernel_identities(wavenumber: float = 2.0) -> dict[str, Any]:
    """Verify iterated-kernel PDE identities numerically by finite differences."""
    r0, eps, k = 0.85, 1e-4, float(wavenumber)
    w1, w2 = np.array([1.0, -8.0, 0.0, 8.0, -1.0]), np.array(
        [-1.0, 16.0, -30.0, 16.0, -1.0]
    )
    def _chk(fn: Any, dim: int, sgn: float, sh: float) -> dict[str, float]:
        out: dict[str, float] = {}
        for m in (1, 2, 3):
            v = np.array([fn(r0 + s * eps, m) for s in (-2, -1, 0, 1, 2)])
            d1, d2 = (w1 @ v) / (12.0 * eps), (w2 @ v) / (12.0 * eps * eps)
            lhs = sgn * (d2 + ((dim - 1.0) / r0) * d1) + sh * v[2]
            rhs = fn(r0, m - 1)
            out[f"order_{m}"] = float(abs(lhs - rhs) / abs(rhs))
        return out
    return {
        "laplace_2d": _chk(laplace_2d_iterated_kernel, 2, 1.0, 0.0),
        "laplace_3d": _chk(laplace_3d_iterated_kernel, 3, -1.0, 0.0),
        "helmholtz_3d": _chk(
            lambda r, o: helmholtz_3d_iterated_kernel(r, k, o), 3, 1.0, k * k
        ),
        "wavenumber": k,
    }


def _get_gl_full(n: int) -> tuple[_Arr, _Arr, _Arr]:
    """Return cached ``(xi, wi, leg_inv)`` on ``n`` Gauss-Legendre nodes."""
    if n not in _GL_CACHE:
        xi, wi = leggauss(n)
        _GL_CACHE[n] = (xi, wi, np.linalg.inv(legvander(xi, n - 1)))
    return _GL_CACHE[n]


def _get_gl(n: int) -> tuple[_Arr, _Arr]:
    """Return cached Gauss-Legendre nodes and weights on ``[-1, 1]``."""
    return _get_gl_full(n)[:2]


def _composite_gl(edges: _Arr, n_gl: int) -> tuple[_Arr, _Arr]:
    """Return composite Gauss-Legendre nodes and weights over 1D panel edges."""
    xi, wi = _get_gl(n_gl)
    ps = list(itertools.pairwise(edges))
    return (
        np.concatenate([0.5 * (a + b) + 0.5 * (b - a) * xi for a, b in ps]),
        np.concatenate([0.5 * (b - a) * wi for a, b in ps]),
    )


def _eval_box_potential(
    coords: tuple[_Arr, ...], box_h: float, box_order: int, v_inv: _Arr, *,
    tensor: bool,
) -> _Arr:
    """Unified 2D/3D exact Laplace box-potential matrix (tensor grid or points)."""
    dim, hh = len(coords), 0.5 * box_h
    if dim not in _GAUSS_CACHE:
        xi0, wi0 = _get_gl(24)
        tl, wl = 0.5 * (xi0 + 1.0), 0.5 * wi0
        sh, wh = _composite_gl(np.array([0, 0.5, 1, 2, 4, 8, 14, 20.0]), 14)
        th = np.exp(sh)
        wa = np.concatenate([wl / tl, wh]) / (2.0 * np.pi) if dim == 2 else (
            np.concatenate([wl, th * wh]) / (2.0 * np.pi**1.5)
        )
        _GAUSS_CACHE[dim] = (np.concatenate([tl, th]), wa)
    t_all, w_t = _GAUSS_CACHE[dim]
    xq, wq = _get_gl(22 if dim == 2 else 20)
    hw, fac = 6.5 / np.maximum(t_all, 1e-12), []
    for c in coords:
        aa, bb = np.maximum(-1.0, c - hw[:, None]), np.minimum(1.0, c + hw[:, None])
        mid = np.clip(c[None], aa, bb)
        m1d = np.zeros((len(t_all), len(c), box_order))
        for lo, hi in ((aa, mid), (mid, bb)):
            ti, mi = np.where(hi > lo + 1e-15)
            if len(ti) == 0:
                continue
            av, bv = lo[ti, mi][:, None], hi[ti, mi][:, None]
            y = 0.5 * (av + bv) + 0.5 * (bv - av) * xq[None]
            k = np.exp(-((t_all[ti][:, None] * (c[mi][:, None] - y)) ** 2))
            k *= 0.5 * (bv - av) * wq[None]
            m1d[ti, mi] += np.einsum("kq,kql->kl", k, legvander(y, box_order - 1))
        fac.append(m1d @ v_inv)
    subs = {
        (2, True): "t,tia,tjb->ijab", (2, False): "t,tma,tmb->mab",
        (3, True): "t,tia,tjb,tkc->ijkabc", (3, False): "t,tmi,tmj,tmk->mijk",
    }
    nodal = np.einsum(subs[(dim, tensor)], w_t, *fac)
    if dim == 2:
        c00 = float(np.sum(w_t * 4.0 * np.exp(-(t_all**2))))
        nodal -= (c00 + 2.0 * math.log(hh) / np.pi) * np.outer(v_inv[0], v_inv[0])
    n_tgt = math.prod(len(c) for c in coords) if tensor else len(coords[0])
    return ((hh * hh) * nodal).reshape(n_tgt, box_order**dim)


def _uniform_2d_box_nodes(
    centers: _Arr, box_h: float, box_order: int
) -> tuple[_Arr, _Arr, _Arr, _Arr, _Arr, _Arr]:
    """Return ``(nodes_x, nodes_y, weights, v_inv, xi, wi)`` for uniform 2D boxes."""
    hh, (xi, wi, v_inv) = 0.5 * box_h, _get_gl_full(box_order)
    lx, ly = np.meshgrid(hh * xi, hh * xi, indexing="ij")
    nx = (centers[:, 0:1] + lx.ravel()[None]).ravel()
    ny = (centers[:, 1:2] + ly.ravel()[None]).ravel()
    w = np.tile(np.outer(hh * wi, hh * wi).ravel(), len(centers))
    return nx, ny, w, v_inv, xi, wi


def _build_2d_boxes_to_targets(
    centers: _Arr, nodes_x: _Arr, nodes_y: _Arr, weights: _Arr,
    box_h: float, box_order: int, v_inv: _Arr, x_tgt: _Arr, y_tgt: _Arr,
) -> _Arr:
    """Assemble exact 2D uniform-boxes-to-targets volume potential matrix."""
    n_loc, hh = box_order * box_order, 0.5 * box_h
    dx, dy = x_tgt[:, None] - nodes_x[None], y_tgt[:, None] - nodes_y[None]
    out = (-0.25 / np.pi) * np.log(np.maximum(dx * dx + dy * dy, 1e-300)) * weights
    for bj, (cx, cy) in enumerate(centers):
        xr, yr = (x_tgt - float(cx)) / hh, (y_tgt - float(cy)) / hh
        near = np.where((np.abs(xr) <= 2.5) & (np.abs(yr) <= 2.5))[0]
        if len(near) > 0:
            out[near, bj * n_loc : (bj + 1) * n_loc] = _eval_box_potential(
                (xr[near], yr[near]), box_h, box_order, v_inv, tensor=False
            )
    return out


def _rel_err(diff: _Arr, ref: _Arr) -> float:
    """Compute ``||diff||_2 / ||ref||_2`` safely when ``ref == 0``."""
    en, rn = float(np.linalg.norm(diff)), float(np.linalg.norm(ref))
    return (0.0 if en == 0.0 else float("inf")) if rn == 0.0 else en / rn


def _run_gmres(
    matvec: Callable[[_Arr], _Arr], rhs_vec: _Arr, *, rtol: float,
    maxiter: int, label: str,
) -> tuple[_Arr, int, float, float]:
    """Solve ``A x = b`` via restarted GMRES and return solution and metrics."""
    n, iters = len(rhs_vec), 0
    op = cast(Any, LinearOperator)(shape=(n, n), matvec=matvec, dtype=rhs_vec.dtype)
    def _cb(_rk: Any) -> None:
        nonlocal iters
        iters += 1
    t0 = time.perf_counter()
    sol, info = gmres(
        op, rhs_vec, rtol=rtol, atol=0.0, restart=min(60, maxiter),
        maxiter=maxiter, callback=_cb, callback_type="pr_norm",
    )
    ms = (time.perf_counter() - t0) * 1e3
    if info < 0:
        raise RuntimeError(f"{label} GMRES breakdown with info={info}")
    return sol, iters, _rel_err(matvec(sol) - rhs_vec, rhs_vec), ms


def collar_cutoff_chi(u: _Arr | float) -> _Arr:
    """Smooth polynomial cutoff ``chi(u)`` on ``[0, 1]`` with ``chi(0) = 1``."""
    ua = np.asarray(u, dtype=np.float64)
    return ((1.0 - ua) ** 4) * (1.0 + 4.0 * ua + 10.0 * ua**2 + 20.0 * ua**3)


def _check_collar(name: str, max_k: float, delta: float) -> None:
    """Enforce injectivity safety bound ``0 < delta < 0.5 / max|kappa|``."""
    lim = 0.5 / max_k
    if delta <= 0.0 or delta >= lim:
        raise ValueError(
            f"Collar thickness delta={delta:.6g} violates safety bound "
            f"0 < delta < 0.5 / max|kappa| = {lim:.6g} for {name}"
        )


def _eval_collar_layers(
    pts: _Arr, nrm: _Arr, wg: _Arr, jac: Callable[[_Arr], _Arr], targets: _Arr,
    delta: float, alpha: float, n_normal: int,
) -> _Arr:
    """Evaluate 2D/3D Laplace normal-collar potential via Gauss-Jacobi layers."""
    xi, wi = roots_jacobi(n_normal, 0.0, alpha)
    d = 0.5 * delta * (1.0 + xi)
    w_d = ((0.5 * delta) ** (alpha + 1.0)) * wi * collar_cutoff_chi(d / delta)
    wts, is_2d = wg[:, None] * jac(d) * w_d[None], pts.shape[1] == 2
    out = np.zeros(len(targets), dtype=np.float64)
    for j, dj in enumerate(d):
        diff = targets[:, None, :] - (pts - float(dj) * nrm)[None, :, :]
        r2 = np.sum(diff * diff, axis=-1)
        k = (-0.25 / np.pi) * np.log(r2) if is_2d else 0.25 / (np.pi * np.sqrt(r2))
        out += k @ wts[:, j]
    return out


def _curve6(x: _Arr, y: _Arr, xp: _Arr, yp: _Arr, xpp: _Arr, ypp: _Arr) -> _Curve6:
    """Compute speed, outward unit normal, and signed curvature for a 2D curve."""
    s = np.hypot(xp, yp)
    return x, y, s, yp / s, -xp / s, (xp * ypp - yp * xpp) / (s**3)


@dataclass(frozen=True)
class Curve2DGeometry:
    """Smooth closed variable-curvature 2D boundary curve ``gamma(t)``."""

    name: str
    eval_fn: Callable[[_Arr], _Curve6]
    max_abs_curvature: float

    def check_collar_thickness(self, delta: float) -> None:
        """Enforce injectivity safety bound ``delta < 0.5 / max |kappa|``."""
        _check_collar(self.name, self.max_abs_curvature, delta)


def make_ellipse_2d(a: float = 1.5, b: float = 0.8) -> Curve2DGeometry:
    """Construct a 2D ellipse ``(a cos t, b sin t)`` with exact curvature."""
    def _ev(t: _Arr) -> _Curve6:
        ct, st = np.cos(t), np.sin(t)
        return _curve6(a * ct, b * st, -a * st, b * ct, -a * ct, -b * st)
    return Curve2DGeometry(f"ellipse_2d_{a}x{b}", _ev, max(a / b**2, b / a**2))


def make_starfish_2d(amp: float = 0.2, lobes: int = 3) -> Curve2DGeometry:
    """Construct a non-convex 2D starfish ``r(t) = 1 + amp cos(lobes * t)``."""
    def _ev(t: _Arr) -> _Curve6:
        c, s, ct, st = np.cos(lobes * t), np.sin(lobes * t), np.cos(t), np.sin(t)
        r, rp, rpp = 1.0 + amp * c, -amp * lobes * s, -amp * (lobes**2) * c
        return _curve6(
            r * ct, r * st, rp * ct - r * st, rp * st + r * ct,
            (rpp - r) * ct - 2.0 * rp * st, (rpp - r) * st + 2.0 * rp * ct,
        )
    mk = float(np.max(np.abs(_ev(_ang(2048))[-1])))
    return Curve2DGeometry(f"starfish_2d_a{amp}_m{lobes}", _ev, mk)


@dataclass(frozen=True)
class Surface3DGeometry:
    """Smooth closed variable-curvature 3D surface with Weingarten curvatures."""

    name: str
    points: _Arr
    normals: _Arr
    area_weights: _Arr
    kappa1: _Arr
    kappa2: _Arr
    max_abs_curvature: float

    def check_collar_thickness(self, delta: float) -> None:
        """Enforce injectivity safety bound ``delta < 0.5 / max |kappa_i|``."""
        _check_collar(self.name, self.max_abs_curvature, delta)

    def collar_jacobian(self, d: _Arr) -> _Arr:
        """Exact Weingarten collar Jacobian ``(1 - k1 d)(1 - k2 d)``."""
        return (1.0 - self.kappa1[:, None] * d) * (1.0 - self.kappa2[:, None] * d)


def _weingarten(
    ru: _Arr, rv: _Arr, ruu: _Arr, ruv: _Arr, rvv: _Arr, sign: float = 1.0,
) -> tuple[_Arr, _Arr, _Arr, _Arr]:
    """Compute outward normal, area element, and exact principal curvatures."""
    cr = np.cross(ru, rv) * sign
    area = np.linalg.norm(cr, axis=-1)
    nrm = cr / np.maximum(area[:, None], 1e-300)
    ef, ff, gf = np.sum(ru * ru, -1), np.sum(ru * rv, -1), np.sum(rv * rv, -1)
    det_i = np.maximum(ef * gf - ff * ff, 1e-300)
    ls, ms, ns = (-np.sum(d * nrm, -1) for d in (ruu, ruv, rvv))
    hm = 0.5 * (ef * ns - 2.0 * ff * ms + gf * ls) / det_i
    disc = np.sqrt(np.maximum(hm * hm - (ls * ns - ms * ms) / det_i, 0.0))
    return nrm, area, hm + disc, hm - disc


def make_ellipsoid_3d(
    axes: tuple[float, float, float] = (1.0, 1.5, 2.5),
    *, n_theta: int = 32, n_phi: int = 64,
) -> Surface3DGeometry:
    """Build 3D ellipsoid surface with exact Weingarten principal curvatures."""
    a, b, c = axes
    xt, wt = _get_gl(n_theta)
    tg, pg = np.meshgrid(0.5 * np.pi * (xt + 1.0), _ang(n_phi), indexing="ij")
    th, ph = tg.ravel(), pg.ravel()
    wp = np.outer(0.5 * np.pi * wt, np.full(n_phi, 2.0 * np.pi / n_phi)).ravel()
    st, ct, sp, cp, z0, cs = (
        np.sin(th), np.cos(th), np.sin(ph), np.cos(ph), 0.0 * th, np.column_stack
    )
    pts = cs([a * st * cp, b * st * sp, c * ct])
    nrm, area, k1, k2 = _weingarten(
        cs([a * ct * cp, b * ct * sp, -c * st]), cs([-a * st * sp, b * st * cp, z0]),
        -pts, cs([-a * ct * sp, b * ct * cp, z0]),
        cs([-a * st * cp, -b * st * sp, z0]), 1.0,
    )
    return Surface3DGeometry(
        f"ellipsoid_3d_{a}:{b}:{c}", pts, nrm, area * wp, k1, k2,
        float(max(axes) / (min(axes) ** 2)),
    )


def make_wavy_torus_3d(
    major_r: float = 2.0, minor_r: float = 0.65, wave_amp: float = 0.08,
    *, n_theta: int = 36, n_phi: int = 72,
) -> Surface3DGeometry:
    """Build 3D wavy torus with signed Gaussian curvature and Weingarten map."""
    tg, pg = np.meshgrid(_ang(n_theta), _ang(n_phi), indexing="ij")
    rho = minor_r + wave_amp * np.cos(3.0 * pg) * np.cos(2.0 * tg)
    rc = major_r + rho * np.cos(tg)
    pts_g = np.stack([rc * np.cos(pg), rc * np.sin(pg), rho * np.sin(tg)], -1)
    fh = np.fft.fft2(pts_g, axes=(0, 1))
    kt = 1j * np.fft.fftfreq(n_theta, d=1.0 / n_theta)[:, None, None]
    kp = 1j * np.fft.fftfreq(n_phi, d=1.0 / n_phi)[None, :, None]
    ds = [
        np.fft.ifft2((kt**mt) * (kp**mp) * fh, axes=(0, 1)).real.reshape(-1, 3)
        for mt, mp in ((1, 0), (0, 1), (2, 0), (1, 1), (0, 2))
    ]
    nrm, area, k1, k2 = _weingarten(ds[0], ds[1], ds[2], ds[3], ds[4], -1.0)
    wp = (2.0 * np.pi / n_theta) * (2.0 * np.pi / n_phi)
    return Surface3DGeometry(
        "wavy_torus_3d", pts_g.reshape(-1, 3), nrm, area * wp, k1, k2,
        float(max(np.max(np.abs(k1)), np.max(np.abs(k2)))),
    )


def evaluate_collar_potential_2d(
    curve: Curve2DGeometry, x_targets: _Arr, y_targets: _Arr,
    g_fn: Callable[[_Arr], _Arr], *, delta: float = 0.12, alpha: float = -0.5,
    n_normal: int = 16, n_surface: int = 160,
) -> _Arr:
    """Evaluate 2D collar potential via Gauss-Jacobi normal collapse."""
    curve.check_collar_thickness(delta)
    t_s = _ang(n_surface)
    xb, yb, spd, nx, ny, kap = curve.eval_fn(t_s)
    return _eval_collar_layers(
        np.column_stack([xb, yb]), np.column_stack([nx, ny]),
        spd * (2.0 * np.pi / n_surface) * g_fn(t_s),
        lambda d: 1.0 - kap[:, None] * d[None],
        np.column_stack([x_targets, y_targets]), delta, alpha, n_normal,
    )


def evaluate_collar_potential_2d_on_boundary(
    curve: Curve2DGeometry, t_targets: _Arr, g_fn: Callable[[_Arr], _Arr], *,
    delta: float = 0.12, alpha: float = -0.5, n_normal: int = 16, n_near: int = 28,
    n_far_panels: int = 8, n_far_gl: int = 16,
) -> _Arr:
    """Evaluate 2D collar potential right on the singular boundary ``d = 0``."""
    curve.check_collar_thickness(delta)
    xu, wu = _get_gl(n_normal)
    un, xn, wn = 0.5 * (xu + 1.0), *_get_gl(n_near)
    dn = delta * (un**4)
    w_d = (delta ** (alpha + 1.0)) * 2.0 * (un ** (4.0 * alpha + 3.0)) * wu
    w_d *= collar_cutoff_chi(dn / delta)
    em = np.arcsinh(0.25 / dn)[:, None]
    eta = np.concatenate([0.5 * em * (xn - 1.0), 0.5 * em * (xn + 1.0)], 1)
    dt_n = dn[:, None] * np.sinh(eta)
    w_n = dn[:, None] * np.cosh(eta) * np.tile(0.5 * em * wn, (1, 2))
    t_f, w_f = _composite_gl(
        np.linspace(0.25, 2.0 * np.pi - 0.25, n_far_panels + 1), n_far_gl
    )
    x0_all, y0_all, *_ = curve.eval_fn(t_targets)
    db = dn[None, :, None]
    def _part(x0: _Arr, y0: _Arr, tp: _Arr, wt: _Arr, exp: bool) -> _Arr:
        xb, yb, spd, nx, ny, kap = curve.eval_fn(tp)
        gw = g_fn(tp) * spd * wt
        if exp:
            xb, yb, nx, ny, kap, gw = (a[:, None] for a in (xb, yb, nx, ny, kap, gw))
        r2 = (x0 - (xb - db * nx)) ** 2 + (y0 - (yb - db * ny)) ** 2
        return np.sum((-0.25 / np.pi) * np.log(r2) * (1.0 - db * kap) * gw, axis=-1)
    out = np.empty(len(t_targets), dtype=np.float64)
    for i in range(0, len(t_targets), 32):
        sl = slice(i, i + 32)
        tc, x0, y0 = t_targets[sl], x0_all[sl, None, None], y0_all[sl, None, None]
        vf = _part(x0, y0, tc[:, None] + t_f[None], w_f[None], True)
        vn = _part(x0, y0, tc[:, None, None] + dt_n[None], w_n[None], False)
        out[sl] = (vf + vn) @ w_d
    return out


def evaluate_collar_potential_3d(
    surface: Surface3DGeometry, targets: _Arr, g_vals: _Arr, *,
    delta: float = 0.10, alpha: float = -0.5, n_normal: int = 16,
) -> _Arr:
    """Evaluate 3D collar potential via Gauss-Jacobi + exact Weingarten Jacobian."""
    surface.check_collar_thickness(delta)
    return _eval_collar_layers(
        surface.points, surface.normals, surface.area_weights * g_vals,
        surface.collar_jacobian, targets, delta, alpha, n_normal,
    )


@dataclass(frozen=True)
class SingularRHSBVPResult:
    """Result summary for the curved-domain ``d^(-1/2)`` singular-RHS BVP."""

    domain: str
    alpha: float
    delta: float
    n_normal_nodes: int
    n_boundary_nodes: int
    n_volume_boxes: int
    box_order: int
    zero_volume_grading: bool
    rel_err_interior: float
    max_err_interior: float
    bdy_residual_max: float
    solve_ms: float


def solve_singular_rhs_poisson_bvp_2d(
    curve: Curve2DGeometry, *, delta: float = 0.12, alpha: float = -0.5,
    n_normal: int = 16, n_bdy: int = 160, box_n: int = 4, box_order: int = 10,
) -> SingularRHSBVPResult:
    """Solve ``-Delta u = d^(-1/2) g chi(d/delta) + f_smooth`` on a 2D curve."""
    curve.check_collar_thickness(delta)
    t0 = time.perf_counter()
    def g_s(t: _Arr) -> _Arr:
        return 1.0 + 0.35 * np.cos(2.0 * t) - 0.25 * np.sin(t)
    def u_sr(x: _Arr, y: _Arr) -> tuple[_Arr, _Arr]:
        r2 = (x - 0.15) ** 2 + (y + 0.12) ** 2
        gv, cv = np.exp(-0.45 * r2), 0.25 * np.cos(0.9 * x - 0.7 * y)
        return gv + cv, -(0.81 * r2 - 1.8) * gv + 1.3 * cv
    def u_h(x: _Arr, y: _Arr) -> _Arr:
        return 0.4 * np.exp(0.35 * x) * np.cos(0.35 * y) + 0.3 * np.log(
            np.hypot(x - 2.8, y - 2.2)
        )
    t_b = _ang(n_bdy)
    xb, yb, spd, nx, ny, kap = curve.eval_fn(t_b)
    lim = float(max(np.max(np.abs(xb)), np.max(np.abs(yb)))) + 0.25
    bh = (2.0 * lim) / box_n
    c1d = np.linspace(-lim + 0.5 * bh, lim - 0.5 * bh, box_n)
    ctr = np.column_stack([a.ravel() for a in np.meshgrid(c1d, c1d, indexing="ij")])
    nxb, nyb, wb, v_inv, _, _ = _uniform_2d_box_nodes(ctr, bh, box_order)
    rho, ds = u_sr(nxb, nyb)[1], spd * (2.0 * np.pi / n_bdy)
    def _vb(xt: _Arr, yt: _Arr) -> _Arr:
        return _build_2d_boxes_to_targets(
            ctr, nxb, nyb, wb, bh, box_order, v_inv, xt, yt
        ) @ rho
    def _dl(xt: _Arr, yt: _Arr, dg: _Arr | None = None) -> _Arr:
        dx, dy = xt[:, None] - xb[None], yt[:, None] - yb[None]
        r2 = dx * dx + dy * dy
        if dg is not None:
            np.fill_diagonal(r2, 1.0)
        m = (0.5 / np.pi) * ((dx * nx[None] + dy * ny[None]) / r2) * ds[None]
        if dg is not None:
            np.fill_diagonal(m, (-0.25 / np.pi) * dg * ds)
        return m
    kw: dict[str, Any] = {"delta": delta, "alpha": alpha}
    _cb, _c2 = evaluate_collar_potential_2d_on_boundary, evaluate_collar_potential_2d
    v_cb = _cb(curve, t_b, g_s, n_normal=n_normal, **kw)
    v_cr = _cb(curve, t_b, g_s, n_normal=24, n_near=36, n_far_panels=12,
               n_far_gl=18, **kw)
    sys_m = -0.5 * np.eye(n_bdy) + _dl(xb, yb, kap)
    rhs = v_cr + u_sr(xb, yb)[0] + u_h(xb, yb) - v_cb - _vb(xb, yb)
    sig = np.linalg.solve(sys_m, rhs)
    bdy_res = float(np.max(np.abs(sys_m @ sig - rhs)))
    ms = (time.perf_counter() - t0) * 1e3
    cx, cy = np.array([
        [0.0, 0.0], [0.25, 0.18], [-0.22, -0.20], [0.15, -0.25], [-0.18, 0.22],
        [0.30, -0.10],
    ]).T
    vc_n = _c2(curve, cx, cy, g_s, n_normal=n_normal, n_surface=n_bdy, **kw)
    vc_r = _c2(curve, cx, cy, g_s, n_normal=32, n_surface=2 * n_bdy, **kw)
    u_ex = vc_r + u_sr(cx, cy)[0] + u_h(cx, cy)
    err = (vc_n + _vb(cx, cy) + _dl(cx, cy) @ sig) - u_ex
    return SingularRHSBVPResult(
        curve.name, alpha, delta, n_normal, n_bdy, box_n * box_n, box_order, True,
        _rel_err(err, u_ex), float(np.max(np.abs(err))), bdy_res, ms,
    )
