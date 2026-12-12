# SPDX-License-Identifier: MIT
"""Duffy-transformed quadrature over axis-aligned boxes with point singularities.

Provides the 1D regular (Gauss-Legendre) and radial (tanh-sinh) rules shared by
the near-field table builders, plus general-dimension :func:`box_quad_duffy_radial_nd`
and its 2D wrapper :func:`box_quad`.
"""

import functools
from itertools import permutations, product

import mpmath
import numpy as np
import scipy.integrate as spint
import scipy.special as sps

#: Highest level of the :mod:`mpmath` tanh-sinh rule built by
#: :func:`_duffy_radial_nodes_weights` for ``radial_rule="tanh-sinh"``.
_MPMATH_TANH_SINH_MAX_LEVEL = 16


def _to_scalar(val):
    arr = np.asarray(val)
    if arr.size == 1:
        item = arr.item()
        if isinstance(item, (complex, np.complexfloating)):
            return complex(item)
        if not isinstance(item, (float, int, np.floating, np.integer)):
            return float(item)
        return item
    return arr


def _duffy_regular_nodes_weights(dim_minus_one, deg_regular):
    """Tensor-product Gauss-Legendre rule on ``[0, 1]**dim_minus_one``.

    :returns: ``(nodes, weights)`` with ``nodes`` of shape
        ``(npoints, dim_minus_one)``. For ``dim_minus_one == 0`` returns a
        single-point rule carrying an empty node.
    """
    if dim_minus_one == 0:
        return [np.array([], dtype=np.float64)], [1.0]

    nodes_1d, weights_1d = sps.p_roots(deg_regular)
    nodes_1d = 0.5 * (nodes_1d + 1.0)
    weights_1d = 0.5 * weights_1d

    grids = np.meshgrid(*([nodes_1d] * dim_minus_one), indexing="ij")
    wgrids = np.meshgrid(*([weights_1d] * dim_minus_one), indexing="ij")
    nodes = np.stack([g.ravel() for g in grids], axis=-1)
    weights = np.prod(np.array(wgrids), axis=0).ravel()
    return nodes, weights


def _mpmath_tanh_sinh_level(radial_quad_order):
    """Return the :mod:`mpmath` tanh-sinh level for *radial_quad_order*."""
    return max(3, int(radial_quad_order) // 5)


@functools.lru_cache(maxsize=16)
def _mpmath_tanh_sinh_unit_rule(level, mp_dps):
    """Return the full :mod:`mpmath` tanh-sinh rule of *level* on ``[0, 1]``.

    Returns read-only ``(nodes, weights)`` arrays ordered by the underlying
    trapezoidal parameter ``t``.
    """
    ctx = mpmath.mp.clone()
    ctx.dps = mp_dps
    ts = mpmath.calculus.quadrature.TanhSinh(ctx)
    prec = int(np.log(10) / np.log(2) * ctx.dps)
    rho_nodes = []
    dx_dt = []
    for lvl in range(1, level + 1):
        for x, w in ts.calc_nodes(degree=lvl, prec=prec):
            rho_nodes.append(float((1 + x) / 2))
            dx_dt.append(float(w))

    rho_nodes = np.array(rho_nodes, dtype=np.float64)
    rho_weights = np.ldexp(np.array(dx_dt, dtype=np.float64), -(level + 1))

    order = np.lexsort((-rho_weights, rho_nodes))
    rho_nodes = rho_nodes[order]
    rho_weights = rho_weights[order]
    mask = (rho_nodes > 0.0) & (rho_nodes < 1.0) & (rho_weights > 0.0)
    rho_nodes = rho_nodes[mask]
    rho_weights = rho_weights[mask]
    rho_nodes.setflags(write=False)
    rho_weights.setflags(write=False)
    return rho_nodes, rho_weights


def _duffy_radial_nodes_weights(radial_rule, radial_quad_order, mp_dps):
    """Radial tanh-sinh quadrature rule on ``[0, 1]`` for the Duffy transform.

    Supports ``"tanh-sinh-fast"`` (double-precision) and ``"tanh-sinh"``
    (arbitrary-precision :mod:`mpmath` nodes).

    :returns: ``(nodes, weights)`` as 1D :class:`numpy.ndarray`.
    """
    if radial_rule == "tanh-sinh-fast":
        n = max(3, int(radial_quad_order))
        h = 1.0 / np.sqrt(n)
        t = h * np.arange(-n, n + 1, dtype=np.float64)
        arg = 0.5 * np.pi * np.sinh(t)
        rho_nodes = 0.5 * (1.0 + np.tanh(arg))
        exp_term = np.exp(-2.0 * np.abs(arg))
        sech2 = 4.0 * exp_term / (1.0 + exp_term) ** 2
        rho_weights = 0.25 * np.pi * h * np.cosh(t) * sech2
        mask = (rho_nodes > 0.0) & (rho_nodes < 1.0) & np.isfinite(rho_weights)
        return rho_nodes[mask], rho_weights[mask]
    if radial_rule == "tanh-sinh":
        level = _mpmath_tanh_sinh_level(radial_quad_order)
        if level > _MPMATH_TANH_SINH_MAX_LEVEL:
            raise ValueError(
                f"radial_quad_order {radial_quad_order} asks for level {level} "
                f"of the mpmath tanh-sinh rule, which has about 2**{level + 3} "
                f"nodes; max supported level is {_MPMATH_TANH_SINH_MAX_LEVEL}. "
                "Use radial_rule='tanh-sinh-fast' for higher orders."
            )
        rho_nodes, rho_weights = _mpmath_tanh_sinh_unit_rule(level, int(mp_dps))
        return rho_nodes.copy(), rho_weights.copy()
    raise ValueError(f"unsupported radial_rule node set: {radial_rule}")


def _make_duffy_nd_evaluator(
    func, args, dim, singular_point, signs, lengths, box_scale, perm
):
    sp_arr = np.asarray(singular_point, dtype=np.float64)
    sl_arr = np.asarray(signs, dtype=np.float64) * lengths

    def eval_at_r(radial_r, tail_rs):
        rs = np.empty(dim, dtype=np.float64)
        rs[0] = radial_r
        if dim > 1:
            rs[1:] = tail_rs

        u = np.empty(dim, dtype=np.float64)
        cumulative = 1.0
        for i, axis in enumerate(perm):
            cumulative *= rs[i]
            u[axis] = cumulative

        x = sp_arr + sl_arr * u
        jac = box_scale * float(np.prod([rs[i] ** (dim - 1 - i) for i in range(dim - 1)]))
        val = _to_scalar(func(*x, *args))
        prior = val * jac
        if not np.isfinite(prior):
            if radial_r < 1.0e-14:
                return 0.0
            raise FloatingPointError((radial_r, tail_rs, prior, x))
        return prior

    return eval_at_r


def box_quad_duffy_radial_nd(
    func,
    bounds,
    singular_point,
    args=(),
    radial_rule="tanh-sinh-fast",
    deg_regular=20,
    radial_quad_order=61,
    mp_dps=50,
):
    """Duffy-transformed quadrature over an axis-aligned box in any dimension.

    Splits the box into orthants around *singular_point* (clamped to the box)
    and integrates each simplex cone with a radial rule that resolves endpoint
    singularities.

    :arg bounds: per-axis ``(lower, upper)`` pairs.
    :arg singular_point: singularity location, clamped into *bounds*.
    :arg args: extra positional arguments forwarded to *func*.
    :arg radial_rule: ``"tanh-sinh-fast"``, ``"tanh-sinh"``, or ``"adaptive"``.
    :returns: ``(value, error_estimate)``.
    """
    dim = len(bounds)
    if len(singular_point) != dim:
        raise ValueError("singular_point dimension must match bounds")
    singular_point = tuple(
        min(max(float(singular_point[i]), bounds[i][0]), bounds[i][1])
        for i in range(dim)
    )

    regular_nodes, regular_weights = _duffy_regular_nodes_weights(dim - 1, deg_regular)
    if radial_rule == "adaptive":
        radial_nodes = radial_weights = None
    else:
        radial_nodes, radial_weights = _duffy_radial_nodes_weights(
            radial_rule, radial_quad_order, mp_dps
        )

    total = 0.0
    for signs in product((-1.0, 1.0), repeat=dim):
        lengths = np.array(
            [
                singular_point[i] - bounds[i][0]
                if signs[i] < 0
                else bounds[i][1] - singular_point[i]
                for i in range(dim)
            ],
            dtype=np.float64,
        )
        if np.any(lengths <= 0):
            continue

        box_scale = float(np.prod(lengths))
        for perm in permutations(range(dim)):
            eval_at_r = _make_duffy_nd_evaluator(
                func, args, dim, singular_point, signs, lengths, box_scale, list(perm)
            )
            if radial_rule == "adaptive":
                for tail_rs, w_tail in zip(
                    regular_nodes, regular_weights, strict=True
                ):
                    seen_complex = False

                    def _integrand(rho, tail_rs=tail_rs, ev=eval_at_r):
                        nonlocal seen_complex
                        v = ev(rho, tail_rs)
                        if isinstance(v, (complex, np.complexfloating)):
                            seen_complex = True
                        return v

                    radial_val, _ = spint.quad(
                        _integrand,
                        0.0,
                        1.0,
                        epsabs=1.0e-12,
                        epsrel=1.0e-12,
                        limit=80,
                        complex_func=True,
                    )
                    if not seen_complex and radial_val.imag == 0.0:
                        radial_val = float(radial_val.real)
                    total += w_tail * radial_val
            else:
                for tail_rs, w_tail in zip(
                    regular_nodes, regular_weights, strict=True
                ):
                    vals = np.array([eval_at_r(rho, tail_rs) for rho in radial_nodes])
                    total += w_tail * np.dot(radial_weights, vals)

    return total, 0.0


def box_quad_duffy_radial(
    func,
    a,
    b,
    c,
    d,
    singular_point,
    args=(),
    radial_rule="tanh-sinh-fast",
    deg_theta=20,
    radial_quad_order=61,
    mp_dps=50,
):
    """2D polar-triangle Duffy quadrature on ``[a, b] x [c, d]`` around *singular_point*."""
    if a > b or c > d:
        raise ValueError(f"box bounds must satisfy a <= b and c <= d, got ({a}, {b}, {c}, {d})")
    sx = min(max(float(singular_point[0]), a), b)
    sy = min(max(float(singular_point[1]), c), d)
    if radial_rule == "adaptive":
        return box_quad_duffy_radial_nd(
            func, ((a, b), (c, d)), (sx, sy), args=args,
            radial_rule=radial_rule, deg_regular=deg_theta,
            radial_quad_order=radial_quad_order, mp_dps=mp_dps,
        )

    th_nodes, th_weights = sps.roots_legendre(deg_theta)
    theta = 0.25 * np.pi * (th_nodes + 1.0)
    w_theta = 0.25 * np.pi * th_weights
    cos_sq = np.cos(theta) ** 2
    sin_sq = np.sin(theta) ** 2
    rho_nodes, rho_weights = _duffy_radial_nodes_weights(
        radial_rule, radial_quad_order, mp_dps
    )
    corners = ((a, c), (b, c), (b, d), (a, d))
    scale_area = max(1.0, (b - a) * (d - c))
    total = 0.0
    for idx in range(4):
        e1x = corners[idx][0] - sx
        e1y = corners[idx][1] - sy
        e2x = corners[(idx + 1) % 4][0] - sx
        e2y = corners[(idx + 1) % 4][1] - sy
        det = e1x * e2y - e1y * e2x
        if abs(det) < 1.0e-14 * scale_area:
            continue
        for it, wt in enumerate(w_theta):
            cs = cos_sq[it]
            ss = sin_sq[it]
            s2t = np.sin(2.0 * theta[it])
            vals = []
            for rho in rho_nodes:
                u = cs * rho
                v = ss * rho
                x = sx + e1x * u + e2x * v
                y = sy + e1y * u + e2y * v
                val = _to_scalar(func(x, y, *args)) * (det * s2t * rho)
                if not np.isfinite(val):
                    val = 0.0 if rho < 1.0e-14 else (_ for _ in ()).throw(
                        FloatingPointError((rho, x, y, val))
                    )
                vals.append(val)
            total += wt * np.dot(rho_weights, vals)
    return total, 0.0


def box_quad(
    func,
    a,
    b,
    c,
    d,
    singular_point,
    args=(),
    tol=1.49e-08,
    rtol=1.49e-08,
    maxiter=50,
    vec_func=True,
    miniter=1,
):
    """Compute a singular 2D integral over ``[a, b] x [c, d]``.

    Integrates *func* around *singular_point* using Duffy-transformed
    tanh-sinh radial quadrature. Legacy adaptive keyword arguments (*tol*,
    *rtol*, *maxiter*, *vec_func*, *miniter*) are accepted for compatibility.

    :returns: ``(value, error_estimate)``.
    """
    if a > b or c > d:
        raise ValueError(f"box bounds must satisfy a <= b and c <= d, got ({a}, {b}, {c}, {d})")
    return box_quad_duffy_radial_nd(
        func,
        ((a, b), (c, d)),
        singular_point,
        args=args,
        radial_rule="tanh-sinh-fast",
        deg_regular=20,
        radial_quad_order=61,
    )
