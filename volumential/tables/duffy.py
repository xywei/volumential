# SPDX-License-Identifier: MIT
"""Duffy-transformed quadrature over axis-aligned boxes with point singularities.

Provides the 1D regular (Gauss-Legendre) and radial (tanh-sinh) rules shared by
the near-field table builders, plus general-dimension :func:`box_quad_duffy_radial_nd`
and its 2D wrapper :func:`box_quad`.
"""

import functools
from itertools import permutations, product

import numpy as np
import scipy.integrate as spint
import scipy.special as sps

#: Highest level of the :mod:`mpmath` tanh-sinh rule built by
#: :func:`_duffy_radial_nodes_weights` for ``radial_rule="tanh-sinh"``.
_MPMATH_TANH_SINH_MAX_LEVEL = 16


def _to_scalar(val):
    arr = np.asarray(val)
    if arr.size != 1:
        return arr
    item = arr.item()
    if isinstance(item, (complex, np.complexfloating)):
        return complex(item)
    return item if isinstance(item, (float, int, np.floating, np.integer)) else float(item)


def _duffy_regular_nodes_weights(dim_minus_one, deg_regular):
    """Tensor-product Gauss-Legendre rule on ``[0, 1]**dim_minus_one``."""
    if dim_minus_one == 0:
        return [np.array([], dtype=np.float64)], [1.0]
    x1d, w1d = sps.p_roots(deg_regular)
    x1d, w1d = 0.5 * (x1d + 1.0), 0.5 * w1d
    grids = np.meshgrid(*([x1d] * dim_minus_one), indexing="ij")
    wgrids = np.meshgrid(*([w1d] * dim_minus_one), indexing="ij")
    return np.stack([g.ravel() for g in grids], axis=-1), np.prod(np.array(wgrids), axis=0).ravel()


def _mpmath_tanh_sinh_level(radial_quad_order):
    """Return the :mod:`mpmath` tanh-sinh level for *radial_quad_order*."""
    return max(3, int(radial_quad_order) // 5)


@functools.lru_cache(maxsize=16)
def _mpmath_tanh_sinh_unit_rule(level, mp_dps):
    """Return read-only ``(nodes, weights)`` of the :mod:`mpmath` tanh-sinh rule on ``[0, 1]``."""
    import mpmath

    ctx = mpmath.mp.clone()
    ctx.dps = mp_dps
    ts = mpmath.calculus.quadrature.TanhSinh(ctx)
    prec = int(np.log(10) / np.log(2) * ctx.dps)
    pts = [
        (float((1 + x) / 2), float(w))
        for lvl in range(1, level + 1)
        for x, w in ts.calc_nodes(degree=lvl, prec=prec)
    ]
    nodes = np.array([p[0] for p in pts], dtype=np.float64)
    weights = np.ldexp(np.array([p[1] for p in pts], dtype=np.float64), -(level + 1))
    order = np.lexsort((-weights, nodes))
    nodes, weights = nodes[order], weights[order]
    mask = (nodes > 0.0) & (nodes < 1.0) & (weights > 0.0)
    nodes, weights = nodes[mask], weights[mask]
    nodes.setflags(write=False)
    weights.setflags(write=False)
    return nodes, weights


def _duffy_radial_nodes_weights(radial_rule, radial_quad_order, mp_dps):
    """Radial tanh-sinh quadrature rule on ``[0, 1]`` for the Duffy transform."""
    if radial_rule == "tanh-sinh-fast":
        n = max(3, int(radial_quad_order))
        h = 1.0 / np.sqrt(n)
        t = h * np.arange(-n, n + 1, dtype=np.float64)
        arg = 0.5 * np.pi * np.sinh(t)
        nodes = 0.5 * (1.0 + np.tanh(arg))
        exp_t = np.exp(-2.0 * np.abs(arg))
        weights = 0.25 * np.pi * h * np.cosh(t) * (4.0 * exp_t / (1.0 + exp_t) ** 2)
        mask = (nodes > 0.0) & (nodes < 1.0) & np.isfinite(weights)
        return nodes[mask], weights[mask]
    if radial_rule == "tanh-sinh":
        level = _mpmath_tanh_sinh_level(radial_quad_order)
        if level > _MPMATH_TANH_SINH_MAX_LEVEL:
            raise ValueError(
                f"radial_quad_order {radial_quad_order} asks for level {level} "
                f"of the mpmath tanh-sinh rule, which has about 2**{level + 3} "
                f"nodes; max supported level is {_MPMATH_TANH_SINH_MAX_LEVEL}. "
                "Use radial_rule='tanh-sinh-fast' for higher orders."
            )
        nodes, weights = _mpmath_tanh_sinh_unit_rule(level, int(mp_dps))
        return nodes.copy(), weights.copy()
    raise ValueError(f"unsupported radial_rule node set: {radial_rule}")


def _make_duffy_nd_evaluator(func, args, dim, singular_point, signs, lengths, box_scale, perm):
    sp_arr = np.asarray(singular_point, dtype=np.float64)
    sl_arr = np.asarray(signs, dtype=np.float64) * lengths

    def eval_at_r(radial_r, tail_rs):
        rs = np.empty(dim, dtype=np.float64)
        rs[0] = radial_r
        if dim > 1:
            rs[1:] = tail_rs
        u = np.empty(dim, dtype=np.float64)
        cum = 1.0
        for i, axis in enumerate(perm):
            cum *= rs[i]
            u[axis] = cum
        x = sp_arr + sl_arr * u
        jac = box_scale * float(np.prod([rs[i] ** (dim - 1 - i) for i in range(dim - 1)]))
        prior = _to_scalar(func(*x, *args)) * jac
        if not np.isfinite(prior):
            if radial_r < 1.0e-14:
                return 0.0
            raise FloatingPointError((radial_r, tail_rs, prior, x))
        return prior

    return eval_at_r


def box_quad_duffy_radial_nd(
    func, bounds, singular_point, args=(), radial_rule="tanh-sinh-fast",
    deg_regular=20, radial_quad_order=61, mp_dps=50,
):
    """Duffy-transformed quadrature over an axis-aligned box in any dimension.

    Splits the box into orthants around *singular_point* (clamped to the box)
    and integrates each simplex cone with a radial rule that resolves endpoint
    singularities.

    :returns: ``(value, error_estimate)``.
    """
    dim = len(bounds)
    if len(singular_point) != dim:
        raise ValueError("singular_point dimension must match bounds")
    sp = tuple(min(max(float(singular_point[i]), bounds[i][0]), bounds[i][1]) for i in range(dim))
    reg_nodes, reg_weights = _duffy_regular_nodes_weights(dim - 1, deg_regular)
    rad_nodes, rad_weights = (
        (None, None)
        if radial_rule == "adaptive"
        else _duffy_radial_nodes_weights(radial_rule, radial_quad_order, mp_dps)
    )

    total = 0.0
    for signs in product((-1.0, 1.0), repeat=dim):
        lengths = np.array(
            [sp[i] - bounds[i][0] if signs[i] < 0 else bounds[i][1] - sp[i] for i in range(dim)],
            dtype=np.float64,
        )
        if np.any(lengths <= 0):
            continue
        box_scale = float(np.prod(lengths))
        for perm in permutations(range(dim)):
            ev = _make_duffy_nd_evaluator(func, args, dim, sp, signs, lengths, box_scale, list(perm))
            if radial_rule == "adaptive":
                for tail_rs, w_tail in zip(reg_nodes, reg_weights, strict=True):
                    seen_complex = False

                    def _integrand(rho, tail_rs=tail_rs, ev=ev):
                        nonlocal seen_complex
                        v = ev(rho, tail_rs)
                        if isinstance(v, (complex, np.complexfloating)):
                            seen_complex = True
                        return v

                    rval, _ = spint.quad(
                        _integrand, 0.0, 1.0, epsabs=1e-12, epsrel=1e-12, limit=80, complex_func=True
                    )
                    if not seen_complex and rval.imag == 0.0:
                        rval = float(rval.real)
                    total += w_tail * rval
            else:
                for tail_rs, w_tail in zip(reg_nodes, reg_weights, strict=True):
                    total += w_tail * np.dot(rad_weights, [ev(rho, tail_rs) for rho in rad_nodes])
    return total, 0.0


def box_quad_duffy_radial(
    func, a, b, c, d, singular_point, args=(), radial_rule="tanh-sinh-fast",
    deg_theta=20, radial_quad_order=61, mp_dps=50,
):
    """2D polar-triangle Duffy quadrature on ``[a, b] x [c, d]`` around *singular_point*."""
    if a > b or c > d:
        raise ValueError(f"box bounds must satisfy a <= b and c <= d, got ({a}, {b}, {c}, {d})")
    sx, sy = min(max(float(singular_point[0]), a), b), min(max(float(singular_point[1]), c), d)
    if radial_rule == "adaptive":
        return box_quad_duffy_radial_nd(
            func, ((a, b), (c, d)), (sx, sy), args=args, radial_rule=radial_rule,
            deg_regular=deg_theta, radial_quad_order=radial_quad_order, mp_dps=mp_dps,
        )

    th_n, th_w = sps.roots_legendre(deg_theta)
    theta = 0.25 * np.pi * (th_n + 1.0)
    w_theta = 0.25 * np.pi * th_w
    cos_sq, sin_sq, sin2t = np.cos(theta) ** 2, np.sin(theta) ** 2, np.sin(2.0 * theta)
    rho_n, rho_w = _duffy_radial_nodes_weights(radial_rule, radial_quad_order, mp_dps)
    corners = ((a, c), (b, c), (b, d), (a, d))
    scale_area = max(1.0, (b - a) * (d - c))
    total = 0.0
    for idx in range(4):
        e1x, e1y = corners[idx][0] - sx, corners[idx][1] - sy
        e2x, e2y = corners[(idx + 1) % 4][0] - sx, corners[(idx + 1) % 4][1] - sy
        det = e1x * e2y - e1y * e2x
        if abs(det) < 1.0e-14 * scale_area:
            continue
        for it, wt in enumerate(w_theta):
            cs, ss, jac_t = cos_sq[it], sin_sq[it], det * sin2t[it]
            vals = []
            for rho in rho_n:
                x = sx + (e1x * cs + e2x * ss) * rho
                y = sy + (e1y * cs + e2y * ss) * rho
                val = _to_scalar(func(x, y, *args)) * (jac_t * rho)
                if not np.isfinite(val):
                    if rho < 1.0e-14:
                        val = 0.0
                    else:
                        raise FloatingPointError((rho, x, y, val))
                vals.append(val)
            total += wt * np.dot(rho_w, vals)
    return total, 0.0


def box_quad(func, a, b, c, d, singular_point, args=()):
    """Compute a singular 2D integral over ``[a, b] x [c, d]`` via Duffy quadrature."""
    if a > b or c > d:
        raise ValueError(f"box bounds must satisfy a <= b and c <= d, got ({a}, {b}, {c}, {d})")
    return box_quad_duffy_radial_nd(
        func, ((a, b), (c, d)), singular_point, args=args,
        radial_rule="tanh-sinh-fast", deg_regular=20, radial_quad_order=61,
    )
