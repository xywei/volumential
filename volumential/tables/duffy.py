# SPDX-License-Identifier: MIT
"""Duffy-transformed quadrature over axis-aligned boxes with point singularities."""

import functools
from itertools import permutations, product

import numpy as np
import scipy.integrate as spint
import scipy.special as sps


_MPMATH_TANH_SINH_MAX_LEVEL = 16


def _to_scalar(val):
    if (arr := np.asarray(val)).size != 1:
        return arr
    it = arr.item()
    if isinstance(it, (complex, np.complexfloating)):
        return complex(it)
    return it if isinstance(it, (float, int, np.floating, np.integer)) else float(it)


def _checked(val, rho, ctx):
    if np.isfinite(val) or rho < 1.0e-14:
        return val if np.isfinite(val) else 0.0
    raise FloatingPointError(ctx)


def _duffy_regular_nodes_weights(dim_minus_one, deg_regular):
    if dim_minus_one == 0:
        return [np.array([], dtype=np.float64)], [1.0]
    x1d, w1d = sps.roots_legendre(deg_regular)
    grids = np.meshgrid(*([0.5 * (x1d + 1.0)] * dim_minus_one), indexing="ij")
    wgrids = np.meshgrid(*([0.5 * w1d] * dim_minus_one), indexing="ij")
    return (
        np.stack([g.ravel() for g in grids], axis=-1),
        np.prod(np.array(wgrids), axis=0).ravel(),
    )


@functools.lru_cache(maxsize=16)
def _mpmath_tanh_sinh_unit_rule(level, mp_dps):
    import mpmath
    import mpmath.calculus.quadrature as _mpq

    ctx = mpmath.mp.clone()
    ctx.dps = mp_dps
    ts = _mpq.TanhSinh(ctx)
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
    out = (nodes[mask], weights[mask])
    for arr in out:
        arr.setflags(write=False)
    return out


def _duffy_radial_nodes_weights(radial_rule, radial_quad_order, mp_dps):
    if radial_rule == "tanh-sinh-fast":
        n = max(3, int(radial_quad_order))
        h = 1.0 / np.sqrt(n)
        t = h * np.arange(-n, n + 1, dtype=np.float64)
        arg = 0.5 * np.pi * np.sinh(t)
        nodes, exp_t = 0.5 * (1.0 + np.tanh(arg)), np.exp(-2.0 * np.abs(arg))
        weights = 0.25 * np.pi * h * np.cosh(t) * (4.0 * exp_t / (1.0 + exp_t) ** 2)
        mask = (nodes > 0.0) & (nodes < 1.0) & np.isfinite(weights)
        return nodes[mask], weights[mask]
    if radial_rule == "tanh-sinh":
        level = max(3, int(radial_quad_order) // 5)
        if level > _MPMATH_TANH_SINH_MAX_LEVEL:
            raise ValueError(
                f"radial_quad_order {radial_quad_order} asks for level {level} of "
                f"the mpmath tanh-sinh rule (about 2**{level + 3} nodes); max "
                f"supported level is {_MPMATH_TANH_SINH_MAX_LEVEL}. Use "
                "radial_rule='tanh-sinh-fast' for higher orders."
            )
        nodes, weights = _mpmath_tanh_sinh_unit_rule(level, int(mp_dps))
        return nodes.copy(), weights.copy()
    raise ValueError(f"unsupported radial_rule node set: {radial_rule}")


def box_quad_duffy_radial_nd(
    func, bounds, singular_point, args=(), radial_rule="tanh-sinh-fast",
    deg_regular=20, radial_quad_order=61, mp_dps=50,
):
    """Duffy-transformed quadrature over an axis-aligned box in any dimension."""
    dim = len(bounds)
    if len(singular_point) != dim:
        raise ValueError("singular_point dimension must match bounds")
    sp = np.array([
        min(max(float(singular_point[i]), bounds[i][0]), bounds[i][1])
        for i in range(dim)
    ])
    reg_n, reg_w = _duffy_regular_nodes_weights(dim - 1, deg_regular)
    rad_n, rad_w = (
        (None, None)
        if radial_rule == "adaptive"
        else _duffy_radial_nodes_weights(radial_rule, radial_quad_order, mp_dps)
    )
    exps, total = np.arange(dim - 1, 0, -1, dtype=np.float64), 0.0
    for signs in product((-1.0, 1.0), repeat=dim):
        lens = np.array(
            [
                sp[i] - bounds[i][0] if signs[i] < 0 else bounds[i][1] - sp[i]
                for i in range(dim)
            ],
            dtype=np.float64,
        )
        if np.any(lens <= 0):
            continue
        b_sc = float(np.prod(lens))
        sl = np.asarray(signs, dtype=np.float64) * lens
        for perm in permutations(range(dim)):
            p_idx = list(perm)

            def _eval(r, tail, _sl=sl, _bs=b_sc, _p=p_idx):
                rs = np.concatenate(([r], tail)) if dim > 1 else np.array([r])
                u = np.empty(dim, dtype=np.float64)
                u[_p] = np.cumprod(rs)
                x = sp + _sl * u
                jac = _bs * float(np.prod(rs[:-1] ** exps))
                return _checked(_to_scalar(func(*x, *args)) * jac, r, (r, tail, x))

            for tail, wt in zip(reg_n, reg_w, strict=True):
                if radial_rule != "adaptive":
                    assert rad_n is not None and rad_w is not None
                    vals = np.asarray([_eval(rho, tail) for rho in rad_n])
                    total += wt * np.dot(rad_w, vals)
                else:
                    seen_c = [False]

                    def _ig(rho, _t=tail, _sc=seen_c):
                        v = _eval(rho, _t)
                        if isinstance(v, (complex, np.complexfloating)):
                            _sc[0] = True
                        return v

                    rv, _ = spint.quad(
                        _ig, 0.0, 1.0, epsabs=1e-12, epsrel=1e-12,
                        limit=80, complex_func=True,
                    )
                    is_real = not seen_c[0] and rv.imag == 0.0
                    total += wt * (float(rv.real) if is_real else rv)
    return total, 0.0


def box_quad_duffy_radial(
    func, a, b, c, d, singular_point, args=(), radial_rule="tanh-sinh-fast",
    deg_theta=20, radial_quad_order=61, mp_dps=50,
):
    """2D polar-triangle Duffy quadrature on ``[a, b] x [c, d]``."""
    if a > b or c > d:
        raise ValueError(f"box bounds require a <= b, c <= d; got ({a},{b},{c},{d})")
    sx = min(max(float(singular_point[0]), a), b)
    sy = min(max(float(singular_point[1]), c), d)
    if radial_rule == "adaptive":
        return box_quad_duffy_radial_nd(
            func, ((a, b), (c, d)), (sx, sy), args=args,
            radial_rule=radial_rule, deg_regular=deg_theta,
            radial_quad_order=radial_quad_order, mp_dps=mp_dps,
        )
    th_n, th_w = sps.roots_legendre(deg_theta)
    theta, w_th = 0.25 * np.pi * (th_n + 1.0), 0.25 * np.pi * th_w
    cs, ss, s2 = np.cos(theta) ** 2, np.sin(theta) ** 2, np.sin(2.0 * theta)
    rho_n, rho_w = _duffy_radial_nodes_weights(
        radial_rule, radial_quad_order, mp_dps
    )
    corners = ((a, c), (b, c), (b, d), (a, d))
    area, total = max(1.0, (b - a) * (d - c)), 0.0
    for i in range(4):
        e1x, e1y = corners[i][0] - sx, corners[i][1] - sy
        e2x, e2y = corners[(i + 1) % 4][0] - sx, corners[(i + 1) % 4][1] - sy
        if abs(det := e1x * e2y - e1y * e2x) < 1.0e-14 * area:
            continue
        for it, wt in enumerate(w_th):
            dx = e1x * cs[it] + e2x * ss[it]
            dy = e1y * cs[it] + e2y * ss[it]
            jt = det * s2[it]
            vals = [
                _checked(
                    _to_scalar(func(sx + dx * r, sy + dy * r, *args)) * (jt * r),
                    r, (r, sx + dx * r, sy + dy * r),
                )
                for r in rho_n
            ]
            total += wt * np.dot(rho_w, vals)
    return total, 0.0


def box_quad(func, a, b, c, d, singular_point, args=()):
    """Compute a singular 2D integral on ``[a, b] x [c, d]`` via Duffy rule."""
    if a > b or c > d:
        raise ValueError(f"box bounds require a <= b, c <= d; got ({a},{b},{c},{d})")
    return box_quad_duffy_radial_nd(
        func, ((a, b), (c, d)), singular_point, args=args,
        radial_rule="tanh-sinh-fast", deg_regular=20, radial_quad_order=61,
    )
