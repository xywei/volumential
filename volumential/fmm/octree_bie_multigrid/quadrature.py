# SPDX-License-Identifier: MIT
"""Triangle quadrature rules, Duffy/sinh transformations, and FE basis."""

from __future__ import annotations

import math
from typing import Literal

import numpy as np
from numpy.polynomial.legendre import leggauss


def _triangle_dunavant_rule(order: int) -> tuple[np.ndarray, np.ndarray]:
    """Return symmetric Gauss quadrature ``(uv, weights)`` on reference triangle."""
    if order == 1:
        return np.array([[1.0 / 3.0, 1.0 / 3.0]]), np.array([0.5])
    if order == 2:
        a, b = 1.0 / 6.0, 2.0 / 3.0
        return np.array([[a, a], [b, a], [a, b]]), np.full(3, 1.0 / 6.0)
    if order == 4:
        a1, w1 = 0.44594849091596489, 0.22338158967801147 * 0.5
        a2, w2 = 0.09157621350977074, 0.10995174365532187 * 0.5
        b1, b2 = 1.0 - 2.0 * a1, 1.0 - 2.0 * a2
        return (
            np.array([[a1, a1], [b1, a1], [a1, b1], [a2, a2], [b2, a2], [a2, b2]]),
            np.array([w1, w1, w1, w2, w2, w2]),
        )
    raise ValueError(
        f"Unsupported triangle quadrature order: {order!r} (use 1, 2, or 4)")


def _triangle_duffy_self_nodes(
    u0: float, v0: float, n_gl: int
) -> tuple[np.ndarray, np.ndarray]:
    """Build 3-subtriangle Duffy singular quadrature around ``(u0, v0)``."""
    t, w = leggauss(n_gl)
    s, ws = 0.5 * (t + 1.0), 0.5 * w
    ss, tt = np.meshgrid(s, s, indexing="ij")
    sf, tf, ww = ss.ravel(), tt.ravel(), (ws[:, None] * ws[None, :]).ravel()
    verts = np.array([[0.0, 0.0], [1.0, 0.0], [0.0, 1.0]])
    p0 = np.array([u0, v0], dtype=np.float64)
    uv_parts, w_parts = [], []
    for k in range(3):
        da, db = verts[k] - p0, verts[(k + 1) % 3] - p0
        jac = abs(float(da[0] * db[1] - da[1] * db[0]))
        if jac < 1e-15:
            continue
        uv_parts.append(
            p0[None, :]
            + sf[:,
            None] * ((1.0 - tf)[:, None] * da[None, :] + tf[:, None] * db[None, :])
        )
        w_parts.append((jac * sf) * ww)
    return np.vstack(uv_parts), np.concatenate(w_parts)


def _triangle_closest_point_uv(
    p: np.ndarray, v0: np.ndarray, v1: np.ndarray, v2: np.ndarray
) -> tuple[float, float, float]:
    """Return closest reference coordinates ``(u, v)`` and distance to triangle."""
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
        return float(1.0
            - w), float(w), float(np.linalg.norm(p - (v1 + w * (v2 - v1))))
    denom = max(va + vb + vc, 1e-30)
    u, v = vb / denom, vc / denom
    return float(u), float(v), float(np.linalg.norm(p - (v0 + u * ab + v * ac)))


def _triangle_near_singular_sinh_nodes(
    u0: float, v0: float, d_phys: float,
    v0_3: np.ndarray, v1_3: np.ndarray, v2_3: np.ndarray,
    n_r: int = 12, n_t: int = 12,
) -> tuple[np.ndarray, np.ndarray]:
    """Build 3-subtriangle polar-sinh quadrature around ``(u0, v0)``."""
    e1, e2 = v1_3 - v0_3, v2_3 - v0_3
    l1 = float(np.linalg.norm(e1))
    t1 = e1 / max(l1, 1e-30)
    n_vec = np.cross(e1, e2)
    area2 = float(np.linalg.norm(n_vec))
    t2 = np.cross(n_vec / max(area2, 1e-30), t1)
    e2_x, e2_y = float(np.dot(e2, t1)), float(np.dot(e2, t2))
    inv_e2_y = (1.0 if e2_y >= 0.0 else -1.0) / max(abs(e2_y), 1e-30)
    inv_l1, inv_area2 = 1.0 / max(l1, 1e-30), 1.0 / max(area2, 1e-30)
    verts_2d = np.array([[0.0, 0.0], [l1, 0.0], [e2_x, e2_y]])
    p0_2d = np.array([u0 * l1 + v0 * e2_x, v0 * e2_y])

    tr, wr = leggauss(n_r)
    tt, wt = leggauss(n_t)
    xi, w_xi, t_u, w_tu = 0.5 * (tr + 1.0), 0.5 * wr, 0.5 * (tt + 1.0), 0.5 * wt
    uv_parts, w_parts = [], []
    for k in range(3):
        da, db = verts_2d[k] - p0_2d, verts_2d[(k + 1) % 3] - p0_2d
        cross = float(da[0] * db[1] - da[1] * db[0])
        if abs(cross) < 1e-15 * area2:
            continue
        ta = math.atan2(float(da[1]), float(da[0]))
        dth = math.atan2(float(db[1]), float(db[0])) - ta
        dth -= 2.0 * math.pi if dth > math.pi else (-2.0 * math.pi if dth < -math.pi
            else 0.0)
        th, w_th = ta + dth * t_u, abs(dth) * w_tu
        cth, sth = np.cos(th), np.sin(th)
        r_max = cross / ((db[1] - da[1]) * cth - (db[0] - da[0]) * sth)
        eta = np.maximum(float(d_phys) / np.maximum(r_max, 1e-30), 1e-8)
        alpha_s = np.arcsinh(1.0 / eta)
        arg = xi[:, None] * alpha_s[None, :]
        rho = r_max[None, :] * eta[None, :] * np.sinh(arg)
        drho = r_max[None, :] * eta[None, :] * alpha_s[None, :] * np.cosh(arg)
        v_ref = (p0_2d[1] + rho * sth[None, :]) * inv_e2_y
        u_ref = ((p0_2d[0] + rho * cth[None, :]) - v_ref * e2_x) * inv_l1
        uv_parts.append(np.column_stack([u_ref.ravel(), v_ref.ravel()]))
        w_parts.append(((rho * drho * w_xi[:, None] * w_th[None,
            :]) * inv_area2).ravel())
    return np.vstack(uv_parts), np.concatenate(w_parts)


def _triangle_lagrange_eval(uv_nodes: np.ndarray, uv_eval: np.ndarray) -> np.ndarray:
    """Evaluate 2D Lagrange basis for 1-, 3-, or 6-node reference triangle."""
    n_n, u, v = uv_nodes.shape[0], uv_eval[:, 0], uv_eval[:, 1]
    if n_n == 1:
        return np.ones((uv_eval.shape[0], 1), dtype=np.float64)
    if n_n == 3:
        v_n = np.column_stack([np.ones(3), uv_nodes[:, 0], uv_nodes[:, 1]])
        v_e = np.column_stack([np.ones_like(u), u, v])
        return np.linalg.solve(v_n.T, v_e.T).T
    if n_n == 6:
        un, vn = uv_nodes[:, 0], uv_nodes[:, 1]
        v_n = np.column_stack([np.ones(6), un, vn, un * un, un * vn, vn * vn])
        v_e = np.column_stack([np.ones_like(u), u, v, u * u, u * v, v * v])
        return np.linalg.solve(v_n.T, v_e.T).T
    raise ValueError(f"Unsupported triangle node count: {n_n}")


def _fe_triangle_basis_and_grad(
    uv: np.ndarray, fe_order: Literal[1, 2]
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Evaluate conforming :math:`P_1`/:math:`P_2` basis and ``(du, dv)`` grads."""
    u, v = uv[:, 0], uv[:, 1]
    l0 = 1.0 - u - v
    if fe_order == 1:
        return (
            np.column_stack([l0, u, v]),
            np.broadcast_to(np.array([-1.0, 1.0, 0.0]), (uv.shape[0], 3)).copy(),
            np.broadcast_to(np.array([-1.0, 0.0, 1.0]), (uv.shape[0], 3)).copy(),
        )
    z = np.zeros_like(u)
    return (
        np.column_stack([
            l0 * (2.0 * l0 - 1.0), u * (2.0 * u - 1.0), v * (2.0 * v - 1.0),
            4.0 * l0 * u, 4.0 * u * v, 4.0 * v * l0,
        ]),
        np.column_stack([1.0 - 4.0 * l0, 4.0 * u - 1.0, z, 4.0 * (l0 - u), 4.0 * v,
        -4.0 * v]),
        np.column_stack([1.0 - 4.0 * l0, z, 4.0 * v - 1.0, -4.0 * u, 4.0 * u,
        4.0 * (l0 - v)]),
    )
