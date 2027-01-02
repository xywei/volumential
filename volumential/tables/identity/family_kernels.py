# SPDX-License-Identifier: MIT
"""Idiomatic Loopty kernels of the kernel-family identity table builder."""

from __future__ import annotations

from typing import Any

from loopty import Arr, Fin, Real, dims, kernel, scratch
from loopty.math import arctan, arctan2, fmax, log, log1p, sqrt, where


__all__ = [
    "by_parts", "directional_stress_faces", "edge_functions", "euler_area_rows",
    "euler_volume_rows", "lowered_faces", "planar_lines", "radial_offset_faces",
    "recurrence_faces", "solid_angle_faces", "times_offset",
]

n, m, nf, nt, D, K = dims("n m nf nt D K")
_SEED = 1e-290


def _line_functions(
    s: Any, d2: Any, eta: Any, miller: Any, rho_forward: Any, Qb: Any
) -> tuple[Any, ...]:
    near, far, lam_m1, lam, mu, rho, q0 = (scratch((nf,), Real) for _ in range(7))
    P, Qf, Q = (scratch((n + 2, nf), Real) for _ in range(3))
    for i in Fin[nf]:
        ins = 1.0 - abs(eta[i])
        nr, fr = sqrt(d2[i] + ins * ins), sqrt(d2[i] + (2.0 - ins) ** 2)
        near[i], far[i] = nr, fr
        lm1 = fmax(1e-300, 0.5 * (
            where(ins > 0.0, d2[i] / (nr + abs(ins)), nr - ins)
            + d2[i] / (fr + (2.0 - ins))))
        lam_m1[i], lam[i], mu[i] = lm1, 1.0 + lm1, eta[i] / (1.0 + lm1)
        rho[i], q0[i] = 1.0 + lm1 + sqrt(lm1 * (lm1 + 2.0)), 0.5 * log1p(2.0 / lm1)
        P[0, i], P[1, i], Qf[0, i] = 1.0, mu[i], q0[i]
        Qf[1, i], Qb[s, n + D, i], Qb[s, n + D + 1, i] = (
            lam[i] * q0[i] - 1.0, _SEED, 0.0)
    for b in Fin[n]:
        for i in Fin[nf]:
            P[b + 2, i] = ((2 * b + 3) * mu[i] * P[b + 1, i]
                           - (b + 1) * P[b, i]) / (b + 2)
            Qf[b + 2, i] = ((2 * b + 3) * lam[i] * Qf[b + 1, i]
                            - (b + 1) * Qf[b, i]) / (b + 2)
    for k in Fin[n + D]:
        b = n + D - 1 - k
        for i in Fin[nf]:
            Qb[s, b, i] = (miller[b, 0] * lam[i] * Qb[s, b + 1, i]
                           - miller[b, 1] * Qb[s, b + 2, i])
    for b, i in Q.dom:
        Q[b, i] = where(rho[i] <= rho_forward, Qf[b, i],
                        q0[i] * Qb[s, b, i] / Qb[s, 0, i])
    return near, far, lam_m1, mu, P, Q


def _offset_moments(d2: Any, eta: Any, P: Any, Q: Any) -> Any:
    M = scratch((n + 2, nf), Real)
    for i in Fin[nf]:
        off = (d2[i] > 0.0) | (abs(eta[i]) > 1.0)
        M[0, i] = 2.0 * where(off, P[1, i] * Q[1, i] - eta[i] * Q[0, i], -eta[i])
    for b in Fin[n]:
        for i in Fin[nf]:
            off = (d2[i] > 0.0) | (abs(eta[i]) > 1.0)
            M[b + 1, i] = 2.0 * where(
                off,
                ((b + 2) * P[b + 2, i] * Q[b + 2, i] + (b + 1) * P[b, i] * Q[b, i])
                / (2 * b + 3) - eta[i] * P[b + 1, i] * Q[b + 1, i],
                (P[b, i] - P[b + 2, i]) / (2 * b + 3))
    return M


def _distance_moments(
    d2: Any, eta: Any, near: Any, far: Any, Q: Any, M: Any
) -> Any:
    out = scratch((n + 1, nf), Real)
    for i in Fin[nf]:
        out[0, i] = (0.5 * ((1.0 - abs(eta[i])) * near[i]
                            + (1.0 + abs(eta[i])) * far[i]) + d2[i] * Q[0, i])
    for b in Fin[n - 1]:
        for i in Fin[nf]:
            out[b + 1, i] = (M[b, i] - M[b + 2, i]) / (2 * b + 3)
    return out


def _cubic_moments(
    d2: Any, near: Any, far: Any, lam_m1: Any, mu: Any, P: Any, Q: Any
) -> tuple[Any, Any]:
    c, lam2_m1, one_mu2 = (scratch((nf,), Real) for _ in range(3))
    along, across = scratch((n + 1, nf), Real), scratch((n + 1, nf), Real)
    for i in Fin[nf]:
        prod = near[i] * far[i]
        c[i], lam2_m1[i] = where(prod > 0.0, 2.0 / fmax(prod, 1e-300), 0.0), (
            lam_m1[i] * (lam_m1[i] + 2.0))
        one_mu2[i] = d2[i] / lam2_m1[i]
        along[0, i], across[0, i] = -c[i] * mu[i], c[i] * (1.0 + lam_m1[i]) * (
            one_mu2[i])
    for b in Fin[n]:
        for i in Fin[nf]:
            lam = 1.0 + lam_m1[i]
            along[b + 1, i] = (b + 1) * c[i] * (
                lam * P[b, i] * Q[b + 1, i] - mu[i] * P[b + 1, i] * Q[b, i])
            across[b + 1, i] = (b + 1) * c[i] * (
                lam * one_mu2[i] * P[b + 1, i] * (Q[b, i] - lam * Q[b + 1, i])
                + mu[i] * lam2_m1[i] * (P[b, i] - mu[i] * P[b + 1, i]) * Q[b + 1, i])
    return along, across


def _directions(
    count: int, d2: Any, first: Any, second: Any, combine: Any, lift: Any
) -> Any:
    delta = scratch((nf,), Real)
    A, B = scratch((K + 1, nf), Real), scratch((K + 1, nf), Real)
    U, T = scratch((count, nf), Real), scratch((count, nf), Real)
    for i in Fin[nf]:
        delta[i], A[0, i], B[0, i] = sqrt(d2[i]), 1.0, 1.0
    for k in Fin[K]:
        for i in Fin[nf]:
            A[k + 1, i] = A[k, i] * where(d2[i] > 0.0, first[i] / delta[i], 0.0)
            B[k + 1, i] = B[k, i] * where(d2[i] > 0.0, second[i] / delta[i], 0.0)
    for p in Fin[count]:
        for j in Fin[K + 1]:
            for k in Fin[K + 1]:
                for i in Fin[nf]:
                    U[p, i] += combine[p, j, k] * A[j, i] * B[k, i]
        for i in Fin[nf]:
            T[p, i] = U[p, i] * (
                lift[p, 0] * where(d2[i] > 0.0, 1.0 / delta[i], 0.0)
                + lift[p, 1] + lift[p, 2] * delta[i])
    return T


def _face_offset_d2(
    nodes: Any, s: Any, height: Any, e_gauss: Any
) -> tuple[Any, Any]:
    d2, offset = scratch((nf,), Real), scratch((nf,), Real)
    for i in Fin[nf]:
        offset[i] = nodes[s] - e_gauss[i]
        d2[i] = height[i] * height[i] + (nodes[s] - e_gauss[i]) ** 2
    return offset, d2


def _add_solid_angle(height: Any, eta: Any, target: Any, *, signed: bool) -> None:
    for u in Fin[2]:
        for v in Fin[2]:
            for i in Fin[nf]:
                x, y = 1.0 - (1 - 2 * u) * eta[0, i], 1.0 - (1 - 2 * v) * eta[1, i]
                r = sqrt(height[i] ** 2 + x * x + y * y)
                if signed:
                    target[1, 1, i] += where(
                        height[i] != 0.0, arctan(x * y / (height[i] * r)), 0.0)
                else:
                    ah = abs(height[i])
                    target[1, 1, i] -= ah * where(
                        height[i] != 0.0, arctan(x * y / (ah * r)), 0.0)


@kernel
def radial_offset_faces(
    nodes: Arr[Fin[m], Real], wp: Arr[Fin[n], Fin[m], Real],
    miller: Arr[Fin[n + D], Fin[2], Real], height: Arr[Fin[nf], Real],
    e_gauss: Arr[Fin[nf], Real], e_line: Arr[Fin[nf], Real],
    combine: Arr[Fin[3], Fin[K + 1], Fin[K + 1], Real],
    lift: Arr[Fin[3], Fin[3], Real], faces: Arr[Fin[n], Fin[n], Fin[nf], Real],
    rho_forward: Real,
) -> None:
    """Add semi-analytic face moments for ``1/r``, ``r``, and ``d_l/r``."""
    Qb: Arr[Fin[m], Fin[n + D + 2], Fin[nf], Real]
    for s in nodes.dom:
        offset, d2 = _face_offset_d2(nodes, s, height, e_gauss)
        T = _directions(3, d2, offset, height, combine, lift)
        near, far, _lm1, _mu, P, Q = _line_functions(
            s, d2, e_line, miller, rho_forward, Qb)
        M = _offset_moments(d2, e_line, P, Q)
        R = _distance_moments(d2, e_line, near, far, Q, M)
        line = scratch((n, nf), Real)
        for b, i in line.dom:
            line[b, i] = (T[0, i] * 2.0 * P[b, i] * Q[b, i]
                          + T[1, i] * R[b, i] + T[2, i] * M[b, i])
        for g, b, i in faces.dom:
            faces[g, b, i] += wp[g, s] * line[b, i]


@kernel
def directional_stress_faces(
    nodes: Arr[Fin[m], Real], wp: Arr[Fin[n], Fin[m], Real],
    miller: Arr[Fin[n + D], Fin[2], Real], height: Arr[Fin[nf], Real],
    e_gauss: Arr[Fin[nf], Real], e_line: Arr[Fin[nf], Real],
    combine: Arr[Fin[5], Fin[K + 1], Fin[K + 1], Real],
    lift: Arr[Fin[5], Fin[3], Real], faces: Arr[Fin[n], Fin[n], Fin[nf], Real],
    rho_forward: Real,
) -> None:
    """Add semi-analytic face moments for ``1/r`` through ``delta^4 / r^5``."""
    Qb: Arr[Fin[m], Fin[n + D + 2], Fin[nf], Real]
    for s in nodes.dom:
        offset, d2 = _face_offset_d2(nodes, s, height, e_gauss)
        T = _directions(5, d2, offset, height, combine, lift)
        near, far, lam_m1, mu, P, Q = _line_functions(
            s, d2, e_line, miller, rho_forward, Qb)
        along, across = _cubic_moments(d2, near, far, lam_m1, mu, P, Q)
        c = scratch((5, nf), Real)
        dP, ddP, S = (scratch((n + 1, nf), Real) for _ in range(3))
        Sr = scratch((n + 2, nf), Real)
        for i in Fin[nf]:
            lam, l2m1 = 1.0 + lam_m1[i], lam_m1[i] * (lam_m1[i] + 2.0)
            lam2, mu2, w, sep = lam * lam, mu[i] * mu[i], d2[i] / l2m1, (
                near[i] * far[i])
            has_stress = (T[3, i] != 0.0) | (T[4, i] != 0.0)
            rat = where(has_stress, d2[i] / fmax(sep, 1e-300), 0.0)
            sc = where(has_stress, 2.0 / fmax(3.0 * sep * sep, 1e-300), 0.0)
            c[0, i] = sc * (
                T[4, i] * lam * w * ((lam2 + 1.0) * w + 2.0 * (lam2 + mu2) * rat)
                - T[3, i] * rat * mu[i] * (3.0 * lam2 + mu2))
            c[1, i] = sc * (T[3, i] * (lam2 * w * w - mu2 * d2[i])
                            + T[4, i] * 2.0 * w * d2[i] * lam * mu[i])
            c[2, i] = sc * (
                T[3, i] * rat * lam * w * (lam2 + 3.0 * mu2)
                + T[4, i] * d2[i] * mu[i] * (d2[i] + 2.0 * (lam2 + mu2) * rat))
            c[3, i] = sc * T[4, i] * d2[i] * d2[i] * mu2
            c[4, i] = sc * d2[i] * (T[4, i] * w * lam2 - T[3, i] * 2.0 * lam * mu[i])
            Sr[0, i], S[0, i], Sr[1, i] = 1.0, 1.0, lam - l2m1 * Q[0, i]
        for b in Fin[n]:
            for i in Fin[nf]:
                l2m1 = lam_m1[i] * (lam_m1[i] + 2.0)
                Sr[b + 2, i] = Sr[b, i] - (2 * b + 3) * l2m1 * Q[b + 1, i]
        for b in Fin[n - 1]:
            for i in Fin[nf]:
                dP[b + 2, i] = dP[b, i] + (2 * b + 1) * P[b, i]
        for b in Fin[n - 1]:
            for i in Fin[nf]:
                ddP[b + 2, i] = ddP[b, i] + (2 * b + 1) * dP[b + 1, i]
                S[b + 1, i] = where(
                    lam_m1[i] * (lam_m1[i] + 2.0) * n * n < 0.5, Sr[b + 1, i],
                    (b + 1) * (Q[b, i] - (1.0 + lam_m1[i]) * Q[b + 1, i]))
        line = scratch((n, nf), Real)
        for b, i in line.dom:
            line[b, i] = (
                T[0, i] * 2.0 * P[b, i] * Q[b, i] + T[1, i] * along[b, i]
                + T[2, i] * across[b, i]
                + (c[0, i] * P[b, i] + c[1, i] * dP[b + 1, i]) * S[b, i]
                + (c[2, i] * dP[b + 1, i] + c[3, i] * ddP[b + 1, i]
                   + b * (b + 1) * c[4, i] * P[b, i]) * Q[b, i])
        for g, b, i in faces.dom:
            faces[g, b, i] += wp[g, s] * line[b, i]


@kernel
def edge_functions(
    miller: Arr[Fin[n + D], Fin[2], Real], dist2: Arr[Fin[m], Fin[nf], Real],
    along: Arr[Fin[m], Fin[nf], Real],
    out: Arr[Fin[5], Fin[m], Fin[n], Fin[nf], Real], rho_forward: Real,
) -> None:
    """Moments of ``r``, ``1/r``, ``d_l/r``, ``d_l/r^3``, and ``d^2/r^3``."""
    Qb: Arr[Fin[m], Fin[n + D + 2], Fin[nf], Real]
    for s in Fin[m]:
        d2, eta = scratch((nf,), Real), scratch((nf,), Real)
        for i in Fin[nf]:
            d2[i], eta[i] = dist2[s, i], along[s, i]
        near, far, lam_m1, mu, P, Q = _line_functions(
            s, d2, eta, miller, rho_forward, Qb)
        M = _offset_moments(d2, eta, P, Q)
        R = _distance_moments(d2, eta, near, far, Q, M)
        first, second = _cubic_moments(d2, near, far, lam_m1, mu, P, Q)
        for b in Fin[n]:
            for i in Fin[nf]:
                out[0, s, b, i], out[1, s, b, i] = R[b, i], 2.0 * P[b, i] * Q[b, i]
                out[2, s, b, i], out[3, s, b, i], out[4, s, b, i] = (
                    M[b, i], first[b, i], second[b, i])


@kernel
def recurrence_faces(
    height: Arr[Fin[nf], Real], eta: Arr[Fin[2], Fin[nf], Real],
    edge: Arr[Fin[4], Fin[n + 1], Fin[nf], Real], edge0: Arr[Fin[4], Fin[nf], Real],
    inverse: Arr[Fin[n + 1], Fin[n + 1], Fin[nf], Real],
    distance: Arr[Fin[n + 1], Fin[n + 1], Fin[nf], Real],
) -> None:
    """Coupled in-face recurrences for ``int P_a P_b / r`` and ``int P_a P_b r``."""
    F, R = scratch((n + 2, n + 2, nf), Real), scratch((n + 2, n + 2, nf), Real)
    S0, S1 = scratch((n + 3, n + 2, nf), Real), scratch((n + 2, n + 3, nf), Real)

    def euler_step(a: Any, b: Any) -> None:
        for i in Fin[nf]:
            S0[a + 2, b + 1, i] = S0[a, b + 1, i] + (2 * a - 1) * R[a, b + 1, i]
            S1[a + 1, b + 2, i] = S1[a + 1, b, i] + (2 * b - 1) * R[a + 1, b, i]
            R[a + 1, b + 1, i] = (
                (1.0 - eta[0, i]) * edge[0, b, i]
                + (1 - 2 * (a % 2)) * (1.0 + eta[0, i]) * edge[1, b, i]
                + (1.0 - eta[1, i]) * edge[2, a, i]
                + (1 - 2 * (b % 2)) * (1.0 + eta[1, i]) * edge[3, a, i]
                + height[i] * height[i] * F[a + 1, b + 1, i]
                - (S0[a + 1, b + 1, i] - eta[0, i] * S0[a + 2, b + 1, i])
                - (S1[a + 1, b + 1, i] - eta[1, i] * S1[a + 1, b + 2, i])
            ) / (3 + a + b)

    for i in Fin[nf]:
        F[1, 1, i] = (
            (1.0 - eta[0, i]) * edge0[0, i] + (1.0 + eta[0, i]) * edge0[1, i]
            + (1.0 - eta[1, i]) * edge0[2, i] + (1.0 + eta[1, i]) * edge0[3, i])
    _add_solid_angle(height, eta, F, signed=False)
    euler_step(0, 0)
    for b in Fin[n]:
        for i in Fin[nf]:
            F[1, b + 2, i] = (
                (2 * b + 1) * (
                    eta[1, i] * F[1, b + 1, i] + edge[2, 0, i]
                    - (1 - 2 * (b % 2)) * edge[3, 0, i] - S1[1, b + 2, i])
                - b * F[1, b, i]) / (b + 1)
        euler_step(0, b + 1)
    for a in Fin[n]:
        for b in Fin[n + 1]:
            for i in Fin[nf]:
                F[a + 2, b + 1, i] = (
                    (2 * a + 1) * (
                        eta[0, i] * F[a + 1, b + 1, i] + edge[0, b, i]
                        - (1 - 2 * (a % 2)) * edge[1, b, i] - S0[a + 2, b + 1, i])
                    - a * F[a, b + 1, i]) / (a + 1)
            euler_step(a + 1, b)
    for a, b, i in inverse.dom:
        inverse[a, b, i], distance[a, b, i] = F[a + 1, b + 1, i], R[a + 1, b + 1, i]


@kernel
def times_offset(
    eta: Arr[Fin[nf], Real], moments: Arr[Fin[n + 1], Fin[n], Fin[nf], Real],
    out: Arr[Fin[n], Fin[n], Fin[nf], Real],
) -> None:
    """Moments of ``(v - eta) k`` from those of ``k`` along axis 0."""
    below = scratch((n + 1, n, nf), Real)
    for a, b, i in out.dom:
        below[a + 1, b, i] = (a + 1) * moments[a, b, i]
    for a, b, i in out.dom:
        out[a, b, i] = (((a + 1) * moments[a + 1, b, i] + below[a, b, i])
                        / (2 * a + 1) - eta[i] * moments[a, b, i])


@kernel
def by_parts(
    moments: Arr[Fin[n], Fin[n], Fin[nf], Real], plus: Arr[Fin[n], Fin[nf], Real],
    minus: Arr[Fin[n], Fin[nf], Real], out: Arr[Fin[n], Fin[n], Fin[nf], Real],
) -> None:
    """Moments of ``d_v k`` from those of ``k`` and its edges along axis 0."""
    S = scratch((n + 1, n, nf), Real)
    for a in Fin[n - 1]:
        for b, i in plus.dom:
            S[a + 2, b, i] = S[a, b, i] + (2 * a + 1) * moments[a, b, i]
    for a, b, i in out.dom:
        out[a, b, i] = plus[b, i] - (1 - 2 * (a % 2)) * minus[b, i] - S[a + 1, b, i]


@kernel
def solid_angle_faces(
    height: Arr[Fin[nf], Real], eta: Arr[Fin[2], Fin[nf], Real],
    first: Arr[Fin[n + 1], Fin[n + 1], Fin[nf], Real],
    second: Arr[Fin[n + 1], Fin[n + 1], Fin[nf], Real],
    out: Arr[Fin[n + 1], Fin[n + 1], Fin[nf], Real],
) -> None:
    """Face moments of ``h / r^3`` by 3-term recurrences from solid angle."""
    W = scratch((n + 2, n + 2, nf), Real)
    _add_solid_angle(height, eta, W, signed=True)
    for b in Fin[n]:
        for i in Fin[nf]:
            W[1, b + 2, i] = ((2 * b + 1) * (eta[1, i] * W[1, b + 1, i]
                                             + second[0, b, i])
                              - b * W[1, b, i]) / (b + 1)
    for a in Fin[n]:
        for b in Fin[n + 1]:
            for i in Fin[nf]:
                W[a + 2, b + 1, i] = ((2 * a + 1) * (eta[0, i] * W[a + 1, b + 1, i]
                                                     + first[a, b, i])
                                      - a * W[a, b + 1, i]) / (a + 1)
    for a, b, i in out.dom:
        out[a, b, i] = W[a + 1, b + 1, i]


@kernel
def lowered_faces(
    eta: Arr[Fin[2], Fin[nf], Real], moments: Arr[Fin[n], Fin[n], Fin[nf], Real],
    edge: Arr[Fin[4], Fin[n], Fin[nf], Real],
    out: Arr[Fin[n], Fin[n], Fin[nf], Real], p: Real,
) -> None:
    """Moments of ``h^2 r^(p - 2)`` from those of ``r^p`` via in-face Euler."""
    S0, S1 = scratch((n + 1, n, nf), Real), scratch((n, n + 1, nf), Real)
    for a in Fin[n - 1]:
        for b in Fin[n]:
            for i in Fin[nf]:
                S0[a + 2, b, i] = S0[a, b, i] + (2 * a + 1) * moments[a, b, i]
    for a in Fin[n]:
        for b in Fin[n - 1]:
            for i in Fin[nf]:
                S1[a, b + 2, i] = S1[a, b, i] + (2 * b + 1) * moments[a, b, i]
    for a, b, i in out.dom:
        out[a, b, i] = (
            (2 + a + b + p) * moments[a, b, i]
            + (S0[a, b, i] - eta[0, i] * S0[a + 1, b, i])
            + (S1[a, b, i] - eta[1, i] * S1[a, b + 1, i])
            - edge[0, b, i] - (1 - 2 * (a % 2)) * edge[1, b, i]
            - edge[2, a, i] - (1 - 2 * (b % 2)) * edge[3, a, i]) / p


@kernel
def euler_volume_rows(
    xi: Arr[Fin[3], Fin[nt], Real],
    faces: Arr[Fin[3], Fin[2], Fin[n], Fin[n], Fin[nt], Real],
    rows: Arr[Fin[nt], Fin[n], Fin[n], Fin[n], Real], base: Real,
) -> None:
    """3D Euler volume recurrence producing Legendre moments ``(nt, n, n, n)``."""
    J = scratch((n + 1, n + 1, n + 1, nt), Real)
    S0, S1, S2 = (scratch((n + 2, n, n, nt), Real),
                  scratch((n, n + 2, n, nt), Real),
                  scratch((n, n, n + 2, nt), Real))
    for a in Fin[n]:
        for b in Fin[n]:
            for c in Fin[n]:
                for t in Fin[nt]:
                    S0[a + 2, b, c, t] = (
                        S0[a, b, c, t] + (2 * a - 1) * J[a, b + 1, c + 1, t])
                    S1[a, b + 2, c, t] = (
                        S1[a, b, c, t] + (2 * b - 1) * J[a + 1, b, c + 1, t])
                    S2[a, b, c + 2, t] = (
                        S2[a, b, c, t] + (2 * c - 1) * J[a + 1, b + 1, c, t])
                    J[a + 1, b + 1, c + 1, t] = (
                        (1.0 - xi[0, t]) * faces[0, 0, b, c, t]
                        + (1 - 2 * (a % 2)) * (1.0 + xi[0, t]) * faces[0, 1, b, c, t]
                        + (1.0 - xi[1, t]) * faces[1, 0, a, c, t]
                        + (1 - 2 * (b % 2)) * (1.0 + xi[1, t]) * faces[1, 1, a, c, t]
                        + (1.0 - xi[2, t]) * faces[2, 0, a, b, t]
                        + (1 - 2 * (c % 2)) * (1.0 + xi[2, t]) * faces[2, 1, a, b, t]
                        - (S0[a + 1, b, c, t] - xi[0, t] * S0[a + 2, b, c, t])
                        - (S1[a, b + 1, c, t] - xi[1, t] * S1[a, b + 2, c, t])
                        - (S2[a, b, c + 1, t] - xi[2, t] * S2[a, b, c + 2, t])
                    ) / (base + a + b + c)
    for t, a, b, c in rows.dom:
        rows[t, a, b, c] = J[a + 1, b + 1, c + 1, t]


@kernel
def planar_lines(
    height: Arr[Fin[nf], Real], eta: Arr[Fin[nf], Real],
    miller: Arr[Fin[n + 1 + D], Fin[2], Real], combine: Arr[Fin[9], Fin[nf], Real],
    out: Arr[Fin[n], Fin[nf], Real], rho_forward: Real,
) -> None:
    """Closed-form 2D segment moments for nine planar line functions."""
    Qx: Arr[Fin[n + D + 3], Fin[nf], Real]
    Qy: Arr[Fin[n + D + 3], Fin[nf], Real]
    rho, q0x, q0y, sx, sy, ox, oy = (scratch((nf,), Real) for _ in range(7))
    Fx, Fy, X, Y = (scratch((n + 3, nf), Real) for _ in range(4))
    G, R = scratch((n + 2, nf), Real), scratch((n + 2, nf), Real)
    N, Zx, Zy = (scratch((n + 1, nf), Real) for _ in range(3))
    for i in Fin[nf]:
        h2, bey = height[i] * height[i], abs(eta[i]) - 1.0
        nr, fr = h2 + bey * bey, h2 + (bey + 2.0) * (bey + 2.0)
        half = 0.5 * (sqrt(nr) + sqrt(fr))
        rho[i] = half + sqrt(fmax(0.0, (half - 1.0) * (half + 1.0)))
        q0x[i] = where(eta[i] < 0.0, -0.25, 0.25) * log1p(4.0 * abs(eta[i]) / nr)
        q0y[i] = -0.5 * arctan2(2.0 * height[i], h2 + bey * (bey + 2.0))
        Fx[0, i], Fy[0, i] = q0x[i], q0y[i]
        Fx[1, i] = eta[i] * q0x[i] - height[i] * q0y[i] - 1.0
        Fy[1, i] = eta[i] * q0y[i] + height[i] * q0x[i]
        Qx[n + D + 1, i], Qx[n + D + 2, i] = _SEED, 0.0
        Qy[n + D + 1, i], Qy[n + D + 2, i] = 0.0, 0.0
    for b in Fin[n + 1]:
        for i in Fin[nf]:
            Fx[b + 2, i] = (
                (2 * b + 3) * (eta[i] * Fx[b + 1, i] - height[i] * Fy[b + 1, i])
                - (b + 1) * Fx[b, i]) / (b + 2)
            Fy[b + 2, i] = (
                (2 * b + 3) * (eta[i] * Fy[b + 1, i] + height[i] * Fx[b + 1, i])
                - (b + 1) * Fy[b, i]) / (b + 2)
    for k in Fin[n + 1 + D]:
        b = n + D - k
        for i in Fin[nf]:
            Qx[b, i] = (
                miller[b, 0] * (eta[i] * Qx[b + 1, i] - height[i] * Qy[b + 1, i])
                - miller[b, 1] * Qx[b + 2, i])
            Qy[b, i] = (
                miller[b, 0] * (eta[i] * Qy[b + 1, i] + height[i] * Qx[b + 1, i])
                - miller[b, 1] * Qy[b + 2, i])
    for i in Fin[nf]:
        sz = fmax(abs(Qx[0, i]), abs(Qy[0, i]))
        cx, cy = Qx[0, i] / sz, Qy[0, i] / sz
        den = (cx * cx + cy * cy) * sz
        sx[i], sy[i] = (q0x[i] * cx + q0y[i] * cy) / den, (
            q0y[i] * cx - q0x[i] * cy) / den
    for b, i in X.dom:
        X[b, i] = where(rho[i] <= rho_forward, Fx[b, i],
                        sx[i] * Qx[b, i] - sy[i] * Qy[b, i])
        Y[b, i] = where(rho[i] <= rho_forward, Fy[b, i],
                        sx[i] * Qy[b, i] + sy[i] * Qx[b, i])
    for i in Fin[nf]:
        h2 = height[i] * height[i]
        lt, rt = h2 + (1.0 + eta[i]) ** 2, h2 + (1.0 - eta[i]) ** 2
        G[0, i] = 2.0 * X[1, i] + 0.5 * (log(lt) + log(rt))
        R[0, i] = (0.5 * ((1.0 - eta[i]) * rt * log(rt)
                          + (1.0 + eta[i]) * lt * log(lt))
                   - (2.0 + 6.0 * eta[i] * eta[i]) / 3.0) / 3.0
        x, y = (eta[i] - 1.0) * (eta[i] + 1.0) - h2, 2.0 * eta[i] * height[i]
        ox[i], oy[i] = height[i] * x / (x * x + y * y), (
            -height[i] * y / (x * x + y * y))
        Zx[0, i], Zy[0, i] = -ox[i], -oy[i]
    for b in Fin[n + 1]:
        for i in Fin[nf]:
            G[b + 1, i] = 2.0 * (X[b + 2, i] - X[b, i]) / (2 * b + 3)
    for i in Fin[nf]:
        R[0, i] += 2.0 * height[i] * height[i] * G[0, i] / 3.0
        N[0, i] = G[1, i] - eta[i] * G[0, i]
    for b in Fin[n]:
        for i in Fin[nf]:
            N[b + 1, i] = (((b + 2) * G[b + 2, i] + (b + 1) * G[b, i]) / (2 * b + 3)
                           - eta[i] * G[b + 1, i])
            x = eta[i] * X[b + 1, i] - height[i] * Y[b + 1, i] - X[b, i]
            y = eta[i] * Y[b + 1, i] + height[i] * X[b + 1, i] - Y[b, i]
            Zx[b + 1, i], Zy[b + 1, i] = (
                (b + 1) * (x * ox[i] - y * oy[i]),
                (b + 1) * (x * oy[i] + y * ox[i]))
    for b in Fin[n - 1]:
        for i in Fin[nf]:
            R[b + 1, i] = (2.0 * (N[b, i] - N[b + 2, i])
                           + where(b == 0, -2.0 * eta[i], 0.0)
                           + where(b == 1, 2.0 / 3.0, 0.0)) / (2 * b + 3)
    for b, i in out.dom:
        out[b, i] = (
            combine[0, i] * G[b, i] + combine[1, i] * N[b, i]
            + combine[2, i] * R[b, i] + combine[3, i] * where(b == 0, 2.0, 0.0)
            + combine[4, i] * (where(b == 0, -2.0 * eta[i], 0.0)
                               + where(b == 1, 2.0 / 3.0, 0.0))
            - 2.0 * (combine[5, i] * X[b, i] + combine[6, i] * Y[b, i])
            - combine[7, i] * Zy[b, i] + combine[8, i] * (Zx[b, i] - Y[b, i]))


@kernel
def euler_area_rows(
    xi: Arr[Fin[2], Fin[nt], Real],
    edges: Arr[Fin[2], Fin[2], Fin[n], Fin[nt], Real],
    source: Arr[Fin[n], Fin[n], Fin[nt], Real],
    rows: Arr[Fin[nt], Fin[n], Fin[n], Real], base: Real,
) -> None:
    """2D Euler area recurrence producing Legendre moments ``(nt, n, n)``."""
    J = scratch((n + 1, n + 1, nt), Real)
    S0, S1 = scratch((n + 2, n, nt), Real), scratch((n, n + 2, nt), Real)
    for a in Fin[n]:
        for b in Fin[n]:
            for t in Fin[nt]:
                S0[a + 2, b, t] = S0[a, b, t] + (2 * a - 1) * J[a, b + 1, t]
                S1[a, b + 2, t] = S1[a, b, t] + (2 * b - 1) * J[a + 1, b, t]
                J[a + 1, b + 1, t] = (
                    (1.0 - xi[0, t]) * edges[0, 0, b, t]
                    + (1 - 2 * (a % 2)) * (1.0 + xi[0, t]) * edges[0, 1, b, t]
                    + (1.0 - xi[1, t]) * edges[1, 0, a, t]
                    + (1 - 2 * (b % 2)) * (1.0 + xi[1, t]) * edges[1, 1, a, t]
                    - source[a, b, t]
                    - (S0[a + 1, b, t] - xi[0, t] * S0[a + 2, b, t])
                    - (S1[a, b + 1, t] - xi[1, t] * S1[a, b + 2, t])
                ) / (base + a + b)
    for t, a, b in rows.dom:
        rows[t, a, b] = J[a + 1, b + 1, t]
