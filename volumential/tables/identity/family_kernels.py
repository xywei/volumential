# SPDX-License-Identifier: MIT
r"""Loopty kernels of the kernel-family table builder.

The numeric part of :mod:`volumential.tables.identity.family`, one textbook
kernel per step of the derivation.  A member of the family enters only through
arguments, so every member and every order runs the same compiled code.

In 3D five kernels take a face by Gauss quadrature in one in-face axis and
closed forms along the other.  They differ in the functions integrated along a
line, ``d_l`` the offset along it and ``delta`` the distance from it:

* ``inverse_distance_faces``: ``1/r``;
* ``distance_faces``: ``r``;
* ``offset_faces``: ``1/r`` and ``d_l / r``;
* ``directional_faces``: ``1/r``, ``d_l / r^3`` and ``delta^2 / r^3``;
* ``stress_faces``: the last two, ``delta^2 d_l / r^5`` and ``delta^4 / r^5``.

The faces next to the target come from their edges (``line_moments``,
``edge_functions``) by recurrences in the degrees: ``recurrence_faces`` for
``1/r`` and ``r``, and from those ``times_offset``, ``by_parts``,
``solid_angle_faces`` and ``lowered_faces`` for every other term.
``euler_volume_rows`` gives the box from its faces and ``slab_rows`` the box
from a stack of slices.

In 2D ``planar_lines`` has the closed forms along an edge,
``euler_area_rows`` the square from its edges and ``strip_rows`` the square
from a stack of lines.

A recurrence that starts from zeros below degree 0 is written on arrays
shifted by the number of terms it looks back, ``S[a + 2] = S[a] + ...``, so
that no statement needs a guard.
"""

from __future__ import annotations

from typing import Any

from loopty import Arr, Fin, Real, dims, kernel, scratch
from loopty.math import arctan, arctan2, fmax, log, log1p, sqrt, where


__all__ = [
    "by_parts",
    "directional_faces",
    "distance_faces",
    "edge_functions",
    "euler_area_rows",
    "euler_volume_rows",
    "inverse_distance_faces",
    "line_moments",
    "lowered_faces",
    "offset_faces",
    "planar_lines",
    "recurrence_faces",
    "slab_rows",
    "solid_angle_faces",
    "stress_faces",
    "strip_rows",
    "times_offset",
]

n, m, nf, nt, D, K = dims("n m nf nt D K")

#: First value of the backward recurrence; only ratios of its results are used.
_SEED = 1e-290


# {{{ lines


def _line_functions(
    s: Any, d2: Any, eta: Any, miller: Any, rho_forward: Any, Qb: Any
) -> tuple[Any, ...]:
    """Prolate coordinates of a line's targets, ``P_b(mu)`` and ``Q_b(lambda)``.

    For ``b < n + 2``.  ``Q_b`` is the minimal solution of the Legendre
    recurrence: run forward where the recurrence barely grows over the degrees
    needed, ``rho(lambda) <= rho_forward``, and backward from degree ``n + D``
    elsewhere.  Both are computed and one is taken per target.

    :arg s: the line's index into the work array *Qb*.
    :returns: the distances to the segment's nearer and farther end,
        ``lambda - 1``, ``mu``, and the arrays ``P`` and ``Q``.
    """
    near = scratch((nf,), Real)
    far = scratch((nf,), Real)
    lam_m1 = scratch((nf,), Real)
    lam = scratch((nf,), Real)
    mu = scratch((nf,), Real)
    rho = scratch((nf,), Real)
    q0 = scratch((nf,), Real)
    P = scratch((n + 2, nf), Real)
    Qf = scratch((n + 2, nf), Real)
    Q = scratch((n + 2, nf), Real)
    for i in Fin[nf]:
        inside = 1.0 - abs(eta[i])
        near[i] = sqrt(d2[i] + inside * inside)
        far[i] = sqrt(d2[i] + (2.0 - inside) * (2.0 - inside))
    for i in Fin[nf]:
        # (near + far) / 2 - 1 without cancellation; the floor keeps Q_0 finite
        # for a target on the segment, where its weight is zero
        inside = 1.0 - abs(eta[i])
        lam_m1[i] = fmax(1e-300, 0.5 * (
            where(inside > 0.0, d2[i] / (near[i] + abs(inside)), near[i] - inside)
            + d2[i] / (far[i] + (2.0 - inside))))
    for i in Fin[nf]:
        lam[i] = 1.0 + lam_m1[i]
        mu[i] = eta[i] / (1.0 + lam_m1[i])
        rho[i] = 1.0 + lam_m1[i] + sqrt(lam_m1[i] * (lam_m1[i] + 2.0))
    for i in Fin[nf]:
        q0[i] = 0.5 * log1p(2.0 / lam_m1[i])
    for i in Fin[nf]:
        P[0, i] = 1.0
        P[1, i] = mu[i]
        Qf[0, i] = q0[i]
        Qf[1, i] = lam[i] * q0[i] - 1.0
        Qb[s, n + D, i] = _SEED
        Qb[s, n + D + 1, i] = 0.0
    for b in Fin[n]:
        for i in Fin[nf]:
            P[b + 2, i] = (
                (2 * b + 3) * mu[i] * P[b + 1, i] - (b + 1) * P[b, i]) / (b + 2)
            Qf[b + 2, i] = (
                (2 * b + 3) * lam[i] * Qf[b + 1, i] - (b + 1) * Qf[b, i]) / (b + 2)
    for k in Fin[n + D]:
        b = n + D - 1 - k
        for i in Fin[nf]:
            Qb[s, b, i] = (
                miller[b, 0] * lam[i] * Qb[s, b + 1, i]
                - miller[b, 1] * Qb[s, b + 2, i])
    for b in Fin[n + 2]:
        for i in Fin[nf]:
            Q[b, i] = where(
                rho[i] <= rho_forward, Qf[b, i], q0[i] * Qb[s, b, i] / Qb[s, 0, i])
    return near, far, lam_m1, mu, P, Q


def _offset_moments(d2: Any, eta: Any, P: Any, Q: Any) -> Any:
    """``int P_b d_l / r`` along a line for ``b < n + 1``.

    ``d_l / r`` is ``sign(v - eta)`` for a target on the line's segment.
    """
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
    """``int P_b r`` along a line for ``b < n``, from the moments of ``d_l / r``.

    By parts, ``(2 b + 1) int P_b r = M[b - 1] - M[b + 1]``.
    """
    out = scratch((n + 1, nf), Real)
    for i in Fin[nf]:
        out[0, i] = 0.5 * (
            (1.0 - abs(eta[i])) * near[i] + (1.0 + abs(eta[i])) * far[i]
        ) + d2[i] * Q[0, i]
    for b in Fin[n - 1]:
        for i in Fin[nf]:
            out[b + 1, i] = (M[b, i] - M[b + 2, i]) / (2 * b + 3)
    return out


def _cubic_moments(
    d2: Any, near: Any, far: Any, lam_m1: Any, mu: Any, P: Any, Q: Any
) -> tuple[Any, Any]:
    """``int P_b d_l / r^3`` and ``int P_b delta^2 / r^3`` for ``b < n + 1``.

    For a target off the segment.
    """
    c = scratch((nf,), Real)
    lam2_m1 = scratch((nf,), Real)
    one_mu2 = scratch((nf,), Real)
    along = scratch((n + 1, nf), Real)
    across = scratch((n + 1, nf), Real)
    for i in Fin[nf]:
        c[i] = 2.0 / (near[i] * far[i])
        lam2_m1[i] = lam_m1[i] * (lam_m1[i] + 2.0)
    for i in Fin[nf]:
        one_mu2[i] = d2[i] / lam2_m1[i]
    for i in Fin[nf]:
        along[0, i] = -c[i] * mu[i]
        across[0, i] = c[i] * (1.0 + lam_m1[i]) * one_mu2[i]
    for b in Fin[n]:
        for i in Fin[nf]:
            lam = 1.0 + lam_m1[i]
            along[b + 1, i] = (b + 1) * c[i] * (
                lam * P[b, i] * Q[b + 1, i] - mu[i] * P[b + 1, i] * Q[b, i])
            across[b + 1, i] = (b + 1) * c[i] * (
                lam * one_mu2[i] * P[b + 1, i] * (Q[b, i] - lam * Q[b + 1, i])
                + mu[i] * lam2_m1[i]
                * (P[b, i] - mu[i] * P[b + 1, i]) * Q[b + 1, i])
    return along, across


def _directions(
    count: int, d2: Any, first: Any, second: Any, combine: Any, lift: Any
) -> Any:
    """The factor of each of *count* line functions in a member, per target.

    A polynomial in the cosines ``first / delta`` and ``second / delta`` of the
    offset across the line, times ``1 / delta``, 1 or ``delta``.

    :arg combine: its coefficients, by function and powers of the cosines.
    :arg lift: weights of the three powers of ``delta``, by function.
    """
    delta = scratch((nf,), Real)
    A = scratch((K + 1, nf), Real)
    B = scratch((K + 1, nf), Real)
    U = scratch((count, nf), Real)
    T = scratch((count, nf), Real)
    for i in Fin[nf]:
        delta[i] = sqrt(d2[i])
        A[0, i] = 1.0
        B[0, i] = 1.0
    for k in Fin[K]:
        for i in Fin[nf]:
            A[k + 1, i] = A[k, i] * where(
                d2[i] > 0.0, first[i] / delta[i], 0.0)
            B[k + 1, i] = B[k, i] * where(
                d2[i] > 0.0, second[i] / delta[i], 0.0)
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


# }}}


# {{{ faces: Gauss in one axis, closed forms along the other


@kernel
def inverse_distance_faces(
    nodes: Arr[Fin[m], Real],
    wp: Arr[Fin[n], Fin[m], Real],
    miller: Arr[Fin[n + D], Fin[2], Real],
    height: Arr[Fin[nf], Real],
    e_gauss: Arr[Fin[nf], Real],
    e_line: Arr[Fin[nf], Real],
    faces: Arr[Fin[n], Fin[n], Fin[nf], Real],
    rho_forward: Real,
) -> None:
    """Add ``int P_g(v) P_l(w) / r``: along a line, ``2 P_l(mu) Q_l(lambda)``."""
    Qb: Arr[Fin[m], Fin[n + D + 2], Fin[nf], Real]
    for s in nodes.dom:
        d2 = scratch((nf,), Real)
        for i in Fin[nf]:
            d2[i] = height[i] * height[i] + (nodes[s] - e_gauss[i]) ** 2
        _near, _far, _lam_m1, _mu, P, Q = _line_functions(
            s, d2, e_line, miller, rho_forward, Qb)
        line = scratch((n, nf), Real)
        for b in Fin[n]:
            for i in Fin[nf]:
                line[b, i] = 2.0 * P[b, i] * Q[b, i]
        for g, b, i in faces.dom:
            faces[g, b, i] += wp[g, s] * line[b, i]


@kernel
def distance_faces(
    nodes: Arr[Fin[m], Real],
    wp: Arr[Fin[n], Fin[m], Real],
    miller: Arr[Fin[n + D], Fin[2], Real],
    height: Arr[Fin[nf], Real],
    e_gauss: Arr[Fin[nf], Real],
    e_line: Arr[Fin[nf], Real],
    faces: Arr[Fin[n], Fin[n], Fin[nf], Real],
    rho_forward: Real,
) -> None:
    """Add ``int P_g(v) P_l(w) r``."""
    Qb: Arr[Fin[m], Fin[n + D + 2], Fin[nf], Real]
    for s in nodes.dom:
        d2 = scratch((nf,), Real)
        for i in Fin[nf]:
            d2[i] = height[i] * height[i] + (nodes[s] - e_gauss[i]) ** 2
        near, far, _lam_m1, _mu, P, Q = _line_functions(
            s, d2, e_line, miller, rho_forward, Qb)
        line = _distance_moments(
            d2, e_line, near, far, Q, _offset_moments(d2, e_line, P, Q))
        for g, b, i in faces.dom:
            faces[g, b, i] += wp[g, s] * line[b, i]


@kernel
def offset_faces(
    nodes: Arr[Fin[m], Real],
    wp: Arr[Fin[n], Fin[m], Real],
    miller: Arr[Fin[n + D], Fin[2], Real],
    height: Arr[Fin[nf], Real],
    e_gauss: Arr[Fin[nf], Real],
    e_line: Arr[Fin[nf], Real],
    combine: Arr[Fin[2], Fin[K + 1], Fin[K + 1], Real],
    lift: Arr[Fin[2], Fin[3], Real],
    faces: Arr[Fin[n], Fin[n], Fin[nf], Real],
    rho_forward: Real,
) -> None:
    """Add the moments of a combination of ``1/r`` and ``d_l / r``.

    :arg combine: by function, powers of the cosine along the Gauss axis and
        of that along the normal: see :func:`_directions`.
    """
    Qb: Arr[Fin[m], Fin[n + D + 2], Fin[nf], Real]
    for s in nodes.dom:
        d2 = scratch((nf,), Real)
        offset = scratch((nf,), Real)
        for i in Fin[nf]:
            offset[i] = nodes[s] - e_gauss[i]
            d2[i] = height[i] * height[i] + (nodes[s] - e_gauss[i]) ** 2
        T = _directions(2, d2, offset, height, combine, lift)
        _near, _far, _lam_m1, _mu, P, Q = _line_functions(
            s, d2, e_line, miller, rho_forward, Qb)
        line = scratch((n, nf), Real)
        M = _offset_moments(d2, e_line, P, Q)
        for b in Fin[n]:
            for i in Fin[nf]:
                line[b, i] = T[0, i] * 2.0 * P[b, i] * Q[b, i] + T[1, i] * M[b, i]
        for g, b, i in faces.dom:
            faces[g, b, i] += wp[g, s] * line[b, i]


@kernel
def directional_faces(
    nodes: Arr[Fin[m], Real],
    wp: Arr[Fin[n], Fin[m], Real],
    miller: Arr[Fin[n + D], Fin[2], Real],
    height: Arr[Fin[nf], Real],
    e_gauss: Arr[Fin[nf], Real],
    e_line: Arr[Fin[nf], Real],
    combine: Arr[Fin[3], Fin[K + 1], Fin[K + 1], Real],
    lift: Arr[Fin[3], Fin[3], Real],
    faces: Arr[Fin[n], Fin[n], Fin[nf], Real],
    rho_forward: Real,
) -> None:
    """Add the moments of a combination of ``1/r``, ``d_l / r^3``, ``delta^2 / r^3``.

    :arg combine: by function, powers of the cosine along the Gauss axis and
        of that along the normal: see :func:`_directions`.
    """
    Qb: Arr[Fin[m], Fin[n + D + 2], Fin[nf], Real]
    for s in nodes.dom:
        d2 = scratch((nf,), Real)
        offset = scratch((nf,), Real)
        for i in Fin[nf]:
            offset[i] = nodes[s] - e_gauss[i]
            d2[i] = height[i] * height[i] + (nodes[s] - e_gauss[i]) ** 2
        T = _directions(3, d2, offset, height, combine, lift)
        near, far, lam_m1, mu, P, Q = _line_functions(
            s, d2, e_line, miller, rho_forward, Qb)
        line = scratch((n, nf), Real)
        along, across = _cubic_moments(d2, near, far, lam_m1, mu, P, Q)
        for b in Fin[n]:
            for i in Fin[nf]:
                line[b, i] = (T[0, i] * 2.0 * P[b, i] * Q[b, i]
                              + T[1, i] * along[b, i] + T[2, i] * across[b, i])
        for g, b, i in faces.dom:
            faces[g, b, i] += wp[g, s] * line[b, i]


@kernel
def stress_faces(
    nodes: Arr[Fin[m], Real],
    wp: Arr[Fin[n], Fin[m], Real],
    miller: Arr[Fin[n + D], Fin[2], Real],
    height: Arr[Fin[nf], Real],
    e_gauss: Arr[Fin[nf], Real],
    e_line: Arr[Fin[nf], Real],
    combine: Arr[Fin[4], Fin[K + 1], Fin[K + 1], Real],
    lift: Arr[Fin[4], Fin[3], Real],
    faces: Arr[Fin[n], Fin[n], Fin[nf], Real],
    rho_forward: Real,
) -> None:
    """Add the moments of a combination of the four functions of the stresses.

    :arg combine: by function, powers of the cosine along the Gauss axis and
        of that along the normal: see :func:`_directions`.
    """
    Qb: Arr[Fin[m], Fin[n + D + 2], Fin[nf], Real]
    for s in nodes.dom:
        d2 = scratch((nf,), Real)
        offset = scratch((nf,), Real)
        for i in Fin[nf]:
            offset[i] = nodes[s] - e_gauss[i]
            d2[i] = height[i] * height[i] + (nodes[s] - e_gauss[i]) ** 2
        T = _directions(4, d2, offset, height, combine, lift)
        near, far, lam_m1, mu, P, Q = _line_functions(
            s, d2, e_line, miller, rho_forward, Qb)
        line = scratch((n, nf), Real)
        along, across = _cubic_moments(d2, near, far, lam_m1, mu, P, Q)
        # c[k] multiplies, in order, P S, P' S, P' Q, P'' Q and b (b + 1) P Q
        c = scratch((5, nf), Real)
        for i in Fin[nf]:
            lam = 1.0 + lam_m1[i]
            lam2 = lam * lam
            mu2 = mu[i] * mu[i]
            w = d2[i] / (lam_m1[i] * (lam_m1[i] + 2.0))
            sep = near[i] * far[i]
            ratio = d2[i] / sep
            scale = 2.0 / (3.0 * sep * sep)
            c[0, i] = scale * (
                T[3, i] * lam * w * (
                    (lam2 + 1.0) * w + 2.0 * (lam2 + mu2) * ratio)
                - T[2, i] * ratio * mu[i] * (3.0 * lam2 + mu2))
            c[1, i] = scale * (
                T[2, i] * (lam2 * w * w - mu2 * d2[i])
                + T[3, i] * 2.0 * w * d2[i] * lam * mu[i])
            c[2, i] = scale * (
                T[2, i] * ratio * lam * w * (lam2 + 3.0 * mu2)
                + T[3, i] * d2[i] * mu[i] * (
                    d2[i] + 2.0 * (lam2 + mu2) * ratio))
            c[3, i] = scale * T[3, i] * d2[i] * d2[i] * mu2
            c[4, i] = scale * d2[i] * (
                T[3, i] * w * lam2 - T[2, i] * 2.0 * lam * mu[i])
        # P'_b and P''_b at b + 1, and S_b = (1 - lambda^2) Q'_b by its
        # recurrence, whose terms are small next to the segment
        dP = scratch((n + 1, nf), Real)
        ddP = scratch((n + 1, nf), Real)
        Sr = scratch((n + 2, nf), Real)
        for i in Fin[nf]:
            lam2_m1 = lam_m1[i] * (lam_m1[i] + 2.0)
            Sr[0, i] = 1.0
            Sr[1, i] = 1.0 + lam_m1[i] - lam2_m1 * Q[0, i]
        for b in Fin[n]:
            for i in Fin[nf]:
                lam2_m1 = lam_m1[i] * (lam_m1[i] + 2.0)
                Sr[b + 2, i] = Sr[b, i] - (2 * b + 3) * lam2_m1 * Q[b + 1, i]
        for b in Fin[n - 1]:
            for i in Fin[nf]:
                dP[b + 2, i] = dP[b, i] + (2 * b + 1) * P[b, i]
        for b in Fin[n - 1]:
            for i in Fin[nf]:
                ddP[b + 2, i] = ddP[b, i] + (2 * b + 1) * dP[b + 1, i]
        S = scratch((n + 1, nf), Real)
        for i in Fin[nf]:
            S[0, i] = 1.0
        for b in Fin[n - 1]:
            for i in Fin[nf]:
                # away from it, from the neighbouring degrees
                S[b + 1, i] = where(
                    lam_m1[i] * (lam_m1[i] + 2.0) * n * n < 0.5, Sr[b + 1, i],
                    (b + 1) * (Q[b, i] - (1.0 + lam_m1[i]) * Q[b + 1, i]))
        for b in Fin[n]:
            for i in Fin[nf]:
                line[b, i] = (
                    T[0, i] * along[b, i] + T[1, i] * across[b, i]
                    + (c[0, i] * P[b, i] + c[1, i] * dP[b + 1, i]) * S[b, i]
                    + (c[2, i] * dP[b + 1, i] + c[3, i] * ddP[b + 1, i]
                       + b * (b + 1) * c[4, i] * P[b, i]) * Q[b, i])
        for g, b, i in faces.dom:
            faces[g, b, i] += wp[g, s] * line[b, i]


# }}}


# {{{ faces: recurrences


@kernel
def line_moments(
    miller: Arr[Fin[n + D], Fin[2], Real],
    dist2: Arr[Fin[m], Fin[nf], Real],
    along: Arr[Fin[m], Fin[nf], Real],
    distance: Arr[Fin[m], Fin[n], Fin[nf], Real],
    inverse: Arr[Fin[m], Fin[nf], Real],
    rho_forward: Real,
) -> None:
    """``int P_b r`` and ``int 1 / r`` along *m* segments, at squared distance."""
    Qb: Arr[Fin[m], Fin[n + D + 2], Fin[nf], Real]
    for s in Fin[m]:
        d2 = scratch((nf,), Real)
        eta = scratch((nf,), Real)
        for i in Fin[nf]:
            d2[i] = dist2[s, i]
            eta[i] = along[s, i]
        near, far, _lam_m1, _mu, P, Q = _line_functions(
            s, d2, eta, miller, rho_forward, Qb)
        moments = _distance_moments(
            d2, eta, near, far, Q, _offset_moments(d2, eta, P, Q))
        for b in Fin[n]:
            for i in Fin[nf]:
                distance[s, b, i] = moments[b, i]
        for i in Fin[nf]:
            inverse[s, i] = 2.0 * Q[0, i]


@kernel
def edge_functions(
    miller: Arr[Fin[n + D], Fin[2], Real],
    dist2: Arr[Fin[m], Fin[nf], Real],
    along: Arr[Fin[m], Fin[nf], Real],
    out: Arr[Fin[5], Fin[m], Fin[n], Fin[nf], Real],
    rho_forward: Real,
) -> None:
    """Moments along *m* segments of the functions a face's edges need.

    In order ``r``, ``1/r``, ``d_l / r``, ``d_l / r^3`` and ``delta^2 / r^3``,
    ``delta^2`` the entries of *dist2*, positive.
    """
    Qb: Arr[Fin[m], Fin[n + D + 2], Fin[nf], Real]
    for s in Fin[m]:
        d2 = scratch((nf,), Real)
        eta = scratch((nf,), Real)
        for i in Fin[nf]:
            d2[i] = dist2[s, i]
            eta[i] = along[s, i]
        near, far, lam_m1, mu, P, Q = _line_functions(
            s, d2, eta, miller, rho_forward, Qb)
        M = _offset_moments(d2, eta, P, Q)
        R = _distance_moments(d2, eta, near, far, Q, M)
        first, second = _cubic_moments(d2, near, far, lam_m1, mu, P, Q)
        for b in Fin[n]:
            for i in Fin[nf]:
                out[0, s, b, i] = R[b, i]
                out[1, s, b, i] = 2.0 * P[b, i] * Q[b, i]
                out[2, s, b, i] = M[b, i]
                out[3, s, b, i] = first[b, i]
                out[4, s, b, i] = second[b, i]


@kernel
def recurrence_faces(
    height: Arr[Fin[nf], Real],
    eta: Arr[Fin[2], Fin[nf], Real],
    edge: Arr[Fin[4], Fin[n + 1], Fin[nf], Real],
    edge0: Arr[Fin[4], Fin[nf], Real],
    inverse: Arr[Fin[n + 1], Fin[n + 1], Fin[nf], Real],
    distance: Arr[Fin[n + 1], Fin[n + 1], Fin[nf], Real],
) -> None:
    """``F = int P_a P_b / r`` and ``R = int P_a P_b r`` for ``a, b <= n``.

    Two coupled recurrences in the degrees ``(a, b)`` from the edges:
    multiplication by ``v - eta`` for ``F``, the in-face Euler identity for
    ``R``.  ``S0`` and ``S1`` are the moments of ``P'_a P_b r`` and ``P_a P'_b
    r``.  Work arrays are shifted, ``F[a, b]`` at ``[a + 1, b + 1]`` and
    ``S0[a, b]`` at ``[a + 2, b + 1]``.

    :arg edge: moments of ``r`` on the edges, those of the first axis at 1 and
        -1, then of the second.
    :arg edge0: ``int 1 / r`` on the same edges.
    """
    F = scratch((n + 2, n + 2, nf), Real)
    R = scratch((n + 2, n + 2, nf), Real)
    S0 = scratch((n + 3, n + 2, nf), Real)
    S1 = scratch((n + 2, n + 3, nf), Real)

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

    # the potential of a uniform square: distance times int 1 / r over its
    # edges, less |height| times the solid angle
    for i in Fin[nf]:
        F[1, 1, i] = (
            (1.0 - eta[0, i]) * edge0[0, i] + (1.0 + eta[0, i]) * edge0[1, i]
            + (1.0 - eta[1, i]) * edge0[2, i] + (1.0 + eta[1, i]) * edge0[3, i])
    for u in Fin[2]:
        for v in Fin[2]:
            for i in Fin[nf]:
                x = 1.0 - (1 - 2 * u) * eta[0, i]
                y = 1.0 - (1 - 2 * v) * eta[1, i]
                radius = sqrt(height[i] ** 2 + x * x + y * y)
                F[1, 1, i] -= abs(height[i]) * where(
                    height[i] != 0.0, arctan(x * y / (abs(height[i]) * radius)), 0.0)
    euler_step(0, 0)
    for b in Fin[n]:
        for i in Fin[nf]:
            F[1, b + 2, i] = (
                (2 * b + 1) * (
                    eta[1, i] * F[1, b + 1, i]
                    + edge[2, 0, i] - (1 - 2 * (b % 2)) * edge[3, 0, i]
                    - S1[1, b + 2, i])
                - b * F[1, b, i]) / (b + 1)
        euler_step(0, b + 1)
    for a in Fin[n]:
        for b in Fin[n + 1]:
            for i in Fin[nf]:
                F[a + 2, b + 1, i] = (
                    (2 * a + 1) * (
                        eta[0, i] * F[a + 1, b + 1, i]
                        + edge[0, b, i] - (1 - 2 * (a % 2)) * edge[1, b, i]
                        - S0[a + 2, b + 1, i])
                    - a * F[a, b + 1, i]) / (a + 1)
            euler_step(a + 1, b)
    for a, b, i in inverse.dom:
        inverse[a, b, i] = F[a + 1, b + 1, i]
        distance[a, b, i] = R[a + 1, b + 1, i]


@kernel
def times_offset(
    eta: Arr[Fin[nf], Real],
    moments: Arr[Fin[n + 1], Fin[n], Fin[nf], Real],
    out: Arr[Fin[n], Fin[n], Fin[nf], Real],
) -> None:
    """Moments of ``(v - eta) k`` from those of ``k``, ``v`` the first axis.

    ``(2 a + 1) v P_a = (a + 1) P_{a+1} + a P_{a-1}``.
    """
    below = scratch((n + 1, n, nf), Real)
    for a, b, i in out.dom:
        below[a + 1, b, i] = (a + 1) * moments[a, b, i]
    for a, b, i in out.dom:
        out[a, b, i] = (
            ((a + 1) * moments[a + 1, b, i] + below[a, b, i]) / (2 * a + 1)
            - eta[i] * moments[a, b, i])


@kernel
def by_parts(
    moments: Arr[Fin[n], Fin[n], Fin[nf], Real],
    plus: Arr[Fin[n], Fin[nf], Real],
    minus: Arr[Fin[n], Fin[nf], Real],
    out: Arr[Fin[n], Fin[n], Fin[nf], Real],
) -> None:
    """Moments of ``d_v k`` from those of ``k``, ``v`` the first axis.

    :arg plus: moments of ``k`` on the edge ``v = 1``.
    :arg minus: the same on ``v = -1``.
    """
    # moments of P'_a, at a + 1
    S = scratch((n + 1, n, nf), Real)
    for a in Fin[n - 1]:
        for b in Fin[n]:
            for i in Fin[nf]:
                S[a + 2, b, i] = S[a, b, i] + (2 * a + 1) * moments[a, b, i]
    for a, b, i in out.dom:
        out[a, b, i] = (
            plus[b, i] - (1 - 2 * (a % 2)) * minus[b, i] - S[a + 1, b, i])


@kernel
def solid_angle_faces(
    height: Arr[Fin[nf], Real],
    eta: Arr[Fin[2], Fin[nf], Real],
    first: Arr[Fin[n + 1], Fin[n + 1], Fin[nf], Real],
    second: Arr[Fin[n + 1], Fin[n + 1], Fin[nf], Real],
    out: Arr[Fin[n + 1], Fin[n + 1], Fin[nf], Real],
) -> None:
    """Moments of ``h / r^3``, ``h`` the height, for degrees up to *n*.

    The moment of 1 is the signed solid angle of the face; the others follow
    by the three-term recurrence in each axis.

    :arg first: moments of ``h d_0 / r^3``.
    :arg second: moments of ``h d_1 / r^3``.
    """
    W = scratch((n + 2, n + 2, nf), Real)
    for u in Fin[2]:
        for v in Fin[2]:
            for i in Fin[nf]:
                x = 1.0 - (1 - 2 * u) * eta[0, i]
                y = 1.0 - (1 - 2 * v) * eta[1, i]
                radius = sqrt(height[i] ** 2 + x * x + y * y)
                W[1, 1, i] += where(
                    height[i] != 0.0, arctan(x * y / (height[i] * radius)), 0.0)
    for b in Fin[n]:
        for i in Fin[nf]:
            W[1, b + 2, i] = (
                (2 * b + 1) * (eta[1, i] * W[1, b + 1, i] + second[0, b, i])
                - b * W[1, b, i]) / (b + 1)
    for a in Fin[n]:
        for b in Fin[n + 1]:
            for i in Fin[nf]:
                W[a + 2, b + 1, i] = (
                    (2 * a + 1) * (eta[0, i] * W[a + 1, b + 1, i] + first[a, b, i])
                    - a * W[a, b + 1, i]) / (a + 1)
    for a, b, i in out.dom:
        out[a, b, i] = W[a + 1, b + 1, i]


@kernel
def lowered_faces(
    eta: Arr[Fin[2], Fin[nf], Real],
    moments: Arr[Fin[n], Fin[n], Fin[nf], Real],
    edge: Arr[Fin[4], Fin[n], Fin[nf], Real],
    out: Arr[Fin[n], Fin[n], Fin[nf], Real],
    p: Real,
) -> None:
    """Moments of ``h^2 r^(p - 2)`` from those of ``r^p``.

    The in-face Euler identity, ``p h^2 r^(p - 2) = (2 + p) r^p`` less the
    divergence of ``r^p`` times the in-face offset.

    :arg edge: moments of ``r^p`` on the edges times the target's distance to
        the edge's line, inside positive: those of the first axis at 1 and -1,
        then of the second.
    """
    S0 = scratch((n + 1, n, nf), Real)
    S1 = scratch((n, n + 1, nf), Real)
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


# }}}


# {{{ rows


@kernel
def euler_volume_rows(
    xi: Arr[Fin[3], Fin[nt], Real],
    faces: Arr[Fin[3], Fin[2], Fin[n], Fin[n], Fin[nt], Real],
    basis: Arr[Fin[n], Fin[n], Real],
    rows: Arr[Fin[nt], Fin[n], Fin[n], Fin[n], Real],
    base: Real,
) -> None:
    """The box from its faces: the Euler identity, then the cardinal functions.

    For a kernel homogeneous of degree ``base - 3``,

        ``(base + a + b + c) J = flux - sum_k int (u_k - xi_k) d_k(P_a P_b P_c)``

    without its last term's part of top degree.  ``S0`` holds the moments of
    ``P'_a P_b P_c``.  ``J[a, b, c]`` is at ``[a + 1, b + 1, c + 1]``.

    :arg faces: moments of the faces ``u_k = 1`` and ``-1``, second axis.
    :arg basis: Legendre coefficients of the cardinal functions, by function.
    """
    J = scratch((n + 1, n + 1, n + 1, nt), Real)
    S0 = scratch((n + 2, n, n, nt), Real)
    S1 = scratch((n, n + 2, n, nt), Real)
    S2 = scratch((n, n, n + 2, nt), Real)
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

    U = scratch((n, n, n, nt), Real)
    V = scratch((n, n, n, nt), Real)
    W = scratch((n, n, n, nt), Real)
    for i in Fin[n]:
        for a in Fin[n]:
            for b in Fin[n]:
                for c in Fin[n]:
                    for t in Fin[nt]:
                        U[i, b, c, t] += basis[i, a] * J[a + 1, b + 1, c + 1, t]
    for i in Fin[n]:
        for j in Fin[n]:
            for b in Fin[n]:
                for c in Fin[n]:
                    for t in Fin[nt]:
                        V[i, j, c, t] += basis[j, b] * U[i, b, c, t]
    for i in Fin[n]:
        for j in Fin[n]:
            for k in Fin[n]:
                for c in Fin[n]:
                    for t in Fin[nt]:
                        W[i, j, k, t] += basis[k, c] * V[i, j, c, t]
    for t, i, j, k in rows.dom:
        rows[t, i, j, k] = W[i, j, k, t]


@kernel
def slab_rows(
    weights: Arr[Fin[n], Fin[m], Real],
    slices: Arr[Fin[m], Fin[nt], Fin[n], Fin[n], Real],
    basis: Arr[Fin[n], Fin[n], Real],
    rows: Arr[Fin[nt], Fin[n], Fin[n], Fin[n], Real],
) -> None:
    """The box from its Gauss slices, the slab's axis first in *rows*.

    :arg weights: Gauss weight times cardinal function, by function and node.
    """
    for t in Fin[nt]:
        U = scratch((n, n, n), Real)
        V = scratch((n, n, n), Real)
        for i in Fin[n]:
            for s in Fin[m]:
                for a in Fin[n]:
                    for b in Fin[n]:
                        U[i, a, b] += weights[i, s] * slices[s, t, a, b]
        for i in Fin[n]:
            for j in Fin[n]:
                for a in Fin[n]:
                    for b in Fin[n]:
                        V[i, j, b] += basis[j, a] * U[i, a, b]
        for i in Fin[n]:
            for j in Fin[n]:
                for b in Fin[n]:
                    for k in Fin[n]:
                        rows[t, i, j, k] += basis[k, b] * V[i, j, b]


# }}}


# {{{ 2D


@kernel
def planar_lines(
    height: Arr[Fin[nf], Real],
    eta: Arr[Fin[nf], Real],
    miller: Arr[Fin[n + 1 + D], Fin[2], Real],
    combine: Arr[Fin[9], Fin[nf], Real],
    out: Arr[Fin[n], Fin[nf], Real],
    rho_forward: Real,
) -> None:
    """Moments along ``[-1, 1]`` of a combination of nine functions, for ``b < n``.

    With ``l`` the offset along the line and ``h > 0`` the distance from it, in
    order ``log r``, ``l log r``, ``r^2 log r``, ``1``, ``l``, ``l / r^2``, ``h /
    r^2``, ``h^2 l / r^4`` and ``h^3 / r^4``.  The first follows from the
    Legendre function ``Q_b(z)`` at ``z = eta + i h``, the next two by parts,
    and the last four are its real and imaginary parts and those of ``h
    Q'_b(z)``.  For a target off the closed segment.

    :arg height: ``h >= 0``.
    :arg combine: the weight of each function, by line.
    """
    Qx: Arr[Fin[n + D + 3], Fin[nf], Real]
    Qy: Arr[Fin[n + D + 3], Fin[nf], Real]
    rho = scratch((nf,), Real)
    q0x = scratch((nf,), Real)
    q0y = scratch((nf,), Real)
    Fx = scratch((n + 3, nf), Real)
    Fy = scratch((n + 3, nf), Real)
    X = scratch((n + 3, nf), Real)
    Y = scratch((n + 3, nf), Real)
    for i in Fin[nf]:
        h2 = height[i] * height[i]
        beyond = abs(eta[i]) - 1.0
        # squared distances to the nearer and farther end
        near = h2 + beyond * beyond
        far = h2 + (beyond + 2.0) * (beyond + 2.0)
        # |z + 1| + |z - 1| = rho + 1 / rho
        half = 0.5 * (sqrt(near) + sqrt(far))
        rho[i] = half + sqrt(fmax(0.0, (half - 1.0) * (half + 1.0)))
        # Q_0 = log((z + 1) / (z - 1)) / 2
        q0x[i] = where(eta[i] < 0.0, -0.25, 0.25) * log1p(
            4.0 * abs(eta[i]) / near)
        q0y[i] = -0.5 * arctan2(
            2.0 * height[i], h2 + beyond * (beyond + 2.0))
    for i in Fin[nf]:
        Fx[0, i] = q0x[i]
        Fy[0, i] = q0y[i]
        Fx[1, i] = eta[i] * q0x[i] - height[i] * q0y[i] - 1.0
        Fy[1, i] = eta[i] * q0y[i] + height[i] * q0x[i]
        Qx[n + D + 1, i] = _SEED
        Qx[n + D + 2, i] = 0.0
        Qy[n + D + 1, i] = 0.0
        Qy[n + D + 2, i] = 0.0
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
    # Q_0 over the backward recurrence's value at degree 0
    sx = scratch((nf,), Real)
    sy = scratch((nf,), Real)
    for i in Fin[nf]:
        # scaled by the seed's size, so that no square overflows
        size = fmax(abs(Qx[0, i]), abs(Qy[0, i]))
        cx = Qx[0, i] / size
        cy = Qy[0, i] / size
        sx[i] = (q0x[i] * cx + q0y[i] * cy) / (cx * cx + cy * cy) / size
        sy[i] = (q0y[i] * cx - q0x[i] * cy) / (cx * cx + cy * cy) / size
    for b in Fin[n + 3]:
        for i in Fin[nf]:
            X[b, i] = where(rho[i] <= rho_forward, Fx[b, i],
                            sx[i] * Qx[b, i] - sy[i] * Qy[b, i])
            Y[b, i] = where(rho[i] <= rho_forward, Fy[b, i],
                            sx[i] * Qy[b, i] + sy[i] * Qx[b, i])
    # log r, l log r and r^2 log r
    G = scratch((n + 2, nf), Real)
    N = scratch((n + 1, nf), Real)
    R = scratch((n + 2, nf), Real)
    for i in Fin[nf]:
        h2 = height[i] * height[i]
        left = h2 + (1.0 + eta[i]) * (1.0 + eta[i])
        right = h2 + (1.0 - eta[i]) * (1.0 - eta[i])
        G[0, i] = 2.0 * X[1, i] + 0.5 * (log(left) + log(right))
        R[0, i] = (
            0.5 * ((1.0 - eta[i]) * right * log(right)
                   + (1.0 + eta[i]) * left * log(left))
            - (2.0 + 6.0 * eta[i] * eta[i]) / 3.0) / 3.0
    for b in Fin[n + 1]:
        for i in Fin[nf]:
            G[b + 1, i] = 2.0 * (X[b + 2, i] - X[b, i]) / (2 * b + 3)
    for i in Fin[nf]:
        R[0, i] += 2.0 * height[i] * height[i] * G[0, i] / 3.0
        N[0, i] = G[1, i] - eta[i] * G[0, i]
    for b in Fin[n]:
        for i in Fin[nf]:
            N[b + 1, i] = (
                ((b + 2) * G[b + 2, i] + (b + 1) * G[b, i]) / (2 * b + 3)
                - eta[i] * G[b + 1, i])
    for b in Fin[n - 1]:
        for i in Fin[nf]:
            # less the moments of l, which are -2 eta and 2/3 at degrees 0 and 1
            R[b + 1, i] = (
                2.0 * (N[b, i] - N[b + 2, i])
                + where(b == 0, -2.0 * eta[i], 0.0)
                + where(b == 1, 2.0 / 3.0, 0.0)) / (2 * b + 3)
    # h Q'_b(z) = b (z Q_b - Q_{b-1}) h / (z^2 - 1), and -h / (z^2 - 1) at b = 0
    ox = scratch((nf,), Real)
    oy = scratch((nf,), Real)
    Zx = scratch((n + 1, nf), Real)
    Zy = scratch((n + 1, nf), Real)
    for i in Fin[nf]:
        x = (eta[i] - 1.0) * (eta[i] + 1.0) - height[i] * height[i]
        y = 2.0 * eta[i] * height[i]
        ox[i] = height[i] * x / (x * x + y * y)
        oy[i] = -height[i] * y / (x * x + y * y)
    for i in Fin[nf]:
        Zx[0, i] = -ox[i]
        Zy[0, i] = -oy[i]
    for b in Fin[n]:
        for i in Fin[nf]:
            x = eta[i] * X[b + 1, i] - height[i] * Y[b + 1, i] - X[b, i]
            y = eta[i] * Y[b + 1, i] + height[i] * X[b + 1, i] - Y[b, i]
            Zx[b + 1, i] = (b + 1) * (x * ox[i] - y * oy[i])
            Zy[b + 1, i] = (b + 1) * (x * oy[i] + y * ox[i])
    for b in Fin[n]:
        for i in Fin[nf]:
            out[b, i] = (
                combine[0, i] * G[b, i] + combine[1, i] * N[b, i]
                + combine[2, i] * R[b, i]
                + combine[3, i] * where(b == 0, 2.0, 0.0)
                + combine[4, i] * (where(b == 0, -2.0 * eta[i], 0.0)
                                   + where(b == 1, 2.0 / 3.0, 0.0))
                - 2.0 * (combine[5, i] * X[b, i] + combine[6, i] * Y[b, i])
                - combine[7, i] * Zy[b, i]
                + combine[8, i] * (Zx[b, i] - Y[b, i]))


@kernel
def euler_area_rows(
    xi: Arr[Fin[2], Fin[nt], Real],
    edges: Arr[Fin[2], Fin[2], Fin[n], Fin[nt], Real],
    source: Arr[Fin[n], Fin[n], Fin[nt], Real],
    basis: Arr[Fin[n], Fin[n], Real],
    rows: Arr[Fin[nt], Fin[n], Fin[n], Real],
    base: Real,
) -> None:
    """The square from its edges: :func:`euler_volume_rows` in 2D.

    :arg edges: moments of the edges ``u_k = 1`` and ``-1``, second axis.
    :arg source: the moments of what the kernel's logarithm multiplies.
    """
    J = scratch((n + 1, n + 1, nt), Real)
    S0 = scratch((n + 2, n, nt), Real)
    S1 = scratch((n, n + 2, nt), Real)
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
    U = scratch((n, n, nt), Real)
    V = scratch((n, n, nt), Real)
    for i in Fin[n]:
        for a in Fin[n]:
            for b in Fin[n]:
                for t in Fin[nt]:
                    U[i, b, t] += basis[i, a] * J[a + 1, b + 1, t]
    for i in Fin[n]:
        for j in Fin[n]:
            for b in Fin[n]:
                for t in Fin[nt]:
                    V[i, j, t] += basis[j, b] * U[i, b, t]
    for t, i, j in rows.dom:
        rows[t, i, j] = V[i, j, t]


@kernel
def strip_rows(
    weights: Arr[Fin[n], Fin[m], Real],
    lines: Arr[Fin[n], Fin[m], Fin[nt], Real],
    basis: Arr[Fin[n], Fin[n], Real],
    rows: Arr[Fin[nt], Fin[n], Fin[n], Real],
) -> None:
    """The square from its Gauss lines, the strip's axis first in *rows*.

    :arg weights: Gauss weight times cardinal function, by function and node.
    """
    U = scratch((n, n, nt), Real)
    V = scratch((n, n, nt), Real)
    for i in Fin[n]:
        for b in Fin[n]:
            for s in Fin[m]:
                for t in Fin[nt]:
                    U[i, b, t] += weights[i, s] * lines[b, s, t]
    for i in Fin[n]:
        for j in Fin[n]:
            for b in Fin[n]:
                for t in Fin[nt]:
                    V[i, j, t] += basis[j, b] * U[i, b, t]
    for t, i, j in rows.dom:
        rows[t, i, j] = V[i, j, t]


# }}}
