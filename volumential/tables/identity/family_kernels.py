# SPDX-License-Identifier: MIT
r"""Loopty kernels of the kernel-family table builder (3D).

The numeric part of :mod:`volumential.tables.identity.family`, one textbook
kernel per step of the derivation.  A member of the family enters only through
arguments, so every member and every order runs the same compiled code.

Three kernels take a face by Gauss quadrature in one in-face axis and closed
forms along the other: :func:`inverse_distance_faces` (``1/r``),
:func:`distance_faces` (``r``) and :func:`directional_faces` (any combination
of ``1/r`` and ``d_j d_k / r^3``).  :func:`recurrence_faces` gives the faces of
``1/r`` and ``r`` next to the target from their edges, :func:`euler_volume_rows`
the box from its faces, and :func:`slab_rows` the box from a stack of slices.

A recurrence that starts from zeros below degree 0 is written on arrays
shifted by the number of terms it looks back, ``S[a + 2] = S[a] + ...``, so
that no statement needs a guard.
"""

from __future__ import annotations

from typing import Any

from loopty import Arr, Fin, Real, dims, kernel, scratch
from loopty.math import arctan, fmax, log1p, sqrt, where


__all__ = [
    "directional_faces",
    "distance_faces",
    "euler_volume_rows",
    "inverse_distance_faces",
    "line_moments",
    "recurrence_faces",
    "slab_rows",
]

n, m, nf, nt, D = dims("n m nf nt D")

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


def _distance_moments(
    d2: Any, eta: Any, near: Any, far: Any, P: Any, Q: Any
) -> Any:
    """``int P_b r`` along a line for ``b < n``, from the moments of ``1/r``.

    By parts, ``(2 b + 1) int P_b r = M[b - 1] - M[b + 1]`` with ``M`` the
    moments of ``(v - eta) / r``, which is ``sign(v - eta)`` on the segment.
    """
    M = scratch((n + 2, nf), Real)
    out = scratch((n + 1, nf), Real)
    for i in Fin[nf]:
        off = (d2[i] > 0.0) | (abs(eta[i]) > 1.0)
        M[0, i] = 2.0 * where(off, P[1, i] * Q[1, i] - eta[i] * Q[0, i], -eta[i])
        out[0, i] = 0.5 * (
            (1.0 - abs(eta[i])) * near[i] + (1.0 + abs(eta[i])) * far[i]
        ) + d2[i] * Q[0, i]
    for b in Fin[n]:
        for i in Fin[nf]:
            off = (d2[i] > 0.0) | (abs(eta[i]) > 1.0)
            M[b + 1, i] = 2.0 * where(
                off,
                ((b + 2) * P[b + 2, i] * Q[b + 2, i] + (b + 1) * P[b, i] * Q[b, i])
                / (2 * b + 3) - eta[i] * P[b + 1, i] * Q[b + 1, i],
                (P[b, i] - P[b + 2, i]) / (2 * b + 3))
    for b in Fin[n - 1]:
        for i in Fin[nf]:
            out[b + 1, i] = (M[b, i] - M[b + 2, i]) / (2 * b + 3)
    return out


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
        line = _distance_moments(d2, e_line, near, far, P, Q)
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
    combine: Arr[Fin[3], Fin[3], Fin[3], Real],
    faces: Arr[Fin[n], Fin[n], Fin[nf], Real],
    rho_forward: Real,
) -> None:
    """Add the moments of a combination of ``1/r`` and ``d_j d_k / r^3``.

    On a line at distance ``delta`` from the target, with ``d_l`` the offset
    along it, the member is ``sum_p T_p K_p`` over the primitives ``K = (1/r,
    delta d_l / r^3, delta^2 / r^3)``, each ``T_p`` the quadratic form
    ``combine[p]`` of ``(1, offset / delta, height / delta)``.
    """
    Qb: Arr[Fin[m], Fin[n + D + 2], Fin[nf], Real]
    for s in nodes.dom:
        d2 = scratch((nf,), Real)
        cosines = scratch((3, nf), Real)
        T = scratch((3, nf), Real)
        for i in Fin[nf]:
            d2[i] = height[i] * height[i] + (nodes[s] - e_gauss[i]) ** 2
        for i in Fin[nf]:
            cosines[0, i] = 1.0
            cosines[1, i] = where(
                d2[i] > 0.0, (nodes[s] - e_gauss[i]) / sqrt(d2[i]), 0.0)
            cosines[2, i] = where(d2[i] > 0.0, height[i] / sqrt(d2[i]), 0.0)
        for p, j, k in combine.dom:
            for i in Fin[nf]:
                T[p, i] += combine[p, j, k] * cosines[j, i] * cosines[k, i]
        near, far, lam_m1, mu, P, Q = _line_functions(
            s, d2, e_line, miller, rho_forward, Qb)
        c = scratch((nf,), Real)
        lam2_m1 = scratch((nf,), Real)
        one_mu2 = scratch((nf,), Real)
        for i in Fin[nf]:
            # both primitives with r^-3 carry 2 / (r_+ r_-) and one of delta
            c[i] = 2.0 / (near[i] * far[i])
            lam2_m1[i] = lam_m1[i] * (lam_m1[i] + 2.0)
        for i in Fin[nf]:
            one_mu2[i] = d2[i] / lam2_m1[i]
        line = scratch((n + 1, nf), Real)
        for i in Fin[nf]:
            line[0, i] = (
                T[0, i] * 2.0 * Q[0, i]
                - T[1, i] * sqrt(d2[i]) * c[i] * mu[i]
                + T[2, i] * c[i] * (1.0 + lam_m1[i]) * one_mu2[i])
        for b in Fin[n]:
            for i in Fin[nf]:
                lam = 1.0 + lam_m1[i]
                line[b + 1, i] = (
                    T[0, i] * 2.0 * P[b + 1, i] * Q[b + 1, i]
                    + (b + 1) * c[i] * (
                        T[1, i] * sqrt(d2[i]) * (
                            lam * P[b, i] * Q[b + 1, i]
                            - mu[i] * P[b + 1, i] * Q[b, i])
                        + T[2, i] * (
                            lam * one_mu2[i] * P[b + 1, i]
                            * (Q[b, i] - lam * Q[b + 1, i])
                            + mu[i] * lam2_m1[i]
                            * (P[b, i] - mu[i] * P[b + 1, i]) * Q[b + 1, i])))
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
        moments = _distance_moments(d2, eta, near, far, P, Q)
        for b in Fin[n]:
            for i in Fin[nf]:
                distance[s, b, i] = moments[b, i]
        for i in Fin[nf]:
            inverse[s, i] = 2.0 * Q[0, i]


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
