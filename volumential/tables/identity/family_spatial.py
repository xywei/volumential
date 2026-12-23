# SPDX-License-Identifier: MIT
r"""Faces and rows of the 3D members of a kernel family.

A face is integrated in one of two ways.  :func:`gauss_faces` uses Gauss
quadrature in one in-face axis and closed forms along the other; the kernel's
description says which closed forms
(:func:`~volumential.tables.identity.family_terms.line_combination`).

:func:`near_faces` is for the faces next to the target.  It writes a kernel
as a sum of ``T(i, j, k, p)``, the moments of ``d_0^i d_1^j h^k r^p`` on a face
at the height ``h``, and lowers each to moments that have a recurrence:

* ``i > 0`` and ``p < -1``: by parts.  The derivative of ``d_0^(i-1) r^(p+2)``
  along the first axis is ``(i - 1) d_0^(i-2) r^(p+2) + (p + 2) d_0^i r^p``, so ::

      (p + 2) T(i, j, k, p) = B - (i - 1) T(i - 2, j, k, p + 2)

  with ``B`` the moments of the derivative of ``d_0^(i-1) d_1^j h^k r^(p+2)``;
* ``j > 0``: the same with the axes exchanged;
* ``T(0, 0, k, -3)``: the solid angle's recurrence;
* ``T(0, 0, k, -5)``: the Euler identity in the face, from ``T(0, 0, k - 2, -3)``;
* ``r``, ``1/r`` and ``d_0 / r``: the coupled recurrences for ``r`` and ``1/r``.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Iterator
from functools import lru_cache
from typing import Any

import numpy as np

from volumential.tables.identity import routes
from volumential.tables.identity.family_compiled import (
    compiled,
    line_arguments,
    weighted_legendre,
)
from volumential.tables.identity.family_terms import (
    Kernel,
    line_combination,
    line_terms,
)
from volumential.tables.identity.legendre import accurate_gauss_rule


__all__ = [
    "center_potential",
    "euler_rows",
    "evaluate_rows",
    "gauss_faces",
    "near_faces",
]

#: Faces per call of a kernel: its work arrays then fit a 256 KiB cache.
_FACES_PER_CALL = 64
#: Faces held at once.
_FACES_PER_CHUNK = 3000
#: Kernel values of the tensor route held at once.
_POINTS_PER_CHUNK = 500_000

#: The face kernels for a combination of line functions, and those functions,
#: by increasing work.
_FACE_KERNELS = {
    "offset_faces": ((0, -1), (1, -1)),
    "directional_faces": ((0, -1), (1, -3), (0, -3)),
    "stress_faces": ((1, -3), (0, -3), (1, -5), (0, -5)),
}
#: The functions of the kernel ``edge_functions``, in its order.
_EDGE_FUNCTIONS = ((0, 1), (0, -1), (1, -1), (1, -3), (0, -3))


# {{{ faces by Gauss quadrature


@lru_cache(maxsize=1024)
def _face_kernel(
    kernel: Kernel, normal: int, gauss_axis: int
) -> tuple[str, float, dict[str, Any]]:
    """The face kernel for a member, a factor of its result, and arguments.

    :raises NotImplementedError: for a member no face kernel has.
    """
    (key, coefficient), *more = kernel.terms
    if not more and key == ((0, 0, 0), -1, 0):
        return "inverse_distance_faces", coefficient, {}
    if not more and key == ((0, 0, 0), 1, 0):
        return "distance_faces", coefficient, {}
    in_face = [axis for axis in range(3) if axis != normal]
    line = in_face[1 - gauss_axis]
    needed = {(eps, p) for eps, p, _m in line_terms(kernel, line)}
    for name, functions in _FACE_KERNELS.items():
        if needed <= set(functions):
            combine, lift = line_combination(
                kernel, line, (in_face[gauss_axis], normal), functions)
            return name, 1.0, {
                "combine": combine, "lift": lift, "K": combine.shape[1] - 1}
    raise NotImplementedError(
        "no face kernel for the line functions l^eps r^p, (eps, p) in "
        f"{sorted(needed)}")


def gauss_faces(
    kernel: Kernel, normal: int, gauss_axis: int, height: np.ndarray,
    eta0: np.ndarray, eta1: np.ndarray, n: int, n_nodes: int,
) -> np.ndarray:
    """Face moments ``(N, n, n)``: Gauss in *gauss_axis*, closed form across."""
    e_gauss, e_line = (eta0, eta1) if gauss_axis == 0 else (eta1, eta0)
    nodes, wp = weighted_legendre(n, n_nodes)
    name, scale, own = _face_kernel(kernel, normal, gauss_axis)
    args = {"nodes": nodes, "wp": wp, **line_arguments(n, _FACES_PER_CALL), **own}
    out = np.empty((height.size, n, n))
    for start in range(0, height.size, _FACES_PER_CALL):
        part = slice(start, start + _FACES_PER_CALL)
        faces = np.zeros((n, n, height[part].size))
        compiled(name)(
            **args, height=height[part], e_gauss=e_gauss[part],
            e_line=e_line[part], faces=faces)
        out[part] = scale * (
            faces.transpose(2, 0, 1) if gauss_axis == 0 else faces.T)
    return out


# }}}


# {{{ faces next to the target


class _NearFaces:
    """The moments ``T(i, j, k, p)`` of one batch of faces, each made once.

    Arrays have the shape ``(n, n, N)``, or ``(n + 1, n + 1, N)`` for the
    potentials from which ``d_0 / r`` comes.
    """

    def __init__(self, height: np.ndarray, eta: np.ndarray, n: int) -> None:
        self.height = height
        self.eta = eta
        self.n = n
        self.made: dict[tuple[int, int, int, int], np.ndarray] = {}
        self.radial: dict[tuple[int, int], np.ndarray] = {}
        # the edges at 1 and -1 of the first axis, then of the second: the
        # target's distance to the edge's line in the face, and the offsets
        # across the edge
        self.inside = np.stack([1 - eta[0], 1 + eta[0], 1 - eta[1], 1 + eta[1]])
        self.offset = np.stack([1 - eta[0], -1 - eta[0], 1 - eta[1], -1 - eta[1]])
        self.delta2 = height * height + self.offset**2
        self._on_edges: np.ndarray | None = None

    @property
    def on_edges(self) -> np.ndarray:
        """Moments of :data:`_EDGE_FUNCTIONS`, by function, edge and degree."""
        if self._on_edges is None:
            out = np.empty((5, 4, self.n, self.height.size))
            compiled("edge_functions")(
                **line_arguments(self.n, self.height.size), dist2=self.delta2,
                along=self.eta[[1, 1, 0, 0]], out=out)
            self._on_edges = out
        return self._on_edges

    def edge(self, side: int, powers: tuple[int, int, int], p: int) -> np.ndarray:
        """Moments ``(n, N)`` of ``d_0^i d_1^j h^k r^p`` on the edge *side*."""
        fixed = side // 2
        combine, lift = line_combination(
            Kernel((((powers, p, 0), 1.0),)), 1 - fixed, (fixed, 2),
            _EDGE_FUNCTIONS)
        delta = np.sqrt(self.delta2[side])
        cosines = (self.offset[side] / delta, self.height / delta)
        out = np.zeros((self.n, self.height.size))
        for f, a, b in np.argwhere(combine):
            out += (combine[f, a, b] * cosines[0]**a * cosines[1]**b
                    * delta ** (np.argmax(lift[f]) - 1.0)) * self.on_edges[f, side]
        return out

    def _radial(self, p: int, n: int) -> np.ndarray:
        """Moments of ``1/r`` or ``r`` for degrees below *n*."""
        if (p, n) not in self.radial:
            args = line_arguments(n, self.height.size)
            edge = np.empty((4, n, self.height.size))
            edge0 = np.empty((4, self.height.size))
            compiled("line_moments")(
                **args, dist2=self.delta2, along=self.eta[[1, 1, 0, 0]],
                distance=edge, inverse=edge0)
            for q in (-1, 1):
                self.radial[q, n] = np.empty((n, n, self.height.size))
            compiled("recurrence_faces")(
                n=n - 1, height=self.height, eta=self.eta, edge=edge,
                edge0=edge0, inverse=self.radial[-1, n],
                distance=self.radial[1, n])
        return self.radial[p, n]

    def moments(self, powers: tuple[int, int, int], p: int) -> np.ndarray:
        """``T(i, j, k, p)`` for ``powers = (i, j, k)``."""
        key = (*powers, p)
        if key not in self.made:
            self.made[key] = self._make(powers, p)
        return self.made[key]

    def _make(self, powers: tuple[int, int, int], p: int) -> np.ndarray:
        i, j, k = powers
        n, nf = self.n, self.height.size
        out = np.empty((n, n, nf))
        if k and p >= -1:
            return self.height**k * self.moments((i, j, 0), p)
        if i == j == 0 and p in (-1, 1):
            return self._radial(p, n)
        if i + j == 1 and p == -1:
            above = self._radial(-1, n + 1)
            if j:
                above = above.swapaxes(0, 1)
            compiled("times_offset")(
                eta=self.eta[j], moments=self._c(above[:, :n]), out=out)
            return out.swapaxes(0, 1) if j else out
        if i + j and p <= -3:
            return self._by_parts(powers, p, 0 if i else 1)
        if p == -3 and k:
            compiled("solid_angle_faces")(
                n=n - 1, height=self.height, eta=self.eta,
                first=self._c(self.moments((1, 0, 1), -3)),
                second=self._c(self.moments((0, 1, 1), -3)), out=out)
            return self.height ** (k - 1) * out
        if p < -3 and k > 2:
            # h^2 r^p from r^(p + 2)
            edge = np.stack([
                self.inside[side] * self.edge(side, (0, 0, k - 2), p + 2)
                for side in range(4)])
            compiled("lowered_faces")(
                eta=self.eta, moments=self._c(self.moments((0, 0, k - 2), p + 2)),
                edge=edge, out=out, p=float(p + 2))
            return out
        raise NotImplementedError(f"no recurrence for d^{powers} r^{p} on a face")

    @staticmethod
    def _c(values: np.ndarray) -> np.ndarray:
        return np.ascontiguousarray(values)

    def _by_parts(
        self, powers: tuple[int, int, int], p: int, axis: int
    ) -> np.ndarray:
        """``T`` from moments of ``r^(p + 2)``, by parts along *axis*."""
        lower = tuple(b - (a == axis) for a, b in enumerate(powers))
        lower = (lower[0], lower[1], lower[2])
        moments = self.moments(lower, p + 2)
        if axis:
            moments = moments.swapaxes(0, 1)
        out = np.empty((self.n, self.n, self.height.size))
        compiled("by_parts")(
            moments=self._c(moments), plus=self.edge(2 * axis, lower, p + 2),
            minus=self.edge(2 * axis + 1, lower, p + 2), out=out)
        if axis:
            out = out.swapaxes(0, 1)
        if lower[axis]:
            twice = tuple(b - 2 * (a == axis) for a, b in enumerate(powers))
            out = out - lower[axis] * self.moments(
                (twice[0], twice[1], twice[2]), p + 2)
        return out / (p + 2)


def near_faces(
    kernel: Kernel, normal: int, height: np.ndarray, eta0: np.ndarray,
    eta1: np.ndarray, n: int,
) -> np.ndarray:
    """Face moments ``(N, n, n)`` by the recurrences."""
    local = [*(axis for axis in range(3) if axis != normal), normal]
    out = np.empty((height.size, n, n))
    for start in range(0, height.size, _FACES_PER_CALL):
        part = slice(start, start + _FACES_PER_CALL)
        faces = _NearFaces(height[part], np.stack([eta0[part], eta1[part]]), n)
        total = np.zeros((n, n, faces.height.size))
        for (beta, p, _m), c in kernel.terms:
            total += c * faces.moments(
                (beta[local[0]], beta[local[1]], beta[local[2]]), p)
        out[part] = total.transpose(2, 0, 1)
    return out


# }}}


# {{{ rows


@lru_cache(maxsize=256)
def center_potential(kernel: Kernel) -> float:
    """The integral over the reference box at its centre, from its faces."""
    sides, center = np.array([1.0, -1.0]), np.zeros(2)
    faces = [gauss_faces(kernel, normal, 0, sides, center, center, 1, 64)
             for normal in range(3)]
    return float(np.sum(faces)) / (3 + kernel.degree)


def euler_rows(
    kernel: Kernel, xi: np.ndarray, faces: np.ndarray, basis: np.ndarray
) -> np.ndarray:
    """Rows ``(T, n, n, n)`` in *basis* from the moments ``(3, 2, n, n, T)``."""
    n = basis.shape[0]
    rows = np.empty((xi.shape[0], n, n, n))
    per_call = max(4, 32768 // n**3)
    for start in range(0, xi.shape[0], per_call):
        part = slice(start, start + per_call)
        compiled("euler_volume_rows")(
            xi=np.ascontiguousarray(xi[part].T),
            faces=np.ascontiguousarray(faces[..., part]), basis=basis,
            rows=rows[part], base=float(3 + kernel.degree))
    return rows


def _batches(nodes: np.ndarray) -> Iterator[slice]:
    """Faces to compute together, with the node count of the last one.

    :arg nodes: the counts the faces need, ascending.
    :returns: runs of equal counts, those of few faces joined with the next
        ones as long as no face gets more than a quarter and eight nodes extra.
    """
    start = 0
    while start < nodes.size:
        stop = np.searchsorted(nodes, nodes[start], side="right")
        limit = np.searchsorted(nodes, 1.25 * nodes[start] + 8, side="right")
        stop = max(stop, min(limit, start + _FACES_PER_CALL))
        yield slice(start, int(stop))
        start = int(stop)


def _solve_faces(
    kernel: Kernel, normal: int, h: np.ndarray, e0: np.ndarray, e1: np.ndarray,
    stable: np.ndarray, setup: routes.RouteSetup, counters: Any,
) -> np.ndarray:
    """Moments ``(N, n, n)`` of faces, each by the method the planner chose.

    :arg stable: where the recurrences may be used.
    """
    n = setup.q_order
    axis, nodes = routes._semianalytic_choice(
        h, e0, e1, n, setup.quadrature_tolerance)
    recurrence = routes._recurrence_faces(stable, nodes, setup)
    out = np.empty((h.size, n, n))
    near = np.flatnonzero(recurrence)
    if near.size:
        out[near] = near_faces(kernel, normal, h[near], e0[near], e1[near], n)
    counters.faces_recurrence += int(near.size)
    rest = np.flatnonzero(~recurrence)
    if rest.size:
        if not np.all(nodes[rest] <= setup.face_limit()):
            raise routes.IdentityRouteError(
                f"a face needs more than {setup.face_limit()} Gauss nodes")
        counters.faces_semianalytic += int(rest.size)
        counters.max_face_nodes = max(counters.max_face_nodes,
                                      int(nodes[rest].max()))
        for gauss_axis in (0, 1):
            faces = rest[axis[rest] == gauss_axis]
            faces = faces[np.argsort(nodes[faces], kind="stable")]
            for batch in _batches(nodes[faces]):
                sel = faces[batch]
                out[sel] = gauss_faces(
                    kernel, normal, gauss_axis, h[sel], e0[sel], e1[sel], n,
                    int(nodes[sel[-1]]))
    return out


def _rows_identity(
    kernel: Kernel, xi: np.ndarray, setup: routes.RouteSetup, counters: Any
) -> np.ndarray:
    """Rows ``(T, n, n, n)`` by the Euler identity from the box's six faces."""
    n, count = setup.q_order, xi.shape[0]
    faces = np.zeros((3, 2, n, n, count))
    for normal in range(3):
        a, b = (axis for axis in range(3) if axis != normal)
        h = np.concatenate([1.0 - xi[:, normal], -1.0 - xi[:, normal]])
        both = np.concatenate([xi, xi])
        # a face whose plane holds the target has weight zero
        live = np.flatnonzero(h != 0.0)
        counters.faces_skipped += int(h.size - live.size)
        if not live.size:
            continue
        x = both[live]
        stable = routes._identity_face_growth(
            x, n, normal, h[live], x[:, a], x[:, b]) <= setup.threshold
        values = np.zeros((2 * count, n, n))
        values[live] = _solve_faces(kernel, normal, h[live], x[:, a], x[:, b],
                                    stable, setup, counters)
        faces[normal] = values.reshape(2, count, n, n).transpose(0, 2, 3, 1)
    return euler_rows(kernel, xi, faces, setup.change_of_basis)


def _rows_slab(
    kernel: Kernel, xi: np.ndarray, normal: int, m: int,
    setup: routes.RouteSetup, counters: Any,
) -> np.ndarray:
    """Rows ``(T, n, n, n)`` from *m* Gauss slices across the axis *normal*."""
    n, count = setup.q_order, xi.shape[0]
    h, e0, e1 = routes._slab_slices(xi, normal, m)
    stable = routes._slab_face_growth(h, e0, e1, n) <= setup.threshold
    slices = _solve_faces(kernel, normal, h, e0, e1, stable, setup, counters)
    counters.max_row_nodes = max(counters.max_row_nodes, m)
    rows = np.zeros((count, n, n, n))
    compiled("slab_rows")(
        weights=routes._cardinal_weights(setup, m, accurate_gauss_rule),
        slices=slices.reshape(m, count, n, n), basis=setup.change_of_basis,
        rows=rows)
    return np.moveaxis(rows, 1, 1 + normal)


def evaluate_rows(
    channel: Any, xi: np.ndarray, setup: routes.RouteSetup,
    plan: routes.RoutePlan,
    on_rows: Callable[[np.ndarray, np.ndarray], None],
) -> dict[str, float | int]:
    """Evaluate the rows of *xi* by their planned routes, in chunks.

    :arg channel: a :class:`~volumential.tables.identity.family.FamilyChannel`.
    """
    counters = routes._Counters()
    kernel: Kernel = channel.member
    nodes = plan.node_counts
    for route in range(len(routes.ROUTE_NAMES)):
        rows = np.flatnonzero(plan.route == route)
        # rows of one route with the same node counts go together
        used = {0: [], 4: [0, 1, 2]}.get(route, [route - 1])
        keys = np.zeros((rows.size, 3), dtype=np.int64)
        keys[:, used] = nodes[rows][:, used]
        for key in np.unique(keys, axis=0):
            sel = rows[np.all(keys == key, axis=1)]
            counts = (int(key[0]), int(key[1]), int(key[2]))
            m = counts[route - 1] if 1 <= route <= 3 else 0
            per_chunk = max(1, {
                0: _FACES_PER_CHUNK // 12,
                4: _POINTS_PER_CHUNK // max(1, math.prod(counts)),
            }.get(route, _FACES_PER_CHUNK // max(1, m)))
            for start in range(0, sel.size, per_chunk):
                ii = sel[start:start + per_chunk]
                if route == 0:
                    values = _rows_identity(kernel, xi[ii], setup, counters)
                elif route == 4:
                    values = np.moveaxis(routes._rows_tensor(
                        xi[ii], counts, setup, channel, counters,
                        accurate_gauss_rule), 3, 0)
                else:
                    values = _rows_slab(kernel, xi[ii], route - 1, m, setup,
                                        counters)
                on_rows(ii, values.reshape(ii.size, -1))
    return routes._build_eval_stats(plan.route, counters)


# }}}
