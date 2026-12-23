# SPDX-License-Identifier: MIT
r"""Near-field tables of a kernel family, from one description of the kernel.

A member is a homogeneous kernel written as data, a combination of monomials in
the offset ``d = u - xi`` (source minus target) times powers of its length,

.. math:: k(d) = \sum_t c_t\, d^{\beta_t}\, r^{p_t},

made from :func:`power` by differentiation, sums and multiples::

    laplace = power(-1) / (4 * pi)
    biharmonic_dxy = -power(1).diff(0).diff(1) / (8 * pi)

Everything the table builder needs follows from that data:

* the volume recurrence of the Euler identity, whose only trace of the kernel
  is its degree of homogeneity;
* the moments along a line, from the three primitives ``1/r``, ``delta d_l /
  r^3`` and ``delta^2 / r^3`` (``d_l`` the offset along the line, ``delta`` the
  distance from it), whose coefficients :func:`line_combination` reads off the
  terms;
* the faces next to the target, from the coupled recurrences for ``1/r`` and
  ``r``;
* the kernel's own values, for targets far from the box.

The numbers are computed by the Loopty kernels of
:mod:`volumential.tables.identity.family_kernels`, compiled once for all
members and orders.  The choice of a route per row, and the symmetry and layout
of the stored table, are those of :mod:`volumential.tables.identity.routes` and
:mod:`volumential.tables.identity.layout`.

This is a pilot in 3D, not used by default: it covers ``1/r``, ``r``, and every
combination of ``1/r`` and ``d_j d_k / r^3``, which holds the second
derivatives of ``r`` and the kernels of Stokes flow and elasticity.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from functools import cache, lru_cache
from typing import TYPE_CHECKING, Any

import numpy as np

from volumential.tables.identity import family_kernels, routes
from volumential.tables.identity.layout import (
    _PhysicalTerms,
    _RowIndex,
)
from volumential.tables.identity.legendre import gauss_rule, legendre_values
from volumential.tables.identity.region import AxisAlignedBox
from volumential.tables.identity.second_derivatives import _FaceHessian


if TYPE_CHECKING:
    from loopty import Schedule


__all__ = [
    "FamilyChannel",
    "Kernel",
    "build_family_table",
    "combination",
    "family_member",
    "family_rows",
    "line_combination",
    "power",
]

#: The backward recurrence for ``Q_b(lambda)`` is used where the forward one
#: would amplify rounding errors by more than this.
_FORWARD_GROWTH = 1e3
#: Relative truncation error of the backward recurrence.
_BACKWARD_ERROR = 1e-18
#: Faces per call of a kernel: its work arrays then fit a 256 KiB cache.
_FACES_PER_CALL = 64
#: Faces held at once.
_FACES_PER_CHUNK = 3000
#: Kernel values of the tensor route held at once.
_POINTS_PER_CHUNK = 500_000


# {{{ the family


@dataclass(frozen=True)
class Kernel:
    """A homogeneous kernel ``sum c d^beta r^p`` of the offset ``d`` in 3D.

    :attr terms: pairs of ``(beta, p)`` and the coefficient ``c``, sorted.
    """

    terms: tuple[tuple[tuple[tuple[int, int, int], int], float], ...]

    @classmethod
    def _collect(cls, terms: Sequence[tuple[Any, float]]) -> Kernel:
        total: dict[Any, float] = {}
        for key, c in terms:
            total[key] = total.get(key, 0.0) + c
        kernel = cls(tuple(sorted((k, c) for k, c in total.items() if c != 0.0)))
        if len({sum(beta) + p for (beta, p), _ in kernel.terms}) > 1:
            raise ValueError("the terms of a kernel must have one degree")
        return kernel

    def diff(self, axis: int) -> Kernel:
        """The derivative along *axis* of the target's coordinates."""
        out: list[tuple[Any, float]] = []
        for (beta, p), c in self.terms:
            up, down = list(beta), list(beta)
            up[axis] += 1
            down[axis] -= 1
            # d/d xi = -d/d d of d^beta r^p
            out.append(((tuple(up), p - 2), -c * p))
            if beta[axis]:
                out.append(((tuple(down), p), -c * beta[axis]))
        return self._collect(out)

    def __add__(self, other: Kernel) -> Kernel:
        return self._collect([*self.terms, *other.terms])

    def __mul__(self, factor: float) -> Kernel:
        return self._collect([(key, factor * c) for key, c in self.terms])

    __rmul__ = __mul__

    def __truediv__(self, divisor: float) -> Kernel:
        return self * (1.0 / divisor)

    def __neg__(self) -> Kernel:
        return self * -1.0

    @property
    def degree(self) -> int:
        """Degree of homogeneity."""
        (beta, p), _ = self.terms[0]
        return sum(beta) + p

    def __call__(self, d: Sequence[np.ndarray], r2: np.ndarray) -> np.ndarray:
        """Values at offsets *d* of squared length *r2*."""
        r = np.sqrt(r2)
        out = 0.0
        for (beta, _p), c in self.terms:
            term: Any = c
            for axis, b in enumerate(beta):
                for _ in range(b):
                    term = term * (d[axis] / r)
            out = out + term
        return out * r ** float(self.degree)


def power(p: int) -> Kernel:
    """The kernel ``r^p``."""
    return Kernel(((((0, 0, 0), p), 1.0),))


def family_member(kernel_type: str) -> Kernel:
    """The member of a table's kernel type, such as ``"Biharmonic-Dxy"``."""
    family, _, axes = kernel_type.partition("-D")
    scaled = {"Laplace": power(-1) / (4.0 * math.pi),
              "Biharmonic": -power(1) / (8.0 * math.pi)}
    kernel = scaled[family]
    for axis in axes:
        kernel = kernel.diff("xyz".index(axis))
    return kernel


def line_combination(
    kernel: Kernel, line: int, across: tuple[int, int]
) -> np.ndarray:
    """The kernel on a line along the axis *line*, from the three primitives.

    :returns: ``C`` of shape ``(3, 3, 3)``: the kernel is ``sum_p K_p e C[p]
        e`` with ``K = (1/r, delta d_l / r^3, delta^2 / r^3)`` and ``e = (1,
        d_a / delta, d_b / delta)`` for ``a, b`` the axes *across*.
    """
    out = np.zeros((3, 3, 3))
    place = {across[0]: 1, across[1]: 2}
    for (beta, p), c in kernel.terms:
        axes = [axis for axis, b in enumerate(beta) for _ in range(b)]
        if p == -1 and not axes:
            out[0, 0, 0] += c
        elif p == -3 and axes == [line, line]:
            # d_l^2 = r^2 - delta^2
            out[0, 0, 0] += c
            out[2, 0, 0] -= c
        elif p == -3 and len(axes) == 2 and line in axes:
            axes.remove(line)
            out[1, 0, place[axes[0]]] += c
        elif p == -3 and len(axes) == 2:
            out[2, place[axes[0]], place[axes[1]]] += c
        else:
            raise NotImplementedError(
                f"no line moments for the term d^{beta} r^{p}")
    return out


def combination(
    kernel: Kernel, bases: Mapping[str, Kernel]
) -> dict[str, float]:
    """Coefficients that make *kernel* a combination of *bases*, by name.

    The terms are matched one by one, so the combination holds as an identity
    between functions.

    :raises ValueError: if there is none, or more than one.
    """
    keys = sorted({key for k in (kernel, *bases.values()) for key, _ in k.terms})
    matrix = np.array([[dict(k.terms).get(key, 0.0) for k in bases.values()]
                       for key in keys])
    rhs = np.array([dict(kernel.terms).get(key, 0.0) for key in keys])
    solution, _, rank, _ = np.linalg.lstsq(matrix, rhs, rcond=None)
    if rank < len(bases):
        raise ValueError("the bases are linearly dependent")
    if not np.allclose(matrix @ solution, rhs, rtol=0.0,
                       atol=1e-13 * np.max(np.abs(rhs))):
        raise ValueError("the kernel is not a combination of the bases")
    return dict(zip(bases, map(float, solution), strict=True))


# }}}


# {{{ compiled kernels


def _one_backward_recurrence(kernel: Any) -> Callable[[Schedule], Schedule]:
    # each line reads only its own backward recurrence
    return lambda schedule: schedule.contract(kernel.Qb, lambda s, b, i: (b, i))


#: What is done to a kernel's loops and storage, where not left as written.
_SCHEDULES = {
    name: _one_backward_recurrence(getattr(family_kernels, name))
    for name in ("directional_faces", "distance_faces", "inverse_distance_faces",
                 "line_moments")
}


def kernel_schedule(name: str) -> Schedule:
    """The checked schedule of a kernel of the module ``family_kernels``."""
    from loopty import Schedule

    schedule = Schedule(getattr(family_kernels, name), target="c")
    return _SCHEDULES.get(name, lambda s: s)(schedule)


@cache
def _compiled(name: str) -> Any:
    """The kernel *name*, ready to call.

    A Loopty with ``Kernel.compile_c`` keeps the check and the build on disk,
    and a later process loads them in a few hundredths of a second.  Older
    ones trace and check in every process, which takes about a second.
    """
    kernel = getattr(family_kernels, name)
    if hasattr(kernel, "compile_c"):
        return kernel.compile_c(_SCHEDULES.get(name))
    from volumential._runtime.native_c_backend import compile_native_c_schedule

    return compile_native_c_schedule(kernel_schedule(name))


@lru_cache(maxsize=64)
def _backward_recurrence(n: int) -> tuple[np.ndarray, float]:
    """Coefficients of the recurrence for ``Q_b``, ``b < n + 2``, and its switch.

    The forward recurrence is used for ``rho(lambda)^(2 (n + 1)) <=``
    :data:`_FORWARD_GROWTH`.  Beyond that ``rho`` the backward recurrence gains
    a factor ``rho^2`` per degree, so one depth serves every ``lambda``.
    """
    log_rho = math.log(_FORWARD_GROWTH) / (2.0 * (n + 1))
    depth = n + 1 + math.ceil(-0.5 * math.log(_BACKWARD_ERROR) / log_rho)
    b = np.arange(depth, dtype=np.float64)
    coefficients = np.stack([(2 * b + 3) / (b + 1), (b + 2) / (b + 1)], axis=1)
    return coefficients, math.exp(log_rho)


@lru_cache(maxsize=1024)
def _weighted_legendre(n: int, n_nodes: int) -> tuple[np.ndarray, np.ndarray]:
    """Gauss nodes, and ``w_s P_b(v_s)`` for ``b < n``."""
    nodes, weights = gauss_rule(n_nodes)
    return nodes, weights * legendre_values(nodes, n)


# }}}


# {{{ faces


@dataclass(frozen=True)
class FamilyChannel:
    """A member as a channel of the route planner and the row evaluation.

    :attr kernel: the member.
    """

    kernel: Kernel
    dim: int = 3
    scale: float = 1.0

    @property
    def degree(self) -> int:
        """Degree of homogeneity."""
        return self.kernel.degree

    @property
    def is_radial(self) -> bool:
        """Whether the kernel depends on the distance only."""
        return all(not any(beta) for (beta, _p), _ in self.kernel.terms)

    @property
    def threshold_channel(self) -> FamilyChannel | None:
        """The potential whose route threshold a directional kernel takes."""
        return None if self.is_radial else FamilyChannel(power(-1))

    @property
    def center_potential(self) -> float:
        """The integral over the reference box at its centre, from its faces."""
        faces = _gauss_faces(self.kernel, 0, 0, np.ones(1), np.zeros(1),
                             np.zeros(1), 1, 64)
        for normal in (1, 2):
            faces = faces + _gauss_faces(self.kernel, normal, 0, np.ones(1),
                                         np.zeros(1), np.zeros(1), 1, 64)
        return 2.0 * float(faces[0, 0, 0]) / (3 + self.degree)

    def displacement_kernel(
        self, d0: np.ndarray, d1: np.ndarray, d2: np.ndarray, r2: np.ndarray
    ) -> np.ndarray:
        """Kernel values at offsets ``u - xi`` of squared length *r2*."""
        return self.kernel((d0, d1, d2), r2)

    def face_channel(self, normal_axis: int) -> _FamilyFaces:
        """The face moments on the faces normal to *normal_axis*."""
        return _FamilyFaces(self.kernel, normal_axis)

    def volume_moments(
        self, xi: np.ndarray, faces: Any, face_values: Any, n: int
    ) -> np.ndarray:
        """Volume moments ``(n^3, T)`` from the faces."""
        moments = np.stack(face_values).reshape(3, 2, n, n, -1)
        rows = _euler_rows(self.kernel, xi, moments, np.eye(n))
        return np.moveaxis(rows.reshape(xi.shape[0], n**3), 0, 1)


@dataclass(frozen=True)
class _FamilyFaces:
    """A member's moments on faces of one orientation, for the route code."""

    kernel: Kernel
    normal: int

    def face_moments_recurrence(
        self, height: np.ndarray, eta0: np.ndarray, eta1: np.ndarray, n: int
    ) -> np.ndarray:
        """Face moments ``(n, n, N)`` by the recurrences."""
        return np.moveaxis(
            _recurrence_faces(self.kernel, self.normal, height, eta0, eta1, n), 0, 2)

    def face_moments_semianalytic(
        self, height: np.ndarray, eta0: np.ndarray, eta1: np.ndarray, n: int,
        gauss_axis: int, n_nodes: int,
    ) -> np.ndarray:
        """Face moments ``(n, n, N)`` by Gauss quadrature along *gauss_axis*."""
        return np.moveaxis(_gauss_faces(self.kernel, self.normal, gauss_axis,
                                        height, eta0, eta1, n, n_nodes), 0, 2)


def _gauss_faces(
    kernel: Kernel, normal: int, gauss_axis: int, height: np.ndarray,
    eta0: np.ndarray, eta1: np.ndarray, n: int, n_nodes: int,
) -> np.ndarray:
    """Face moments ``(N, n, n)``: Gauss in *gauss_axis*, closed form across."""
    e_gauss, e_line = (eta0, eta1) if gauss_axis == 0 else (eta1, eta0)
    nodes, wp = _weighted_legendre(n, n_nodes)
    miller, rho_forward = _backward_recurrence(n)
    args: dict[str, Any] = {
        "nodes": nodes, "wp": wp,
        "miller": miller, "D": miller.shape[0] - n, "rho_forward": rho_forward,
        "Qb": np.empty((n + miller.shape[0] + 2, _FACES_PER_CALL)),
    }
    scale = 1.0
    (key, coefficient), *more = kernel.terms
    if not more and key == ((0, 0, 0), -1):
        name, scale = "inverse_distance_faces", coefficient
    elif not more and key == ((0, 0, 0), 1):
        name, scale = "distance_faces", coefficient
    else:
        in_face = [axis for axis in range(3) if axis != normal]
        name = "directional_faces"
        args["combine"] = line_combination(
            kernel, in_face[1 - gauss_axis], (in_face[gauss_axis], normal))
    out = np.empty((height.size, n, n))
    for start in range(0, height.size, _FACES_PER_CALL):
        part = slice(start, start + _FACES_PER_CALL)
        faces = np.zeros((n, n, height[part].size))
        _compiled(name)(
            **args, height=height[part], e_gauss=e_gauss[part],
            e_line=e_line[part], faces=faces)
        out[part] = scale * (
            faces.transpose(2, 0, 1) if gauss_axis == 0 else faces.T)
    return out


def _recurrence_faces(
    kernel: Kernel, normal: int, height: np.ndarray, eta0: np.ndarray,
    eta1: np.ndarray, n: int,
) -> np.ndarray:
    """Face moments ``(N, n, n)`` by the coupled recurrences for ``1/r``, ``r``."""
    miller, rho_forward = _backward_recurrence(n)
    radial = np.zeros((height.size, n, n))
    use = {p: c for (beta, p), c in kernel.terms if not any(beta)}
    in_face = [axis for axis in range(3) if axis != normal]
    local = {axis: i for i, axis in enumerate([*in_face, normal])}
    out = np.zeros((height.size, n, n))
    for (beta, p), c in kernel.terms:
        if not any(beta):
            continue
        # d_j d_k / r^3 = delta_jk / r - (second derivative jk of r)
        j, k = sorted(local[axis] for axis, b in enumerate(beta) for _ in range(b))
        out -= c * np.moveaxis(_FaceHessian((j, k)).face_moments_recurrence(
            height, eta0, eta1, n), 2, 0)
        if j == k:
            use[p + 2] = use.get(p + 2, 0.0) + c
    if not any(use.values()):
        return out
    for start in range(0, height.size, _FACES_PER_CALL):
        part = slice(start, start + _FACES_PER_CALL)
        h, eta = height[part], np.stack([eta0[part], eta1[part]])
        outside = np.stack([1 - eta[0], 1 + eta[0], 1 - eta[1], 1 + eta[1]])
        edge = np.empty((4, n, h.size))
        edge0 = np.empty((4, h.size))
        _compiled("line_moments")(
            miller=miller, D=miller.shape[0] - n, dist2=h * h + outside**2,
            along=eta[[1, 1, 0, 0]], distance=edge, inverse=edge0,
            rho_forward=rho_forward,
            Qb=np.empty((n + miller.shape[0] + 2, h.size)))
        moments = {p: np.empty((n, n, h.size)) for p in (-1, 1)}
        _compiled("recurrence_faces")(
            n=n - 1, height=h, eta=eta, edge=edge, edge0=edge0,
            inverse=moments[-1], distance=moments[1])
        radial[part] = sum(c * moments[p].transpose(2, 0, 1)
                           for p, c in use.items())
    return out + radial


# }}}


# {{{ rows


def _euler_rows(
    kernel: Kernel, xi: np.ndarray, faces: np.ndarray, basis: np.ndarray
) -> np.ndarray:
    """Rows ``(T, n, n, n)`` in *basis* from the moments ``(3, 2, n, n, T)``."""
    n = basis.shape[0]
    rows = np.empty((xi.shape[0], n, n, n))
    per_call = max(4, 32768 // n**3)
    for start in range(0, xi.shape[0], per_call):
        part = slice(start, start + per_call)
        _compiled("euler_volume_rows")(
            xi=np.ascontiguousarray(xi[part].T),
            faces=np.ascontiguousarray(faces[..., part]), basis=basis,
            rows=rows[part], base=float(3 + kernel.degree))
    return rows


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
        out[near] = _recurrence_faces(kernel, normal, h[near], e0[near], e1[near], n)
    counters.faces_recurrence += int(near.size)
    rest = np.flatnonzero(~recurrence)
    if rest.size:
        if not np.all(nodes[rest] <= setup.face_limit()):
            raise routes.IdentityRouteError(
                f"a face needs more than {setup.face_limit()} Gauss nodes")
        counters.faces_semianalytic += int(rest.size)
        counters.max_face_nodes = max(counters.max_face_nodes,
                                      int(nodes[rest].max()))
        keys, group = np.unique(
            2 * nodes[rest].astype(np.int64) + axis[rest], return_inverse=True)
        for g, key in enumerate(keys):
            sel = rest[group.ravel() == g]
            out[sel] = _gauss_faces(kernel, normal, int(key % 2), h[sel], e0[sel],
                                    e1[sel], n, int(key // 2))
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
    return _euler_rows(kernel, xi, faces, setup.change_of_basis)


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
    _compiled("slab_rows")(
        weights=routes._cardinal_weights(setup, m),
        slices=slices.reshape(m, count, n, n), basis=setup.change_of_basis,
        rows=rows)
    return np.moveaxis(rows, 1, 1 + normal)


def _evaluate(
    kernel: Kernel, xi: np.ndarray, setup: routes.RouteSetup,
    plan: routes.RoutePlan,
    on_rows: Callable[[np.ndarray, np.ndarray], None],
) -> dict[str, float | int]:
    """Evaluate the rows of *xi* by their planned routes, in chunks."""
    counters = routes._Counters()
    channel: Any = FamilyChannel(kernel)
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
                        xi[ii], counts, setup, channel, counters), 3, 0)
                else:
                    values = _rows_slab(kernel, xi[ii], route - 1, m, setup,
                                        counters)
                on_rows(ii, values.reshape(ii.size, -1))
    return routes._build_eval_stats(plan.route, counters)


# }}}


# {{{ tables


def family_rows(
    kernel: Kernel, targets: np.ndarray, q_order: int, *,
    config: routes.IdentityBuildConfig | None = None,
) -> np.ndarray:
    """Integrals of a member against every cardinal function of ``[-1, 1]^3``.

    :arg targets: targets of shape ``(T, 3)`` in the reference frame.
    :returns: an array of shape ``(T, q_order**3)``.
    """
    region = AxisAlignedBox(2.0)
    xi = np.asarray(targets, dtype=np.float64)
    channel: Any = FamilyChannel(kernel)
    setup = routes.make_route_setup(
        q_order, channel, region,
        routes.IdentityBuildConfig() if config is None else config)
    out = np.empty((xi.shape[0], q_order**3))

    def store(idx: np.ndarray, values: np.ndarray) -> None:
        out[idx] = values

    _evaluate(kernel, xi, setup, routes.plan_routes(xi, setup, region), store)
    return out


def _table_values(
    kernel: Kernel, table: Any, ids: np.ndarray, extent: float,
    config: routes.IdentityBuildConfig,
) -> tuple[np.ndarray, dict[str, float | int]]:
    """The entries *ids* of *table*, ascending, and the counts of their rows."""
    q = int(table.quad_order)
    region = AxisAlignedBox(extent)
    channel: Any = FamilyChannel(kernel)
    setup = routes.make_route_setup(
        q, channel, region, config,
        nodes=region.to_reference(
            np.asarray(table.q_points[:q], dtype=np.float64))[:, 2])
    index = _RowIndex(ids, q**3, int(table.n_cases))
    xi = region.to_reference(
        table._get_case_target_points()[:, index.row_case, index.row_target].T)
    values = np.empty(ids.size)
    physical = _PhysicalTerms(channel, region, setup, xi)

    def store(idx: np.ndarray, rows: np.ndarray) -> None:
        pos, local = index.positions(idx)
        mode = (ids[pos] // index.n_q) % index.n_q
        chunk = rows[local, mode]
        physical.apply(chunk, mode, idx[local])
        values[pos] = chunk

    stats = _evaluate(kernel, xi, setup, routes.plan_routes(xi, setup, region),
                      store)
    if not np.all(np.isfinite(values)):
        raise routes.IdentityRouteError(
            f"non-finite entries in the build at q = {q}")
    return values, {**stats, "table_scale": setup.table_scale}


def build_family_table(
    kernel: Kernel, sumpy_kernel: Any, q_order: int, *,
    source_box_extent: float = 1.0,
    config: routes.IdentityBuildConfig | None = None,
) -> tuple[Any, dict[str, float | int]]:
    """Build the near-field table of a member.

    :arg sumpy_kernel: the same kernel for sumpy; the table's symmetries and
        its evaluation at run time come from it.
    :returns: the table, holding its symmetry representatives, and the counts
        of the evaluation.
    """
    from volumential.tables.table import (
        EXTERNAL_TABLE_BUILD_METHOD,
        NearFieldInteractionTable,
    )

    options: dict[str, Any] = {
        "source_box_extent": source_box_extent, "dtype": np.float64,
        "progress_bar": False}
    table = NearFieldInteractionTable(
        quad_order=q_order, dim=3, sumpy_kernel=sumpy_kernel, **options)
    ids = np.asarray(table._get_invariant_entry_ids(), dtype=np.int64)
    if not np.all(ids[:-1] < ids[1:]):
        ids = np.sort(ids)
    values, stats = _table_values(
        kernel, table, ids, source_box_extent,
        routes.IdentityBuildConfig() if config is None else config)
    table.set_reduced_table_data(ids, values)
    table.build_method = EXTERNAL_TABLE_BUILD_METHOD
    table.is_built = True
    return table, stats


# }}}
