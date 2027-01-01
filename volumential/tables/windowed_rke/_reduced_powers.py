# SPDX-License-Identifier: MIT
r"""Stored powers of the distance with a polynomial taken out, for large ``theta``.

The powers ``g_m = r^(2m-1)`` (3D) or ``r^(2m) log r`` (2D) enter an unwindowed table
with coefficients that grow like ``theta^(2m)``.  Their integrals over the source box
are then much larger than the table, and so is the Gauss sum they cancel with: in
double precision both round too much.

A Gauss rule with ``n`` nodes per axis integrates a polynomial in ``r^2`` of degree
``N`` in ``r`` times a source mode of order ``q`` exactly if ``N <= 2 n - q``.
Taking such a polynomial out of ``g_m`` changes neither side of the split.  Here it
is the truncated even Chebyshev series of ``g_m`` on ``[0, D]``, with ``D`` beyond
the farthest point of the box::

    h_m(r) = D^s (x^s [log x] - sum_{k <= N/2} a_k T_2k(x)),      x = r / D,

with ``s`` the exponent.  The rest is small, about ``D^s s! / N^s``, so its integrals
``H_m`` are computed directly, in double precision.  In 2D ``g_m`` and ``D^s x^s log
x`` differ by ``log(D) r^(2m)``, which is dropped too: this needs ``2 m <= 2 n - q``.

``h_m`` itself is a difference of larger numbers.  It is tabulated once, from the
closed form of the ``a_k`` in multiprecision arithmetic, and cached.
"""

from __future__ import annotations

import hashlib
import math
from dataclasses import dataclass
from functools import lru_cache
from itertools import pairwise
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np

from volumential.mesh.lagrange import evaluate_lagrange_basis_1d_all
from volumential.tables.identity.legendre import accurate_gauss_rule
from volumential.tables.windowed_rke._assembly import (
    _load_channel_data,
    _store_channel_data,
)
from volumential.tables.windowed_rke._unwindowed_rule import MAX_UNWINDOWED_TERMS


if TYPE_CHECKING:
    import pathlib
    from collections.abc import Callable, Sequence


_REDUCED_POWER_FORMAT_VERSION = 1

#: The powers with a polynomial taken out are those with ``m = 1, ..., 5``.
REDUCED_POWERS = tuple(range(1, MAX_UNWINDOWED_TERMS))

#: ``D`` over the largest distance from a stored target to a point of the box: the
#: rest of a Chebyshev series is roughest at the end of its interval.
EXTENT_MARGIN = 1.1

#: Degree of the piecewise polynomials for ``h_m``.
_CELL_DEGREE = 15

#: Points evaluated at a time.
_BLOCK = 8192


# {{{ the radial functions


def _multiprecision(digits: int) -> Any:
    """An :mod:`mpmath` context of its own.

    The precision of the global ``mpmath.mp`` is shared by the process: threads that
    set it change each other's.
    """
    from mpmath import MPContext

    context = MPContext()
    context.dps = digits
    return context


def _chebyshev_coefficients(mp: Any, dim: int, m: int, degree: int) -> list[Any]:
    """``a_0, ..., a_(degree/2)`` of ``x^(2m-1)`` or ``x^(2m) log x``."""
    res = []
    for k in range(degree // 2 + 1):
        if dim == 3:
            s = mp.mpf(2 * m - 1)
            value = (
                2 * mp.gamma(s + 1) / 2**s
                * mp.rgamma(s / 2 + k + 1) * mp.rgamma(s / 2 - k + 1)
            )
        elif k <= m:
            # the derivative in the exponent of the coefficient of x^s
            value = (
                2 * mp.factorial(2 * m) / mp.mpf(4)**m
                / mp.factorial(m + k) / mp.factorial(m - k)
                * (mp.psi(0, 2 * m + 1) - mp.log(2)
                   - (mp.psi(0, m + k + 1) + mp.psi(0, m - k + 1)) / 2)
            )
        else:
            value = (
                mp.factorial(2 * m) * (-1)**(k - m - 1) * mp.factorial(k - m - 1)
                / mp.mpf(4)**m / mp.factorial(m + k)
            )
        res.append(value / 2 if k == 0 else value)
    return res


def _rest_of_series(
    mp: Any, dim: int, m: int, coefficients: list[Any], x: Any
) -> Any:
    """``x^s [log x]`` minus its truncated series, by Clenshaw's recurrence."""
    t = 4 * x * x - 2
    b1 = b2 = mp.mpf(0)
    for a in coefficients[:0:-1]:
        b1, b2 = a + t * b1 - b2, b1
    power = x**(2 * m - 1) if dim == 3 else x**(2 * m) * mp.log(x)
    return power - (coefficients[0] + t / 2 * b1 - b2)


@lru_cache(maxsize=64)
def _radial_edges(dim: int, degree: int) -> np.ndarray:
    """Cells on ``0 <= x <= 1 / EXTENT_MARGIN``, in 2D graded towards 0."""
    count = 16 if degree <= 16 else 32
    end = 1.0 / EXTENT_MARGIN
    edges = [i / count for i in range(count) if i / count < end] + [end]
    if dim == 2:
        edges[1:1] = [2.0**-j / count for j in range(10, 0, -1)]
    res = np.array(edges)
    res.setflags(write=False)
    return res


def _radial_coefficients(dim: int, degree: int) -> np.ndarray:
    """Chebyshev coefficients ``[m - 1, cell, k]`` of the rest of the series."""
    mp = _multiprecision(45)
    count = _CELL_DEGREE + 1
    angles = (np.arange(count) + 0.5) * np.pi / count
    transform = np.cos(np.outer(np.arange(count), angles)) * 2.0 / count
    transform[0] *= 0.5
    edges = _radial_edges(dim, degree)
    values = np.empty((len(REDUCED_POWERS), edges.size - 1, count))
    points = [
        [
            (mp.mpf(lo) + mp.mpf(hi)) / 2
            + (mp.mpf(hi) - mp.mpf(lo)) / 2 * mp.mpf(float(c))
            for c in np.cos(angles)
        ]
        for lo, hi in pairwise(edges)
    ]
    for i, m in enumerate(REDUCED_POWERS):
        series = _chebyshev_coefficients(mp, dim, m, degree)
        for j, row in enumerate(points):
            values[i, j] = [
                float(_rest_of_series(mp, dim, m, series, x)) for x in row
            ]
    return values @ transform.T


@lru_cache(maxsize=64)
def reduced_power_peaks(dim: int, degree: int) -> np.ndarray:
    """Largest ``|x^s [log x] - series|`` on a grid in ``[0, 1]``, per power."""
    mp = _multiprecision(30)
    # to about 1e-15, which is far below the smallest of them
    x = np.linspace(0.0, 1.0 / EXTENT_MARGIN, 257)
    angle = np.arccos(x)
    k = np.arange(degree // 2 + 1)
    chebyshev = np.cos(2.0 * np.outer(angle, k))
    log = np.log(np.where(x > 0.0, x, 1.0))
    res = []
    for m in REDUCED_POWERS:
        series = np.array(
            [float(a) for a in _chebyshev_coefficients(mp, dim, m, degree)]
        )
        power = x ** (2 * m - 1) if dim == 3 else x ** (2 * m) * log
        res.append(float(np.max(np.abs(power - chebyshev @ series))))
    peaks = np.array(res)
    peaks.setflags(write=False)
    return peaks


class ReducedPowers:
    """The functions ``h_1, ..., h_5`` for a degree ``N`` and an extent ``D``."""

    def __init__(
        self, dim: int, degree: int, extent: float, coefficients: np.ndarray
    ) -> None:
        self.dim = dim
        self.degree = degree
        self.extent = extent
        self.coefficients = coefficients
        self.edges = _radial_edges(dim, degree)
        self.scales = np.array([
            extent ** (2 * m - 1 if dim == 3 else 2 * m) for m in REDUCED_POWERS
        ])

    def __call__(self, r: np.ndarray, count: int | None = None) -> np.ndarray:
        """``[m - 1, *r.shape]`` for the first *count* of them."""
        x = np.ravel(r) / self.extent
        count = len(REDUCED_POWERS) if count is None else count
        out = np.empty((count, x.size))
        for start in range(0, x.size, _BLOCK):
            block = slice(start, start + _BLOCK)
            cell = np.clip(
                np.searchsorted(self.edges, x[block], side="right") - 1,
                0, self.edges.size - 2,
            )
            lo, hi = self.edges[cell], self.edges[cell + 1]
            t = 2.0 * ((x[block] - lo) / (hi - lo)) - 1.0
            for i in range(count):
                c = self.coefficients[i]
                b1, b2 = c[:, _CELL_DEGREE].take(cell), 0.0
                for k in range(_CELL_DEGREE - 1, 0, -1):
                    b1, b2 = c[:, k].take(cell) + 2.0 * t * b1 - b2, b1
                out[i, block] = self.scales[i] * (c[:, 0].take(cell) + t * b1 - b2)
        return out.reshape((count, *np.shape(r)))


# }}}


# {{{ integrals over the box


def _graded_offsets(
    lo: float, hi: float, first: float, count: int, widest: float
) -> tuple[np.ndarray, np.ndarray]:
    """Gauss nodes on ``[lo, hi]``, ``lo <= 0 <= hi``, in panels doubling from 0."""
    x, w = accurate_gauss_rule(count)
    x, w = 0.5 * (1.0 + x), 0.5 * w
    offsets, weights = [], []
    for sign, end in ((-1.0, -lo), (1.0, hi)):
        a, width = 0.0, min(first, widest)
        while end - a > 1.0e-13:
            b = min(a + width, end)
            if end - b < 0.3 * width:
                b = end
            offsets.append(sign * (a + (b - a) * x))
            weights.append((b - a) * w)
            a, width = b, min(2.0 * width, widest)
    return np.concatenate(offsets), np.concatenate(weights)


def _cone_rule(dim: int, count: int) -> tuple[np.ndarray, np.ndarray]:
    """Rule in ``0 < u < 1`` with weight ``u^(d-1)``, in 2D graded for a log."""
    x, w = accurate_gauss_rule(count)
    x, w = 0.5 * (1.0 + x), 0.5 * w
    if dim == 3:
        return x, w * x * x
    y, v = accurate_gauss_rule(count + count // 2)
    y, v = 0.5 * (1.0 + y), 0.5 * v
    u, wu = [0.125 * y**3], [0.375 * y**2 * v]
    for lo in (0.125, 0.25, 0.5):
        u.append(lo + lo * x)
        wu.append(lo * w)
    nodes = np.concatenate(u)
    return nodes, np.concatenate(wu) * nodes


def box_integrals(
    nodes: np.ndarray,
    target: Sequence[float] | np.ndarray,
    functions: Callable[[np.ndarray], np.ndarray],
    *,
    tangential: int = 14,
    radial: int = 36,
    widest: float = 0.5,
) -> np.ndarray:
    """Integrals of radial functions times every source mode over the unit box.

    *functions* maps an array of distances to ``[f, *r.shape]``.  They may be
    singular, as integrable powers and logarithms, at distance 0, and are smooth
    elsewhere.  A target in the box is the apex of a cone over each face; for one
    outside, the panels are graded towards the nearest point of the box.

    Returns ``[f, *(q,) * dim]``.
    """
    x = np.asarray(target, dtype=np.float64)
    dim, q = x.size, nodes.size

    def modes(y: np.ndarray) -> np.ndarray:
        return np.moveaxis(evaluate_lagrange_basis_1d_all(nodes, y), 0, -1)

    foot = np.clip(x, 0.0, 1.0)
    distance = float(np.sqrt(np.sum((x - foot) ** 2)))
    total: Any = 0.0
    if distance > 0.0:
        rules = [
            _graded_offsets(
                -foot[b], 1.0 - foot[b], 0.8 * distance, tangential, widest
            )
            for b in range(dim)
        ]
        basis = [modes(foot[b] + o) * w[:, None] for b, (o, w) in enumerate(rules)]
        square = [((foot[b] - x[b]) + o) ** 2 for b, (o, _) in enumerate(rules)]
        rest = square[1] if dim == 2 else square[1][:, None] + square[2]
        parts = 1 if dim == 2 else max(1, square[0].size // 16)
        for some in np.array_split(np.arange(square[0].size), parts):
            r = np.sqrt(square[0][some].reshape((-1,) + (1,) * (dim - 1)) + rest)
            values = functions(r) @ basis[-1]
            if dim == 3:
                values = np.matmul(basis[1].T, values)
            total = total + np.tensordot(
                values, basis[0][some], axes=((1,), (0,))
            )
        # the first axis of the box came last
        return np.moveaxis(total, -1, 1)

    u, weights = _cone_rule(dim, radial)
    for axis in range(dim):
        others = [b for b in range(dim) if b != axis]
        for side in (0.0, 1.0):
            height = abs(side - x[axis])
            rules = [
                _graded_offsets(-x[b], 1.0 - x[b], 0.8 * height, tangential, widest)
                for b in others
            ]
            normal = modes(x[axis] + u * (side - x[axis]))
            normal = normal * (weights * height)[:, None]
            basis = [
                modes(x[b] + u[:, None] * o) * w[:, None]
                for b, (o, w) in zip(others, rules, strict=True)
            ]
            square = [o * o for o, _ in rules]
            face = np.sqrt(
                height * height
                + (square[0] if dim == 2 else square[0][:, None] + square[1])
            )
            for some in np.array_split(np.arange(u.size), 1 if dim == 2 else 6):
                r = u[some].reshape((-1,) + (1,) * (dim - 1)) * face
                values = functions(r)
                if dim == 2:
                    # [f, u, t] and [u, t, q] to [f, u, q]
                    values = np.matmul(values[:, :, None, :], basis[0][some])
                    values = values[:, :, 0]
                else:
                    values = np.matmul(values, basis[1][some])
                    values = np.matmul(basis[0][some].swapaxes(1, 2), values)
                part = np.tensordot(values, normal[some], axes=((1,), (0,)))
                total = total + np.moveaxis(part, -1, 1 + axis)
    return np.asarray(total).reshape((-1,) + (q,) * dim)


# }}}


# {{{ the stored sets


@dataclass(frozen=True)
class PowerSet:
    """One stored set of integrals ``H_m`` and the Gauss orders it serves.

    ``lowest_order``
        the set is for this order and higher ones, up to the next set;
    ``degree``
        degree ``N`` of the polynomials taken out;
    ``extent``
        ``D``;
    ``stored``
        for every target of the near-field table, whether it is in the set.
    """

    lowest_order: int
    degree: int
    extent: float
    stored: np.ndarray


def reduced_degree(q_order: int, lowest_order: int) -> int:
    """The largest even ``N`` with ``N <= 2 n - q``."""
    return 2 * ((2 * lowest_order - q_order) // 2)


def _cache_file(cache_path: str | pathlib.Path, kind: str, key: str) -> Path:
    digest = hashlib.sha256(
        f"v{_REDUCED_POWER_FORMAT_VERSION}|{kind}|{key}".encode("ascii")
    ).hexdigest()[:24]
    return Path(f"{cache_path}.powers") / f"{kind}_{digest}.npz"


def load_or_build_reduced_powers(
    cache_path: str | pathlib.Path,
    dim: int,
    degree: int,
    extent: float,
    *,
    force_recompute: bool = False,
) -> ReducedPowers:
    """The functions ``h_m``; their table in ``r / D`` is cached on disk."""
    fpath = _cache_file(cache_path, "radial", f"d{dim}|n{degree}")
    shape = (
        len(REDUCED_POWERS), _radial_edges(dim, degree).size - 1, _CELL_DEGREE + 1
    )
    ids = np.arange(math.prod(shape[1:]), dtype=np.int64)
    data = None
    if not force_recompute:
        data = _load_channel_data(fpath, ids, shape[0])
    if data is None:
        data = np.ascontiguousarray(
            _radial_coefficients(dim, degree)
        ).reshape(shape[0], -1)
        _store_channel_data(fpath, ids, data)
    return ReducedPowers(dim, degree, extent, data.reshape(shape))


def _integration_settings(functions: ReducedPowers, q_order: int) -> dict[str, Any]:
    """Node counts of :func:`box_integrals` for the functions of a set.

    Compared with finer rules the integrals change by at most a few units of rounding
    of the largest value of the function.
    """
    if functions.dim == 2:
        return {"tangential": 16, "radial": 28, "widest": 0.35}
    # how fast the functions oscillate, in radians per box width
    slow = functions.degree < 4.0 * functions.extent
    return {
        "tangential": (10 if slow else 14) + 2 * (q_order > 4),
        "radial": 24 if slow else 28,
        "widest": 0.5,
    }


def load_or_build_set(
    cache_path: str | pathlib.Path,
    functions: ReducedPowers,
    nodes: np.ndarray,
    entry_ids: np.ndarray,
    target_of_entry: np.ndarray,
    mode_of_entry: np.ndarray,
    positions: np.ndarray,
    *,
    force_recompute: bool = False,
) -> np.ndarray:
    """``H_m`` for the entries *entry_ids*, ``[m - 1, entry]``, cached on disk.

    *mode_of_entry* has the index of the source mode per axis, *target_of_entry* the
    row of *positions*.
    """
    dim = functions.dim
    fpath = _cache_file(
        cache_path,
        "reduced",
        f"d{dim}|q{nodes.size}|n{functions.degree}|e{functions.extent:.17g}",
    )
    if not force_recompute:
        saved = _load_channel_data(fpath, entry_ids, len(REDUCED_POWERS))
        if saved is not None:
            return saved
    # targets that are images of each other under the symmetries of the box have the
    # same integrals: flip each to the upper half, then sort its coordinates
    used, row = np.unique(target_of_entry, return_inverse=True)
    centered = positions[used] - 0.5
    axes = np.argsort(-np.abs(centered), axis=1, kind="stable")
    folded = np.take_along_axis(np.abs(centered), axes, axis=1)
    _, first, image = np.unique(
        np.round(folded, 11), axis=0, return_index=True, return_inverse=True
    )
    modes = np.where(
        centered[row] < 0.0, nodes.size - 1 - mode_of_entry, mode_of_entry
    )
    modes = np.take_along_axis(modes, axes[row], axis=1)
    image = np.ravel(image)[row]
    settings = _integration_settings(functions, nodes.size)
    data = np.empty((len(REDUCED_POWERS), entry_ids.size))
    for i, representative in enumerate(first):
        entries = np.flatnonzero(image == i)
        values = box_integrals(
            nodes, 0.5 + folded[representative], functions, **settings
        )
        data[:, entries] = values[(slice(None), *modes[entries].T)]
    _store_channel_data(fpath, entry_ids, data)
    return data


# }}}


# vim: foldmethod=marker
