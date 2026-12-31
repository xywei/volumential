# SPDX-License-Identifier: MIT
r"""Settings per target for unwindowed tables, for ``theta`` up to 32.

A target far from the source box needs no stored table: plain Gauss quadrature
resolves the kernel there.  Only near targets need the powers subtracted.  The far
ones are also those where the subtraction rounds most.  So each target has its own
setting, from two error estimates relative to the largest entry ``S`` of the table.
With ``n`` Gauss nodes per axis, ``k = 2 n - q + 1`` and ``tau = theta / (2 k)``::

    p terms    L Z_p tau^(2p+2) / (theta^2 S (1 - tau^2)),   the last factor for
                                                             Helmholtz only
    no terms   L tau^2 / (theta^2 S)  sum_a rho_a^(-k g)

``L`` bounds the source modes through their Chebyshev coefficients, ``Z_p`` is the
sum of ``|j|^(-2p-2)`` over the nonzero integer vectors, ``rho_a`` the parameter of
the Bernstein ellipse of axis ``a`` through the nearest singular point, and ``g`` is
1 for Yukawa and ``sqrt(1 - tau^2)`` for Helmholtz.  The first is the aliasing error
of the rest of the kernel, whose Fourier transform is that of the kernel times
``(theta / |xi|)^(2p)``.  Over the middle of a face the second one falls below ``E``
at the distance ``sinh(ln(d L tau^2 / (theta^2 S E)) / (k g)) / 2``, the crossover.

Both get the error of resolving the wave itself and terms for rounding, which include
that of the phase ``theta r`` and of the distances to nodes near the target.

These are leading orders and **not bounds**.  What was measured is how far errors
exceed them: see ``UNWINDOWED_PER_TARGET_SAFETY_FACTOR``.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from functools import lru_cache
from types import MappingProxyType
from typing import TYPE_CHECKING, Any

import numpy as np

from volumential.mesh.lagrange import evaluate_lagrange_basis_1d_all
from volumential.tables.identity.legendre import accurate_gauss_rule
from volumential.tables.windowed_rke._profiles import (
    RKEParameterRangeError,
    _real_parameter_unit_kernel,
    _require_dimension,
    _require_integer,
)
from volumential.tables.windowed_rke._reduced_powers import (
    EXTENT_MARGIN,
    REDUCED_POWERS,
    PowerSet,
    box_integrals,
    reduced_degree,
    reduced_power_peaks,
)
from volumential.tables.windowed_rke._unwindowed import (
    _entry_targets,
    _unit_skeleton,
)
from volumential.tables.windowed_rke._unwindowed_rule import (
    MAX_UNWINDOWED_TERMS,
    _coefficient_sizes,
    _require_kernel_type,
    _require_positive_real,
)


if TYPE_CHECKING:
    from collections.abc import Mapping


#: Lowest and highest order per dimension at which the estimate was measured.
UNWINDOWED_PER_TARGET_ORDERS: Mapping[int, tuple[int, int]] = MappingProxyType(
    {2: (2, 12), 3: (2, 6)}
)

#: Largest ``theta`` at which the estimate was measured.
UNWINDOWED_PER_TARGET_MAX_THETA = 32.0

#: Smallest tolerance.  The stored targets are those that this one needs.
UNWINDOWED_PER_TARGET_SMALLEST_TOLERANCE = 1.0e-10

#: Factor between the estimate and the tolerance.  It is measured, not proved:
#: against a separate quadrature of the kernel, errors of tables were at most 0.39
#: times the estimate in 2688 tables, and those of one target at most 0.55 times its
#: own where that is above 1e-13.  They cover the orders above, ``theta`` from 0.01
#: to the largest one and tolerances from 1e-10 to 1e-6.
UNWINDOWED_PER_TARGET_SAFETY_FACTOR = 2.0

#: Above this tolerance the choice is that for this tolerance.
_LOOSEST_TOLERANCE = 1.0e-4

#: Below this ``theta`` the estimates are those at it, which are larger.
_SMALLEST_THETA = 1.0e-3

_UNIT_ROUNDOFF = 2.0**-53

#: Error of the stored table of ``1/r`` or ``log r``, over the integral of its size.
_STORED_ERROR = 2.0e-13

#: Gauss orders the rule may choose.
_ORDERS = MappingProxyType({
    2: (8, 12, 16, 20, 24, 28, 32, 40, 48, 56, 64, 80, 96, 112, 128, 160, 192),
    3: (8, 12, 16, 20, 24, 28, 32, 40, 48, 56, 64, 80, 96, 112, 128),
})

#: The second stored set, with more taken out, is for this order and higher ones.
_SECOND_SET_ORDER = 20

#: Sums of ``|j|^(-2p-2)`` over the nonzero integer vectors, ``p = 1, ..., 6``.
_LATTICE_SUMS = MappingProxyType({
    2: (6.027, 4.659, 4.281, 4.132, 4.064, 4.032),
    3: (16.53, 8.402, 6.946, 6.426, 6.202, 6.098),
})


@dataclass(frozen=True, eq=False)
class UnwindowedPerTargetChoice:
    """Settings per target of a near-field table, with the errors estimated for them.

    ``positions``
        targets as rows, on the unit source box.  They are those of the symmetry
        reduced table: every other one is an image of one of them.
    ``p_star``
        number of stored power terms per target; 0 for plain Gauss quadrature.  All
        targets with terms have the same number and the same order.
    ``smooth_quad_order``
        Gauss nodes per axis per target.
    ``quadrature_estimates``, ``rounding_estimates``
        the two parts of the estimated error per target, relative to the largest
        entry of the table.  They are estimates and not bounds.
    ``safety_factor``
        ``UNWINDOWED_PER_TARGET_SAFETY_FACTOR``.  The estimate times this factor is
        at most the requested tolerance.
    """

    dim: int
    kernel_type: str
    q_order: int
    theta: float
    tolerance: float
    positions: np.ndarray
    p_star: np.ndarray
    smooth_quad_order: np.ndarray
    quadrature_estimates: np.ndarray
    rounding_estimates: np.ndarray
    safety_factor: float = UNWINDOWED_PER_TARGET_SAFETY_FACTOR

    @property
    def a_priori_estimate(self) -> float:
        """The largest estimated error of a target."""
        return float(np.max(self.quadrature_estimates + self.rounding_estimates))

    @property
    def groups(self) -> tuple[tuple[int, int, int], ...]:
        """``(p_star, smooth_quad_order, number of targets)`` of each setting."""
        pairs = np.stack([self.p_star, self.smooth_quad_order])
        settings, counts = np.unique(pairs, axis=1, return_counts=True)
        return tuple(
            (int(p), int(n), int(c))
            for p, n, c in zip(*settings, counts, strict=True)
        )


# {{{ numbers of the source modes and the kernel


def unit_nodes(q_order: int) -> np.ndarray:
    """The Gauss nodes of the source modes on ``[0, 1]``."""
    return 0.5 * (1.0 + accurate_gauss_rule(q_order)[0])


@dataclass(frozen=True)
class _ModeNumbers:
    """Chebyshev bound, largest value and largest integral of a source mode."""

    chebyshev: float
    peak: float
    integral: float


@lru_cache(maxsize=64)
def _mode_numbers(dim: int, q_order: int) -> _ModeNumbers:
    nodes = unit_nodes(q_order)
    count = 4 * q_order
    angles = (np.arange(count) + 0.5) * np.pi / count
    values = evaluate_lagrange_basis_1d_all(nodes, 0.5 * (1.0 + np.cos(angles)))
    transform = np.cos(np.outer(np.arange(q_order), angles)) * 2.0 / count
    transform[0] *= 0.5
    coefficients = values @ transform.T
    fine = (np.arange(2000) + 0.5) / 2000
    sizes = np.abs(evaluate_lagrange_basis_1d_all(nodes, fine))
    return _ModeNumbers(
        float(np.max(np.sum(np.abs(coefficients), axis=1))) ** dim,
        float(np.max(sizes)) ** dim,
        float(np.max(np.mean(sizes, axis=1))) ** dim,
    )


def _farthest(positions: np.ndarray) -> np.ndarray:
    """Distance from each target to the farthest point of the box."""
    far = np.maximum(np.abs(positions), np.abs(positions - 1.0))
    return np.sqrt(np.sum(far * far, axis=1))


@lru_cache(maxsize=4096)
def scaled_size(dim: int, kernel_type: str, q_order: int, theta: float) -> float:
    """``theta^2`` times the largest entry of the most central target.

    It is at most ``theta^2 S``, and its quadrature is good to a few digits.
    """
    nodes = unit_nodes(q_order)
    center = nodes[np.argmin(np.abs(nodes - 0.5))]
    kernel = _real_parameter_unit_kernel(dim, kernel_type, theta)[2]
    values = box_integrals(
        nodes,
        np.full(dim, center),
        lambda r: np.asarray(kernel(r))[None],
        tangential=8,
        radial=20,
    )
    return theta * theta * float(np.max(np.abs(values)))


def _leading_term_integrals(
    dim: int, modes: _ModeNumbers, farthest: float
) -> tuple[float, float]:
    """Upper bounds of the integrals of ``|g_0|`` and ``|g_0'|`` times a mode.

    A mode of size at most ``peak`` and integral ``integral`` does most in a ball
    about the target, with that size inside and 0 outside.
    """
    volume = modes.integral / modes.peak
    if dim == 3:
        radius = (volume / (4.0 / 3.0 * math.pi)) ** (1.0 / 3.0)
        return (
            2.0 * math.pi * radius**2 * modes.peak,
            4.0 * math.pi * radius * modes.peak,
        )
    radius = min(1.0, math.sqrt(volume / math.pi))
    near = math.pi * radius**2 * (0.5 - math.log(radius)) * modes.peak
    return (
        near + modes.integral * math.log(max(farthest, 1.0)),
        2.0 * math.pi * radius * modes.peak,
    )


# }}}


# {{{ the estimates


class _Estimates:
    """The two estimates for one kernel, order and ``theta``."""

    def __init__(
        self, dim: int, kernel_type: str, q_order: int, theta: float
    ) -> None:
        theta = max(theta, _SMALLEST_THETA)
        self.dim = dim
        self.q_order = q_order
        self.theta = theta
        self.yukawa = kernel_type == "Yukawa"
        self.modes = _mode_numbers(dim, q_order)
        self.size = scaled_size(dim, kernel_type, q_order, theta)
        self.coefficients = _coefficient_sizes(dim, theta)

    def _wave(self, order: int) -> float:
        """The kernel's oscillation or decay along an axis, as for a smooth one."""
        k = 2 * order - self.q_order + 1
        amplitude = 0.25 if self.dim == 2 else self.theta / (4.0 * math.pi)
        exponent = k * math.log(self.theta / 4.0) - math.lgamma(k + 1.0)
        return self.theta**2 / self.size * amplitude * math.exp(min(exponent, 700.0))

    def split(self, order: int) -> np.ndarray:
        """Quadrature error with 1 to 6 terms, the same for every target."""
        k = 2 * order - self.q_order + 1
        tau = self.theta / (2.0 * k)
        res = np.full(MAX_UNWINDOWED_TERMS, math.inf)
        if tau >= 1.0:
            return res
        p = np.arange(1, MAX_UNWINDOWED_TERMS + 1)
        res = (
            self.modes.chebyshev
            * np.array(_LATTICE_SUMS[self.dim])
            * tau ** (2 * p + 2)
            / (self.size * (1.0 if self.yukawa else 1.0 - tau * tau))
        ) + self._wave(order)
        if self.dim == 2:
            # the polynomial that goes with log(D) must be integrated exactly
            res[2 * p - 2 > 2 * order - self.q_order] = math.inf
        return res

    def plain(self, order: int, targets: _Targets) -> np.ndarray:
        """Quadrature error with no terms, per target."""
        k = 2 * order - self.q_order + 1
        tau = self.theta / (2.0 * k)
        if tau >= 1.0:
            return np.full(targets.distance.size, math.inf)
        decay = k * (1.0 if self.yukawa else math.sqrt(1.0 - tau * tau))
        res = (
            self.modes.chebyshev * tau * tau / self.size
            * np.sum(np.exp(-decay * targets.log_rho), axis=0)
        )
        return res + self._wave(order) * self._attenuation(targets)

    def _attenuation(self, targets: _Targets) -> Any:
        return np.exp(-self.theta * targets.distance) if self.yukawa else 1.0

    def plain_rounding(self, targets: _Targets) -> np.ndarray:
        """Rounding with no terms: of the kernel, its phase and the distances."""
        size, slope = _leading_term_integrals(
            self.dim, self.modes, float(np.max(targets.farthest))
        )
        # next to the target the slope is largest; the nodes are at least this far
        slopes = np.minimum(
            slope,
            self.modes.integral
            / np.maximum(targets.distance, 1.0e-300) ** (self.dim - 1),
        )
        count = self.dim + 2 + self.theta * targets.farthest
        return (
            self.theta**2 / self.size * self.coefficients[0] * _UNIT_ROUNDOFF
            * self._attenuation(targets)
            * (count * size + math.sqrt(self.dim) * slopes)
        )

    def split_rounding(self, stored: PowerSet) -> np.ndarray:
        """Rounding and the stored tables' error with 1 to 6 terms of a set.

        The node nearest to the target does no harm here, since the singular term is
        taken out before the sum.
        """
        size, _ = _leading_term_integrals(
            self.dim, self.modes, stored.extent
        )
        count = self.dim + 2
        leading = self.coefficients[0] * size * (
            _STORED_ERROR
            + (count + self.theta * stored.extent) * _UNIT_ROUNDOFF
        )
        powers = np.array([
            2 * m - 1 if self.dim == 3 else 2 * m for m in REDUCED_POWERS
        ])
        # once in the stored value and once in the Gauss sum; the last part is that
        # of the distances, as the functions oscillate with up to N / 2 periods on D
        rest = (
            self.coefficients[1:MAX_UNWINDOWED_TERMS]
            * stored.extent**powers
            * reduced_power_peaks(self.dim, stored.degree)
            * self.modes.integral
            * (2 * count + math.sqrt(self.dim) * stored.degree)
            * _UNIT_ROUNDOFF
        )
        return (
            self.theta**2 / self.size
            * (leading + np.concatenate([[0.0], np.cumsum(rest)]))
        )


class _Targets:
    """What the estimates need of the target positions."""

    def __init__(self, positions: np.ndarray) -> None:
        self.positions = positions
        gap = np.maximum(np.maximum(positions - 1.0, -positions), 0.0)
        squared = np.sum(gap * gap, axis=1)
        self.distance = np.sqrt(squared)
        self.farthest = _farthest(positions)
        # the nearest singular point on the continuation of each axis
        height = np.sqrt(np.maximum(squared[:, None] - gap * gap, 0.0))
        z = 2.0 * (positions + 1j * height) - 1.0
        root = np.sqrt(z * z - 1.0)
        rho = np.maximum(np.abs(z + root), np.abs(z - root))
        self.log_rho = np.log(np.maximum(rho, 1.0)).T


@lru_cache(maxsize=32)
def _near_targets(dim: int, q_order: int) -> _Targets:
    return _Targets(_entry_targets(*_unit_skeleton(dim, q_order))[0])


# }}}


# {{{ the stored targets


@lru_cache(maxsize=32)
def stored_power_sets(dim: int, q_order: int) -> tuple[PowerSet, PowerSet]:
    """The two stored sets, which serve both kernels and every ``theta``.

    A target is in a set if, at an order of the set, it needs terms at some ``theta``
    up to the largest one at which this order is enough for the targets with terms.
    The errors grow with ``theta``, so the margin of one step of the scan (nine
    percent), and leaving rounding out, only add targets.

    At the lowest order almost every target would need terms.  Those that need none
    at the next order are left out, and wait for it: this takes a third off the
    storage and makes the extent smaller.
    """
    targets = _near_targets(dim, q_order)
    limit = (
        UNWINDOWED_PER_TARGET_SMALLEST_TOLERANCE
        / UNWINDOWED_PER_TARGET_SAFETY_FACTOR
    )
    scan = 2.0 ** (np.arange(42) / 8.0)  # from 1 to one step above 32
    orders = [n for n in _ORDERS[dim] if n > q_order]
    needed = {n: np.zeros(targets.distance.size, dtype=bool) for n in orders}
    for kernel_type in ("Yukawa", "Helmholtz"):
        estimates = [
            _Estimates(dim, kernel_type, q_order, float(theta)) for theta in scan
        ]
        for n in orders:
            enough = [
                i for i, e in enumerate(estimates) if np.min(e.split(n)) <= limit
            ]
            last = min(max(enough, default=0) + 1, scan.size - 1)
            for e in estimates[: last + 1]:
                needed[n] |= e.plain(n, targets) > limit
    res = []
    second = orders.index(_SECOND_SET_ORDER)
    for first, chosen in (
        (orders[0], orders[1:max(second, 2)]),
        (_SECOND_SET_ORDER, orders[second:]),
    ):
        stored = np.logical_or.reduce([needed[n] for n in chosen])
        stored.setflags(write=False)
        extent = EXTENT_MARGIN * float(np.max(targets.farthest[stored]))
        res.append(PowerSet(first, reduced_degree(q_order, first), extent, stored))
    return res[0], res[1]


def set_for_order(dim: int, q_order: int, order: int) -> PowerSet:
    """The stored set that serves a Gauss order."""
    first, second = stored_power_sets(dim, q_order)
    return first if order < second.lowest_order else second


# }}}


# {{{ the choice


def _choose(
    dim: int,
    kernel_type: str,
    q_order: int,
    theta: float,
    tolerance: float,
) -> UnwindowedPerTargetChoice | None:
    """For each target the lowest order that is enough, without terms if possible."""
    limit = min(tolerance, _LOOSEST_TOLERANCE) / UNWINDOWED_PER_TARGET_SAFETY_FACTOR
    targets = _near_targets(dim, q_order)
    estimates = _Estimates(dim, kernel_type, q_order, theta)
    count = targets.distance.size
    terms, order = np.zeros(count, dtype=int), np.zeros(count, dtype=int)
    quadrature, rounding = np.full(count, math.inf), np.zeros(count)
    open_ = np.ones(count, dtype=bool)
    plain_rounding = estimates.plain_rounding(targets)
    split_done = False
    for n in (n for n in _ORDERS[dim] if n > q_order):
        plain = estimates.plain(n, targets)
        done = open_ & (plain + plain_rounding <= limit)
        order[done] = n
        quadrature[done], rounding[done] = plain[done], plain_rounding[done]
        open_ &= ~done
        if not open_.any():
            break
        if split_done:
            continue
        stored = set_for_order(dim, q_order, n)
        split, split_rounding = estimates.split(n), estimates.split_rounding(stored)
        best = int(np.argmin(split + split_rounding))
        if split[best] + split_rounding[best] <= limit:
            split_done = True
            # one that is not stored waits for an order at which it needs no terms:
            # at the lowest order the next one, by the choice of the sets
            done = open_ & stored.stored
            terms[done], order[done] = best + 1, n
            quadrature[done], rounding[done] = split[best], split_rounding[best]
            open_ &= ~done
            if not open_.any():
                break
    if open_.any():
        return None
    for array in (terms, order, quadrature, rounding, targets.positions):
        array.setflags(write=False)
    return UnwindowedPerTargetChoice(
        dim,
        kernel_type,
        q_order,
        theta,
        tolerance,
        targets.positions,
        terms,
        order,
        quadrature,
        rounding,
    )


def choose_unwindowed_per_target_parameters(
    dim: int, kernel_type: str, q_order: int, theta: float, tolerance: float
) -> UnwindowedPerTargetChoice:
    """Power terms and Gauss order for every target of an unwindowed table.

    Each target gets the lowest order at which its estimated error times
    ``UNWINDOWED_PER_TARGET_SAFETY_FACTOR`` is at most *tolerance*: with no terms if
    that is enough, else with the number of terms of smallest estimate.  Nothing is
    assembled.  This is the choice of
    :func:`~volumential.tables.windowed_rke.assemble_unwindowed_per_target_table`.

    :arg dim: 2 or 3.
    :arg kernel_type: ``"Helmholtz"`` or ``"Yukawa"``.
    :arg q_order: order of the source modes, in ``UNWINDOWED_PER_TARGET_ORDERS``.
    :arg theta: absolute value of the kernel's parameter times the box width, at most
        ``UNWINDOWED_PER_TARGET_MAX_THETA``.
    :arg tolerance: requested error relative to the largest entry of the table, at
        least ``UNWINDOWED_PER_TARGET_SMALLEST_TOLERANCE``.
    :raises ValueError: for a *dim*, *q_order*, *theta* or *tolerance* that is not a
        finite positive number of the right type.
    :raises NotImplementedError: for another kernel.
    :raises RKEParameterRangeError: outside the range where the estimate was
        measured.  The message names the limit.
    """
    dim = _require_dimension(dim)
    kernel_type = _require_kernel_type(kernel_type)
    q_order = _require_integer("q_order", q_order, minimum=1)
    theta = _require_positive_real("theta", theta)
    tolerance = _require_positive_real("tolerance", tolerance)
    if tolerance < UNWINDOWED_PER_TARGET_SMALLEST_TOLERANCE:
        raise RKEParameterRangeError(
            f"tolerance {tolerance:.1e} is below "
            f"{UNWINDOWED_PER_TARGET_SMALLEST_TOLERANCE:.0e}, the smallest one that "
            "the per-target settings were measured for"
        )
    lowest, highest = UNWINDOWED_PER_TARGET_ORDERS[dim]
    if not lowest <= q_order <= highest:
        raise RKEParameterRangeError(
            f"the per-target settings were measured at orders {lowest} to {highest} "
            f"in {dim}D, not at order {q_order}"
        )
    if theta > UNWINDOWED_PER_TARGET_MAX_THETA:
        raise RKEParameterRangeError(
            f"theta = {theta:g} exceeds {UNWINDOWED_PER_TARGET_MAX_THETA:g}, the "
            "largest one at which the per-target settings were measured: use a "
            "smaller box"
        )
    choice = _choose(dim, kernel_type, q_order, theta, tolerance)
    if choice is None:
        raise RKEParameterRangeError(
            f"no Gauss order up to {_ORDERS[dim][-1]} should give {tolerance:.1e} "
            f"for {kernel_type} at order {q_order} and theta = {theta:g} in {dim}D: "
            "use a smaller box or a looser tolerance"
        )
    return choice


# }}}


# vim: foldmethod=marker
