# SPDX-License-Identifier: MIT
r"""An a-priori error estimate for unwindowed tables, and the settings it chooses.

A table assembled from ``p`` stored powers of the distance and a remainder
integrated with ``n`` Gauss nodes per axis is off by three parts.  Relative to the
largest entry ``S`` of the table, with ``q`` the order of the source modes, ``c_m``
the coefficients of the powers, ``M_m`` the largest entry of the table of power
``m`` and ``kappa = sum_{m < p} |c_m| M_m / S`` the cancellation::

    stored tables   F
    rounding        C min(max(q, 4), 6) (1 + kappa)
    quadrature      |c_p| exp(g_p) / S (n - s_0 - s_1 q - s_2 p)^(-2p-2)

The last part is that of the first power left in the remainder.  ``S`` is taken as
the integral of the kernel over a ball of radius ``a q^-b`` about the target, and
``M_m`` for ``m >= 1`` as that of one source node seen from the farthest target.

The form is derived, the numbers ``F``, ``C``, ``g``, ``s``, ``a`` and ``b`` are
fitted.  So their sum is an estimate and **not a bound**.  What was measured is how
far errors exceed it: see ``UNWINDOWED_SAFETY_FACTOR``.
"""

from __future__ import annotations

import math
import numbers
from dataclasses import dataclass
from functools import lru_cache
from types import MappingProxyType
from typing import TYPE_CHECKING, Any

import numpy as np
from scipy import special

from volumential.tables.identity.legendre import accurate_gauss_rule
from volumential.tables.identity.polyharmonic import HIGHEST_POWER
from volumential.tables.windowed_rke._profiles import (
    RKEParameterRangeError,
    _require_dimension,
    _require_integer,
)


if TYPE_CHECKING:
    from collections.abc import Mapping


#: Largest number of stored terms: the identity tables go up to
#: :data:`~volumential.tables.identity.polyharmonic.HIGHEST_POWER`.
MAX_UNWINDOWED_TERMS = HIGHEST_POWER // 2 + 1

#: ``(tolerance, largest theta)`` per dimension: up to that ``theta`` tables were
#: compared with ones from the windowed assembly at a raised order, and in 2D with
#: Duffy quadrature, at orders 3 and 4 and in 2D also 8.
UNWINDOWED_THETA_LIMITS: Mapping[int, tuple[tuple[float, float], ...]] = (
    MappingProxyType({
        2: ((1.0e-12, 2.0), (1.0e-10, 8.0), (1.0e-8, 16.0)),
        3: ((1.0e-12, 2.0), (1.0e-10, 8.0), (1.0e-8, 16.0)),
    })
)

#: Lowest and highest order per dimension at which the estimate was measured.
UNWINDOWED_RULE_ORDERS: Mapping[int, tuple[int, int]] = MappingProxyType(
    {2: (2, 8), 3: (2, 6)}
)

#: Largest ``theta`` at which the estimate was measured.
UNWINDOWED_RULE_MAX_THETA = 10.0

#: Smallest tolerance the stored tables allow for.
UNWINDOWED_SMALLEST_TOLERANCE = 1.0e-12

#: Factor between the estimate and the tolerance in
#: :func:`choose_unwindowed_parameters`.  It is measured, not proved: against
#: windowed tables at order 48, errors were at most 1.85 times the estimate in
#: 74449 settings with an estimate up to 5e-5, over ``UNWINDOWED_RULE_ORDERS`` and
#: ``theta`` up to ``UNWINDOWED_RULE_MAX_THETA``.  Outside that range the
#: ratio exceeded 2: it was 2.5 at order 1, and 2.7 at order 3 and ``theta = 16``.
UNWINDOWED_SAFETY_FACTOR = 2.0

#: Above this tolerance the choice is that for this tolerance: the estimate was not
#: measured at larger errors.
_LOOSEST_TOLERANCE = 1.0e-4

#: The stored tables' error, and the rounding error per unit of ``1 + kappa`` and of
#: ``min(max(q, 4), 6)``.
_STORED_ERROR = 2.0e-13
_ROUNDING = 5.0e-16

#: ``a, b`` of the ball radius ``a q^-b``.
_BALL = MappingProxyType({2: (0.6529, 0.8891), 3: (0.7726, 0.9284)})

#: ``g_1, ..., g_6`` and ``s_0, s_1, s_2`` of the quadrature part.
_QUADRATURE = MappingProxyType({
    2: (
        (-0.8066, -1.181, -0.8143, -0.3341, 0.3747, 1.368),
        (-0.9207, 0.3891, 0.5198),
    ),
    3: (
        (0.3977, -0.7487, -0.5721, 0.1956, 1.64, 3.155),
        (-1.334, 0.2524, 0.531),
    ),
})

#: Gauss orders the rule may choose.
_RULE_ORDERS = MappingProxyType({
    2: (*range(2, 21), 22, 24, 28, 32, 40, 48, 56, 64, 80),
    3: (*range(2, 21), 22, 24, 28, 32, 40, 48, 56),
})


@dataclass(frozen=True)
class UnwindowedChoice:
    """Settings of an unwindowed assembly with the error estimated for them.

    ``p_star``
        number of stored power terms.
    ``smooth_quad_order``
        Gauss nodes per axis for the remainder.
    ``a_priori_estimate``
        estimated error relative to the largest entry of the table.  It is an
        estimate and not a bound.
    ``safety_factor``
        ``UNWINDOWED_SAFETY_FACTOR``.  The estimate times this factor is at most the
        requested tolerance.
    """

    p_star: int
    smooth_quad_order: int
    a_priori_estimate: float
    safety_factor: float = UNWINDOWED_SAFETY_FACTOR


# {{{ validation


def _require_positive_real(name: str, value: Any) -> float:
    """*value* as a float; strings, booleans, complex numbers and arrays are not."""
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, numbers.Real):
        raise ValueError(
            f"{name} must be a real number, got {value!r} of type "
            f"{type(value).__name__}"
        )
    try:
        res = float(value)
    except OverflowError:  # an integer above the largest float
        res = math.inf
    if not (math.isfinite(res) and res > 0.0):
        raise ValueError(f"{name} must be finite and positive, got {value!r}")
    return res


def _require_kernel_type(kernel_type: Any) -> str:
    if not (
        isinstance(kernel_type, str) and kernel_type in ("Helmholtz", "Yukawa")
    ):
        raise NotImplementedError(
            "unwindowed RKE assembly supports Helmholtz and Yukawa, got "
            f"{kernel_type!r}"
        )
    return kernel_type


def _require_rule_range(dim: int, q_order: int, theta: float) -> None:
    lowest, highest = UNWINDOWED_RULE_ORDERS[dim]
    if not lowest <= q_order <= highest:
        raise RKEParameterRangeError(
            f"the error estimate was measured at orders {lowest} to {highest} in "
            f"{dim}D, not at order {q_order}"
        )
    if theta > UNWINDOWED_RULE_MAX_THETA:
        raise RKEParameterRangeError(
            f"theta = {theta:g} exceeds {UNWINDOWED_RULE_MAX_THETA:g}, the largest "
            "one at which the error estimate was measured: use a smaller box or the "
            "windowed assembly"
        )


def unwindowed_theta_limit(dim: int, tolerance: float) -> float:
    """Largest ``|parameter| * b`` assembled at *tolerance*; 0 if none is.

    Read from ``UNWINDOWED_THETA_LIMITS``.
    """
    dim = _require_dimension(dim)
    tolerance = _require_positive_real("tolerance", tolerance)
    return max(
        (limit for tol, limit in UNWINDOWED_THETA_LIMITS[dim] if tol <= tolerance),
        default=0.0,
    )


# }}}


# {{{ the estimate


def _largest_entry(dim: int, kernel_type: str, theta: float, q_order: int) -> float:
    """The kernel's integral over a ball about the target, for the unit box."""
    a, b = _BALL[dim]
    radius = a * q_order**-b
    x, w = accurate_gauss_rule(32)
    # r = radius s^2, which removes the logarithm's singularity at the target
    s, w = 0.5 * (1.0 + x), 0.5 * w
    t = s * s
    # the Hankel function is not finite at the smallest floats
    z = np.maximum(theta * radius * t, 1.0e-290)
    yukawa = kernel_type == "Yukawa"
    if dim == 3:
        kernel = np.exp(-z if yukawa else 1j * z)
    else:
        kernel = special.k0(z) if yukawa else 0.5j * np.pi * special.hankel1(0, z)
    return float(radius**2 * abs(np.sum(w * 2.0 * s * t * kernel)))


@lru_cache(maxsize=256)
def _largest_term_entries(dim: int, q_order: int) -> tuple[float, ...]:
    """Estimated largest entry of each stored table, on the unit box."""
    a, b = _BALL[dim]
    radius = a * q_order**-b
    first = (
        2.0 * math.pi * radius**2
        if dim == 3
        else abs(math.pi * radius**2 * (math.log(radius) - 0.5))
    )
    x, w = accurate_gauss_rule(q_order)
    x, w = 0.5 * (1.0 + x), 0.5 * w
    # the farthest target, in a neighbor of twice the width
    distance = math.sqrt(dim) * (1.0 + 2.0 * x[-1] - x)
    log = np.log(distance) if dim == 2 else 1.0 / distance
    return (
        first,
        *(
            float(np.max(w**dim * distance ** (2 * m) * log))
            for m in range(1, MAX_UNWINDOWED_TERMS)
        ),
    )


def _coefficient_sizes(dim: int, theta: float) -> np.ndarray:
    """``|c_m|`` for ``m <= MAX_UNWINDOWED_TERMS``."""
    count = MAX_UNWINDOWED_TERMS + 1
    if dim == 2:
        ratios = [1.0 / (4**m * math.factorial(m) ** 2) for m in range(count)]
        return np.array(ratios) * theta ** (2 * np.arange(count)) / (2.0 * np.pi)
    ratios = [1.0 / math.factorial(2 * m) for m in range(count)]
    return np.array(ratios) * theta ** (2 * np.arange(count)) / (4.0 * np.pi)


def _lowest_order(q_order: int, p: int) -> int:
    """Below this a Gauss rule misses smooth parts the estimate leaves out."""
    return p + (q_order + 1) // 2


def _estimate_parts(
    dim: int, kernel_type: str, q_order: int, theta: float
) -> tuple[np.ndarray, np.ndarray]:
    """Per number of terms, the part without ``n`` and the factor on the power."""
    largest = _largest_entry(dim, kernel_type, theta, q_order)
    sizes = _coefficient_sizes(dim, theta) / largest
    kappa = np.cumsum(sizes[:-1] * np.array(_largest_term_entries(dim, q_order)))
    fixed = _STORED_ERROR + _ROUNDING * min(max(q_order, 4), 6) * (1.0 + kappa)
    return fixed, sizes[1:] * np.exp(_QUADRATURE[dim][0])


def _quadrature_decay(dim: int, q_order: int, p: int, order: int) -> float:
    s0, s1, s2 = _QUADRATURE[dim][1]
    return float((order - s0 - s1 * q_order - s2 * p) ** (-2 * p - 2))


def unwindowed_a_priori_estimate(
    dim: int,
    kernel_type: str,
    q_order: int,
    theta: float,
    p_star: int,
    smooth_quad_order: int,
) -> float:
    """Estimated error of an unwindowed table, relative to its largest entry.

    Nothing is assembled.  The arguments are those of
    :func:`choose_unwindowed_parameters` and the two settings that it returns.  The
    value is infinite where *smooth_quad_order* is too low for the source modes.

    It is an estimate, not a bound: see ``UNWINDOWED_SAFETY_FACTOR``.

    :raises RKEParameterRangeError: outside the orders and ``theta`` at which the
        estimate was measured.
    """
    dim = _require_dimension(dim)
    kernel_type = _require_kernel_type(kernel_type)
    q_order = _require_integer("q_order", q_order, minimum=1)
    theta = _require_positive_real("theta", theta)
    p = _require_integer("p_star", p_star, minimum=1)
    if p > MAX_UNWINDOWED_TERMS:
        raise ValueError(
            f"p_star must be at most {MAX_UNWINDOWED_TERMS}, got {p_star!r}"
        )
    order = _require_integer("smooth_quad_order", smooth_quad_order, minimum=1)
    _require_rule_range(dim, q_order, theta)
    if order < _lowest_order(q_order, p):
        return math.inf
    fixed, factor = _estimate_parts(dim, kernel_type, q_order, theta)
    return float(
        fixed[p - 1] + factor[p - 1] * _quadrature_decay(dim, q_order, p, order)
    )


# }}}


# {{{ the choice


def _search(
    dim: int, kernel_type: str, q_order: int, theta: float, tolerance: float
) -> UnwindowedChoice | None:
    """The lowest order that meets *tolerance*, with the fewest terms for it."""
    fixed, factor = _estimate_parts(dim, kernel_type, q_order, theta)
    for order in _RULE_ORDERS[dim]:
        for p in range(1, MAX_UNWINDOWED_TERMS + 1):
            if order < _lowest_order(q_order, p):
                break
            estimate = float(
                fixed[p - 1]
                + factor[p - 1] * _quadrature_decay(dim, q_order, p, order)
            )
            if UNWINDOWED_SAFETY_FACTOR * estimate <= tolerance:
                return UnwindowedChoice(p, order, estimate)
    return None


def _largest_theta(
    dim: int, kernel_type: str, q_order: int, tolerance: float, above: float
) -> float:
    """Largest ``theta`` below *above* with a choice, to two digits; 0 if none."""
    lower, upper = 0.0, above
    while upper - lower > 0.005 * above:
        middle = 0.5 * (lower + upper)
        if _search(dim, kernel_type, q_order, middle, tolerance) is None:
            upper = middle
        else:
            lower = middle
    return lower


def choose_unwindowed_parameters(
    dim: int, kernel_type: str, q_order: int, theta: float, tolerance: float
) -> UnwindowedChoice:
    """Number of power terms and remainder order for an unwindowed table.

    The lowest Gauss order, and for it the fewest terms, whose
    :func:`unwindowed_a_priori_estimate` times ``UNWINDOWED_SAFETY_FACTOR`` is
    at most *tolerance*.  Nothing is assembled.
    :func:`~volumential.tables.windowed_rke.assemble_unwindowed_parameterized_table`
    uses it where the caller gives neither setting.

    :arg dim: 2 or 3.
    :arg kernel_type: ``"Helmholtz"`` or ``"Yukawa"``.
    :arg q_order: order of the source modes, in ``UNWINDOWED_RULE_ORDERS``.
    :arg theta: absolute value of the kernel's parameter times the box width.
    :arg tolerance: requested error relative to the largest entry of the table, at
        least ``UNWINDOWED_SMALLEST_TOLERANCE``.
    :raises ValueError: for a *dim*, *q_order*, *theta* or *tolerance* that is not a
        finite positive number of the right type.
    :raises NotImplementedError: for another kernel.
    :raises RKEParameterRangeError: where the estimate was not measured, or no
        setting meets *tolerance*.  The message names the limit.
    """
    dim = _require_dimension(dim)
    kernel_type = _require_kernel_type(kernel_type)
    q_order = _require_integer("q_order", q_order, minimum=1)
    theta = _require_positive_real("theta", theta)
    tolerance = _require_positive_real("tolerance", tolerance)
    if tolerance < UNWINDOWED_SMALLEST_TOLERANCE:
        raise RKEParameterRangeError(
            f"tolerance {tolerance:.1e} is below "
            f"{UNWINDOWED_SMALLEST_TOLERANCE:.0e}, the smallest one that the stored "
            "tables allow for"
        )
    _require_rule_range(dim, q_order, theta)
    limit = unwindowed_theta_limit(dim, tolerance)
    choice = None
    if theta <= limit:
        choice = _search(
            dim, kernel_type, q_order, theta, min(tolerance, _LOOSEST_TOLERANCE)
        )
    if choice is None:
        if theta > limit and _search(dim, kernel_type, q_order, limit, tolerance):
            largest = limit
        else:
            largest = _largest_theta(
                dim, kernel_type, q_order, tolerance, min(theta, limit)
            )
        raise RKEParameterRangeError(
            f"theta = {theta:g} exceeds {largest:.3g}, the largest one with a "
            f"setting that should give {tolerance:.1e} for {kernel_type} at order "
            f"{q_order} in {dim}D: use a smaller box, a looser tolerance or the "
            "windowed assembly"
        )
    return choice


# }}}


# vim: foldmethod=marker
