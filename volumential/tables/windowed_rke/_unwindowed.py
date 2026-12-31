# SPDX-License-Identifier: MIT
r"""Helmholtz and Yukawa tables from pure powers of the distance, with no window.

With ``zeta = theta^2`` for Yukawa and ``-theta^2`` for Helmholtz, on the unit box::

    3D:  G(r) = 1/(4 pi) sum_{m < p} zeta^m / (2 m)! r^(2m-1) + R(r)
    2D:  G(r) = -1/(2 pi) sum_{m < p} zeta^m / (4^m m!^2) r^(2m) log r + R(r)

The sums hold the first ``p`` terms of the kernel that are not smooth at the
target.  ``R`` is *defined* as the difference, so nothing is truncated.  Its
smooth part, the even powers of ``r``, needs no stored table: Gauss quadrature
integrates it with the rest of ``R``.

The parameter and the box width ``b`` enter through ``theta = |parameter| b``
alone.  On a box of width ``b`` the term ``r^(2m) log r`` is ``b^(2m)`` times
``r^(2m) log r + r^(2m) log b`` of the unit box; written in ``theta`` the second
part is a smooth one and is in ``R``.
"""

from __future__ import annotations

import hashlib
import math
import warnings
from pathlib import Path
from typing import TYPE_CHECKING, Any, NamedTuple

import numpy as np

from volumential.tables.identity.layout import (
    IDENTITY_GENERATOR_REVISION,
    build_identity_table,
)
from volumential.tables.identity.legendre import accurate_gauss_rule
from volumential.tables.windowed_rke._assembly import (
    _finalize_assembled_table,
    _load_channel_data,
    _smooth_remainder_entry_values,
    _store_channel_data,
)
from volumential.tables.windowed_rke._profiles import (
    _EULER_GAMMA,
    WINDOW_COVERAGE_RELATIVE_TOLERANCE,
    RKEParameterRangeError,
    RKEQuadratureError,
    RKEWindowConditioningError,
    _box_extent,
    _RadialProfile,
    _real_parameter_unit_kernel,
    _require_dim_q_order,
    _require_dimension,
    _require_finite_positive,
    _require_integer,
)
from volumential.tables.windowed_rke._unwindowed_rule import (
    MAX_UNWINDOWED_TERMS,
    UNWINDOWED_SAFETY_FACTOR,
    UnwindowedChoice,
    _require_kernel_type,
    choose_unwindowed_parameters,
    unwindowed_a_priori_estimate,
    unwindowed_theta_limit,
)


if TYPE_CHECKING:
    import pathlib
    from collections.abc import Mapping

    from volumential.tables.table import NearFieldInteractionTable


_POWER_CACHE_FORMAT_VERSION = 1

#: Below this ``|parameter| r`` the remainder is summed as a series.
_SERIES_SWITCH = 1.0

#: Radii evaluated at a time.
_PROFILE_BLOCK = 8192

#: Remainder orders the automatic choice tries.
_ORDER_LADDER = (
    8, 10, 12, 14, 16, 20, 24, 28, 32, 40, 48, 56, 64, 80, 96, 112,
)

#: ``method`` in the certificate.
UNWINDOWED_PROVENANCE_METHOD = "unwindowed_rke"

#: ``(largest theta, terms)``: the number of stored terms where the caller gives an
#: order, or the a-priori rule has no answer.
_AUTOMATIC_TERMS = ((2.0, 5), (4.0, 4), (math.inf, 3))

#: Relative error at small ``theta``, which is that of the stored tables (1.2e-13
#: at most, in a few entries of the 3D tables of order 4 and 5), and the rounding
#: error of an entry per unit of ``condition_number``.
_ROUNDING_FLOOR = 2.0e-13
_ROUNDING_PER_CONDITION = 1.5e-15

#: Factor on the estimates where the caller departs from the automatic choices,
#: for which they were set: with other numbers of terms an entry was off by up to
#: 2.6e-15 per unit of ``condition_number``, and with one stored term the error of a
#: given order was up to 1.3 times the change to the next one compared.
_CALLER_MARGIN = 2.0

#: Targets at most this far from the source box, in box widths, decide the
#: remainder order: the remainder is least smooth at the target.
_PROBE_DISTANCE = 0.1


# {{{ expansion terms


def _require_terms(p_star: Any) -> int:
    p = _require_integer("p_star", p_star, minimum=1)
    if p > MAX_UNWINDOWED_TERMS:
        raise ValueError(
            f"p_star must be at most {MAX_UNWINDOWED_TERMS}, the number of terms "
            f"with an identity table, got {p_star!r}"
        )
    return p


def _squared_parameter(kernel_type: str, theta: float) -> float:
    _require_kernel_type(kernel_type)
    return theta * theta if kernel_type == "Yukawa" else -theta * theta


def _term_name(dim: int, m: int) -> str:
    return f"PowerLog{2 * m}" if dim == 2 else f"Power{2 * m - 1}"


def _term_ratios(dim: int, count: int) -> np.ndarray:
    """``1/(2m)!`` in 3D and ``1/(4^m m!^2)`` in 2D, for ``m < count``."""
    if dim == 2:
        return np.array(
            [1.0 / (4**m * math.factorial(m) ** 2) for m in range(count)]
        )
    return np.array([1.0 / math.factorial(2 * m) for m in range(count)])


def unwindowed_coefficients(
    dim: int, kernel_type: str, theta: float, p_star: int
) -> np.ndarray:
    """Coefficients of ``r^(2m-1)`` (3D) or ``r^(2m) log r`` (2D), ``m < p_star``."""
    dim = _require_dimension(dim)
    zeta = _squared_parameter(kernel_type, float(theta))
    p = _require_integer("p_star", p_star, minimum=1)
    prefactor = -1.0 / (2.0 * np.pi) if dim == 2 else 1.0 / (4.0 * np.pi)
    return prefactor * _term_ratios(dim, p) * zeta ** np.arange(p)


def _horner(coefficients: np.ndarray, x: np.ndarray) -> np.ndarray:
    res = np.full(x.shape, coefficients[-1])
    for c in coefficients[-2::-1]:
        res = res * x + c
    return res


def unwindowed_remainder_profile(
    dim: int, kernel_type: str, theta: float, p_star: int
) -> _RadialProfile:
    r"""Radial profile of the kernel minus its first *p_star* singular terms.

    Where ``theta r`` is at most 1, a series in which the cancelling terms do not
    occur; elsewhere the difference itself, in 3D from ``expm1`` so that the
    leading ``1/r`` is never formed.  Finite at ``r = 0``.
    """
    dim = _require_dimension(dim)
    p = _require_integer("p_star", p_star, minimum=1)
    theta = _require_finite_positive("theta", theta)
    zeta = _squared_parameter(kernel_type, theta)
    yukawa = kernel_type == "Yukawa"
    _, _, kernel_radial = _real_parameter_unit_kernel(dim, kernel_type, theta)

    # the first omitted term is below 1e-20 of the first one kept at the switch
    count = p + 12
    ratios = _term_ratios(dim, count)
    m = np.arange(count)
    if dim == 2:
        prefactor = 1.0 / (2.0 * np.pi)
        harmonic = np.concatenate(([0.0], np.cumsum(1.0 / m[1:])))
        # log(w/2) + gamma for the kernel K_0(w r), w = theta or -i theta
        log_part = np.log(0.5 * theta) + _EULER_GAMMA - harmonic
        smooth = -ratios * (log_part if yukawa else log_part - 0.5j * np.pi)
    else:
        prefactor = 1.0 / (4.0 * np.pi)
        decay = theta if yukawa else -1j * theta
        smooth = -decay * ratios / (2 * m + 1)
    kept = np.where(m >= p, ratios, 0.0)
    switch = _SERIES_SWITCH / theta

    def series(r: np.ndarray) -> np.ndarray:
        x = zeta * (r * r)
        if dim == 2:
            safe_log = np.log(np.where(r > 0.0, r, 1.0))
            return prefactor * (_horner(smooth, x) - safe_log * _horner(kept, x))
        return prefactor * (
            _horner(smooth, x)
            + zeta * r * _horner(kept[1:], x)
        )

    def difference(r: np.ndarray) -> np.ndarray:
        x = zeta * (r * r)
        if dim == 2:
            return np.asarray(kernel_radial(r)) + prefactor * np.log(r) * _horner(
                ratios[:p], x
            )
        z = theta * r
        polynomial = x * _horner(ratios[1:p], x) if p > 1 else 0.0
        if yukawa:
            return prefactor * (np.expm1(-z) - polynomial) / r
        half = np.sin(0.5 * z)
        res = np.empty(r.shape, dtype=np.complex128)
        res.real = prefactor * (-2.0 * half * half - polynomial) / r
        res.imag = prefactor * np.sin(z) / r
        return res

    def remainder_radial(r):
        r_arr = np.asarray(r, dtype=np.float64)
        flat = np.atleast_1d(r_arr).ravel()
        res = np.empty(flat.shape, dtype=np.float64 if yukawa else np.complex128)
        # blocks whose intermediate arrays stay in the cache
        for start in range(0, flat.size, _PROFILE_BLOCK):
            block = slice(start, start + _PROFILE_BLOCK)
            radii = flat[block]
            small = np.flatnonzero(radii <= switch)
            if small.size < radii.size:
                res[block] = difference(np.maximum(radii, switch))
            if small.size:
                res[start + small] = series(radii[small])
        if r_arr.ndim == 0:
            return res[0].item()
        return res.reshape(r_arr.shape)

    return remainder_radial


# }}}


# {{{ stored term tables


def _power_term_cache_path(
    cache_path: str | pathlib.Path, dim: int, q_order: int, name: str
) -> Path:
    key = (
        f"v{_POWER_CACHE_FORMAT_VERSION}|g{IDENTITY_GENERATOR_REVISION}|"
        f"d{dim}|q{q_order}|{name}"
    )
    digest = hashlib.sha256(key.encode("ascii")).hexdigest()[:24]
    return Path(f"{cache_path}.powers") / f"term_{digest}.npz"


def _build_or_load_power_term(
    cache_path: str | pathlib.Path,
    base: NearFieldInteractionTable,
    entry_ids: np.ndarray,
    name: str,
    *,
    force_recompute: bool = False,
) -> np.ndarray:
    """The unit-box entries of the identity table *name*, cached on disk."""
    dim, q_order = int(base.dim), int(base.quad_order)
    fpath = _power_term_cache_path(cache_path, dim, q_order, name)
    if not force_recompute:
        saved = _load_channel_data(fpath, entry_ids, 1)
        if saved is not None:
            return saved[0]
    table, _ = build_identity_table(dim, name, q_order)
    ids, values = table.get_reduced_table_data()
    if not np.array_equal(ids, entry_ids):
        raise RuntimeError(f"the {name} table has other representatives")
    data = np.array(values, dtype=np.float64)[None, :]
    _store_channel_data(fpath, entry_ids, data)
    return data[0]


def _unit_skeleton(
    dim: int, q_order: int
) -> tuple[NearFieldInteractionTable, np.ndarray]:
    """An empty table on the unit box, and the entries it stores."""
    from sumpy.kernel import LaplaceKernel

    from volumential.tables.table import NearFieldInteractionTable

    base = NearFieldInteractionTable(
        dim=dim,
        quad_order=q_order,
        dtype=np.float64,
        sumpy_kernel=LaplaceKernel(dim),
        derive_kernel_func=False,
        source_box_extent=1.0,
        progress_bar=False,
    )
    # increasing, the order get_reduced_table_data gives
    ids = np.sort(np.asarray(base._get_invariant_entry_ids(), dtype=np.int64))
    return base, ids


def get_power_term_table(
    cache_path: str | pathlib.Path,
    dim: int,
    q_order: int,
    m: int,
    *,
    source_box_level: int = 0,
    root_extent: float = 1.0,
    force_recompute: bool = False,
) -> NearFieldInteractionTable:
    """The table of ``r^(2m-1)`` in 3D or ``r^(2m) log r`` in 2D for one box size.

    It is scaled from the cached table of the unit box.  In 2D the logarithm adds
    ``log b`` times the table of ``r^(2m)``, which is cached as well.
    """
    dim, q_order = _require_dim_q_order(dim, q_order)
    m = _require_integer("m", m, minimum=0)
    _require_terms(m + 1)
    level = _require_integer("source_box_level", source_box_level, minimum=0)
    extent = _box_extent(root_extent, level)
    base, entry_ids = _unit_skeleton(dim, q_order)
    values = _build_or_load_power_term(
        cache_path,
        base,
        entry_ids,
        _term_name(dim, m),
        force_recompute=force_recompute,
    )
    power = 2 * m + 2  # d + 2m - 1 in 3D, d + 2m in 2D
    if dim == 2 and extent != 1.0:
        values = values + math.log(extent) * _build_or_load_power_term(
            cache_path,
            base,
            entry_ids,
            f"Power{2 * m}",
            force_recompute=force_recompute,
        )
    return _finalize_assembled_table(
        base,
        entry_ids,
        extent**power * values,
        np.float64,
        source_box_extent=extent,
        source_box_level=level,
    )


# }}}


# {{{ assembly


def _automatic_terms(theta: float) -> int:
    for largest, p_star in _AUTOMATIC_TERMS:
        if theta <= largest:
            return p_star
    return _AUTOMATIC_TERMS[-1][1]


def _entry_targets(
    base: NearFieldInteractionTable, entry_ids: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """The targets of the entries, as rows, and the row of each entry."""
    n_pairs, n_q = int(base.n_pairs), int(base.n_q_points)
    rows, inverse = np.unique(
        (entry_ids // n_pairs) * n_q + (entry_ids % n_pairs) % n_q,
        return_inverse=True,
    )
    targets = np.array(
        [base.find_target_point(int(r % n_q), int(r // n_q)) for r in rows]
    )
    return targets, inverse


def _probe_positions(
    base: NearFieldInteractionTable, entry_ids: np.ndarray
) -> np.ndarray:
    """Positions of the entries whose target is in or next to the source box."""
    targets, inverse = _entry_targets(base, entry_ids)
    offset = targets - np.clip(targets, 0.0, 1.0)
    near = np.sum(offset * offset, axis=1) <= _PROBE_DISTANCE**2
    return np.flatnonzero(near[inverse])


def _choose_remainder_order(
    integrate: Any, scale: float, tolerance: float, first: int, repeats: int = 1
) -> tuple[int, float]:
    """Smallest order of the ladder that agrees with the ones before it.

    *integrate* gives the remainder's entries on the probe targets at an order.
    The returned estimate is the largest of the last *repeats* changes from one
    order to the next, not a bound.  A single change can be small by chance.
    """
    previous = None
    estimate = math.inf
    changes: list[float] = []
    order = first
    for order in (n for n in _ORDER_LADDER if n >= first):
        values = integrate(order)
        if previous is not None:
            changes.append(float(np.max(np.abs(values - previous))) / scale)
            estimate = max(changes[-repeats:])
            if len(changes) >= repeats and estimate <= tolerance:
                return order, estimate
        previous = values
    if not changes:
        raise RKEQuadratureError(
            f"the remainder needs an order above {order}, the highest one tried"
        )
    raise RKEQuadratureError(
        f"the remainder still changes by {estimate:.1e} at order {order}, not by at "
        f"most {tolerance:.1e}: use more terms, a smaller box or a looser tolerance"
    )


class _UnitValues(NamedTuple):
    """Unit-box entries at one remainder order."""

    order: int
    remainder: np.ndarray
    values: np.ndarray
    largest: float
    condition: float
    rounding: float
    quadrature: float = math.inf


class _UnitSplit:
    """The stored terms of a unit-box table and the remainder that is left."""

    def __init__(
        self,
        base: NearFieldInteractionTable,
        entry_ids: np.ndarray,
        terms: np.ndarray,
        coefficients: np.ndarray,
        profile: _RadialProfile,
        theta: float,
        tolerance: float,
        rounding_margin: float,
    ) -> None:
        self.base = base
        self.entry_ids = entry_ids
        self.terms = terms
        self.coefficients = coefficients
        self.profile = profile
        self.theta = theta
        self.tolerance = tolerance
        self.rounding_margin = rounding_margin
        self.term_sum = coefficients @ terms
        self.peaks = np.max(np.abs(coefficients[:, None] * terms), axis=1)

    def integrate(self, order: int, ids: np.ndarray) -> np.ndarray:
        """The remainder's entries *ids* with *order* Gauss nodes per axis."""
        return _smooth_remainder_entry_values(
            self.base,
            ids,
            self.profile,
            order,
            gauss_rule=accurate_gauss_rule,
            interpolate=False,
        )

    def assembled(self, order: int) -> _UnitValues:
        """All entries, or an error where rounding alone exceeds the tolerance."""
        remainder = self.integrate(order, self.entry_ids)
        values = remainder + self.term_sum
        if not np.all(np.isfinite(values)):
            raise RuntimeError("unwindowed assembly produced non-finite entries")
        largest = max(float(np.max(np.abs(values))), 1.0e-300)
        condition = float(
            (np.sum(self.peaks) + np.max(np.abs(remainder))) / largest
        )
        rounding = self.rounding_margin * (
            _ROUNDING_FLOOR + _ROUNDING_PER_CONDITION * condition
        )
        if rounding > self.tolerance:
            raise RKEWindowConditioningError(
                f"rounding of about {rounding:.1e} expected from "
                f"{self.coefficients.size} terms at theta = {self.theta:g} "
                f"(condition {condition:.1e}), above the requested "
                f"{self.tolerance:.1e}"
            )
        return _UnitValues(order, remainder, values, largest, condition, rounding)


def _assemble_chosen(
    split: _UnitSplit, probe: np.ndarray, order: int
) -> _UnitValues | None:
    """The table at the a-priori choice, or None if a higher order disagrees."""
    try:
        res = split.assembled(order)
    except RKEWindowConditioningError:
        return None
    higher = split.integrate(
        max(order + 2, -(-5 * order // 4)), split.entry_ids[probe]
    )
    change = float(np.max(np.abs(res.remainder[probe] - higher))) / res.largest
    if change + res.rounding > split.tolerance:
        return None
    return res._replace(quadrature=change)


def _assemble_searched(
    split: _UnitSplit, probe: np.ndarray, order: int, margin: float
) -> _UnitValues:
    """The table at the lowest order from *order* on where the remainder settles."""
    probe_ids = split.entry_ids[probe]
    # the largest probed entry, at a low order, is a scale for the choice below
    probed = split.integrate(16, probe_ids) + split.term_sum[probe]
    scale = max(float(np.max(np.abs(probed))), 1.0e-300)
    share = 0.25 * split.tolerance
    while True:
        order, change = _choose_remainder_order(
            lambda n: split.integrate(n, probe_ids),
            scale,
            share / margin,
            order,
            repeats=1 if margin == 1.0 else 2,
        )
        res = split.assembled(order)
        quadrature = margin * change
        if quadrature + res.rounding <= split.tolerance:
            return res._replace(quadrature=quadrature)
        # rounding takes more than three quarters: a higher order
        share = min(split.tolerance - res.rounding, 0.5 * share)


def _assemble_given(split: _UnitSplit, order: int) -> _UnitValues:
    """The table at the caller's order, compared with a higher one."""
    res = split.assembled(order)
    # every entry: an order too low for the source modes fails far away first
    higher = split.integrate(max(order + 8, order * 3 // 2), split.entry_ids)
    change = float(np.max(np.abs(res.remainder - higher)))
    quadrature = _CALLER_MARGIN * change / res.largest
    if quadrature + res.rounding > split.tolerance:
        raise RKEQuadratureError(
            f"an error of about {quadrature:.1e} expected from order {order} "
            f"and {res.rounding:.1e} from rounding, together above the requested "
            f"{split.tolerance:.1e}"
        )
    return res._replace(quadrature=quadrature)


def _chosen_a_priori(
    dim: int, kernel_type: str, q_order: int, theta: float, tolerance: float
) -> UnwindowedChoice | None:
    """The a-priori choice, or None where the rule has no answer."""
    try:
        return choose_unwindowed_parameters(
            dim, kernel_type, q_order, theta, tolerance
        )
    except RKEParameterRangeError:
        return None


def _a_priori_estimate_or_none(
    dim: int, kernel_type: str, q_order: int, theta: float, p: int, order: int
) -> float | None:
    """The a-priori estimate, or None outside the range where it was measured."""
    try:
        return unwindowed_a_priori_estimate(
            dim, kernel_type, q_order, theta, p, order
        )
    except RKEParameterRangeError:
        return None


def _warn_of_an_expected_miss(
    dim: int,
    kernel_type: str,
    q_order: int,
    theta: float,
    tolerance: float,
    p: int,
    order: int | None,
) -> None:
    """Warn if the caller's settings are estimated to miss *tolerance*."""
    highest = _ORDER_LADDER[-1]
    estimate = _a_priori_estimate_or_none(
        dim, kernel_type, q_order, theta, p, highest if order is None else order
    )
    if estimate is None or estimate <= tolerance:
        return
    choice = _chosen_a_priori(dim, kernel_type, q_order, theta, tolerance)
    advice = (
        "no setting is known to reach it"
        if choice is None
        else f"p_star={choice.p_star} and smooth_quad_order="
        f"{choice.smooth_quad_order} should reach it"
    )
    at_order = "at any order" if order is None else f"at smooth_quad_order={order}"
    settings = f"{p} stored terms {at_order} and theta = {theta:g}"
    warnings.warn(
        f"an error of {estimate:.1e} is estimated for {settings}, above the "
        f"requested {tolerance:.1e}; {advice}"
        if math.isfinite(estimate)
        else f"no error estimate for {settings}: the order is too low for one, and "
        f"may miss the requested {tolerance:.1e}; {advice}",
        stacklevel=3,
    )


def unwindowed_table_provenance(certificate: Mapping[str, Any]) -> dict[str, Any]:
    """The scalars of an unwindowed table's certificate, for its cache record.

    Pass them as ``provenance`` to
    :meth:`~volumential.tables.cache.NearFieldInteractionTableManager.register_external_table`.
    A table loaded from the record has them as attributes named
    ``provenance_<key>``, as the assembled one has.  Among them are the error
    figures ``error_estimate``, ``a_priori_estimate`` and ``a_priori_safety_factor``.
    The last two are left out where the a-priori estimate was not measured.
    """
    keys = (
        "method",
        "kernel_type",
        "parameter",
        "theta",
        "tolerance",
        "p_star",
        "smooth_quad_order",
        "setting_source",
        "condition_number",
        "quadrature_estimate",
        "rounding_estimate",
        "error_estimate",
        "a_priori_estimate",
        "a_priori_safety_factor",
    )
    return {k: certificate[k] for k in keys if certificate[k] is not None}


def _finalize_unit_values(
    base: NearFieldInteractionTable,
    entry_ids: np.ndarray,
    unit_values: np.ndarray,
    kernel_type: str,
    parameter: float,
    extent: float,
    level: int,
) -> NearFieldInteractionTable:
    """The table for a box of width *extent* from the entries of the unit box."""
    yukawa = kernel_type == "Yukawa"
    result_dtype: Any = np.float64 if yukawa else np.complex128
    values = extent * extent * (np.real(unit_values) if yukawa else unit_values)
    table = _finalize_assembled_table(
        base,
        entry_ids,
        np.ascontiguousarray(values),
        result_dtype,
        source_box_extent=extent,
        source_box_level=level,
    )
    # as the windowed route does; a backend may check them
    setattr(table, "_table_cache_request_kernel_type", kernel_type)  # noqa: B010
    setattr(  # noqa: B010
        table, "_table_kernel_parameters", {"lam" if yukawa else "k": parameter}
    )
    return table


def assemble_unwindowed_parameterized_table(
    cache_path: str | pathlib.Path,
    dim: int,
    kernel_type: str,
    q_order: int,
    parameter: float,
    *,
    source_box_level: int = 0,
    root_extent: float = 2.0,
    tolerance: float = 1.0e-10,
    p_star: int | None = None,
    smooth_quad_order: int | None = None,
    force_term_recompute: bool = False,
) -> tuple[NearFieldInteractionTable, dict[str, Any]]:
    r"""Assemble a fixed-parameter near-field table from pure powers of ``r``.

    The sibling of
    :func:`~volumential.tables.windowed_rke.assemble_windowed_parameterized_table`
    without the Gaussian window, for ``"Helmholtz"`` (outgoing,
    ``k = parameter``) and ``"Yukawa"`` (``lam = parameter``) in 2D and 3D.  The
    stored terms are *p_star* identity tables of the unit box
    (:func:`~volumential.tables.identity.layout.build_identity_table`), which
    serve every parameter, level and root extent; they are cached under
    ``<cache_path>.powers/``.  Only the smooth remainder is integrated per
    parameter, by a tensor Gauss rule.

    The terms grow with ``theta = parameter * b`` and cancel, so accuracy ends
    where the windowed assembly still works.  The assembly refuses ``theta`` above
    2 for a *tolerance* from 1e-12, above 8 from 1e-10 and above 16 from 1e-8, in 2D
    and 3D (``UNWINDOWED_THETA_LIMITS``), and any tighter tolerance.  Up to there
    tables were compared with ones made another way, at orders 3, 4 and, in 2D, 8.

    :arg tolerance: requested error of an entry relative to the largest entry of
        the table.
    :arg p_star: number of stored terms, at most ``MAX_UNWINDOWED_TERMS``.
    :arg smooth_quad_order: Gauss nodes per axis for the remainder.  A given order
        is compared with a higher one on every entry, which costs more than the
        assembly itself.

        Without *p_star* and *smooth_quad_order* both come from
        :func:`~volumential.tables.windowed_rke.choose_unwindowed_parameters`, and
        the entries of targets in and next to the source box are compared with
        those of a higher order.  Where that rule has no answer, or the comparison
        does not confirm it, and with a given *p_star*, the order is raised until
        those entries stop changing at a quarter of *tolerance*, or less where
        rounding takes up more of it.
    :returns: the table and its certificate, a :class:`dict` with the keys of the
        windowed one that apply, and with

        ``per_channel_peak``, ``remainder_peak``
            the largest entry of each scaled term and of the remainder;
        ``cancellation_factor``
            the largest sum of the terms' absolute values in an entry, over the
            largest entry of the table;
        ``condition_number``
            the sum of all the peaks over the largest entry of the table;
        ``quadrature_estimate``, ``rounding_estimate``, ``error_estimate``
            relative to the largest entry of the table: the change of the
            remainder between orders, the rounding expected from
            ``condition_number``, and their sum, which is at most *tolerance* in
            every table returned.  With a given *p_star* other than the one used
            for *theta* by default both are doubled, with a given
            *smooth_quad_order* the first.  The sum is an estimate, not a bound.
        ``a_priori_estimate``, ``a_priori_safety_factor``
            :func:`~volumential.tables.windowed_rke.unwindowed_a_priori_estimate` for
            the settings used, and
            ``UNWINDOWED_SAFETY_FACTOR``.  In
            every table measured the error was below their product, which is not a
            proved bound either.  None outside the range of that estimate.
        ``setting_source``
            ``"rule"``, ``"search"`` or ``"caller"``: where the settings are from.

        The table has the scalars among them as ``provenance_`` attributes, and
        :func:`~volumential.tables.windowed_rke.unwindowed_table_provenance` gives
        them to the table manager.  A :class:`UserWarning` says if settings of the
        caller are estimated to miss *tolerance* before anything is assembled.

    For larger ``theta`` see
    :func:`~volumential.tables.windowed_rke.assemble_unwindowed_per_target_table`.

    :raises RKEParameterRangeError: if ``theta`` is above the limit.
    :raises RKEWindowConditioningError: if ``rounding_estimate`` is above
        *tolerance*, which too many terms for ``theta`` bring about.
    :raises RKEQuadratureError: if ``quadrature_estimate`` does not fit into what
        rounding leaves of *tolerance*.
    """
    dim, q_order = _require_dim_q_order(dim, q_order)
    level = _require_integer("source_box_level", source_box_level, minimum=0)
    if np.iscomplexobj(parameter) and np.any(np.imag(parameter) != 0.0):
        raise ValueError(
            f"the unwindowed assembly takes real parameters, got {parameter!r}: use "
            "the windowed assembly"
        )
    parameter = _require_finite_positive("parameter", parameter)
    tolerance = _require_finite_positive("tolerance", tolerance)
    extent = _box_extent(root_extent, level)
    theta = parameter * extent
    _squared_parameter(kernel_type, 1.0)  # refuses other kernels
    limit = unwindowed_theta_limit(dim, tolerance)
    if theta > limit * (1.0 + WINDOW_COVERAGE_RELATIVE_TOLERANCE):
        raise RKEParameterRangeError(
            f"local parameter theta = {theta:g} exceeds {limit:g}, the largest one "
            f"assembled without a window to {tolerance:.1e} in {dim}D"
        )
    if p_star is not None:
        p_star = _require_terms(p_star)
    if smooth_quad_order is not None:
        smooth_quad_order = _require_integer(
            "smooth_quad_order", smooth_quad_order, minimum=1
        )
    choice = None
    if p_star is None and smooth_quad_order is None:
        choice = _chosen_a_priori(dim, kernel_type, q_order, theta, tolerance)
    else:
        _warn_of_an_expected_miss(
            dim,
            kernel_type,
            q_order,
            theta,
            tolerance,
            _automatic_terms(theta) if p_star is None else p_star,
            smooth_quad_order,
        )

    base, entry_ids = _unit_skeleton(dim, q_order)
    stored: dict[int, np.ndarray] = {}

    def split(p: int, rounding_margin: float = 1.0) -> _UnitSplit:
        for m in range(p):
            if m not in stored:
                stored[m] = _build_or_load_power_term(
                    cache_path,
                    base,
                    entry_ids,
                    _term_name(dim, m),
                    force_recompute=force_term_recompute,
                )
        return _UnitSplit(
            base,
            entry_ids,
            np.stack([stored[m] for m in range(p)]),
            unwindowed_coefficients(dim, kernel_type, theta, p),
            unwindowed_remainder_profile(dim, kernel_type, theta, p),
            theta,
            tolerance,
            rounding_margin,
        )

    probe = _probe_positions(base, entry_ids)
    source, parts, result = "rule", None, None
    if choice is not None:
        parts = split(choice.p_star)
        result = _assemble_chosen(parts, probe, choice.smooth_quad_order)
    if parts is None or result is None:
        automatic = _automatic_terms(theta)
        p = automatic if p_star is None else p_star
        margin = 1.0 if p == automatic else _CALLER_MARGIN
        parts = split(p, margin)
        if smooth_quad_order is None:
            source = "search" if p_star is None else "caller"
            result = _assemble_searched(parts, probe, q_order + 2, margin)
        else:
            source = "caller"
            result = _assemble_given(parts, smooth_quad_order)
    p = int(parts.coefficients.size)
    a_priori = _a_priori_estimate_or_none(
        dim, kernel_type, q_order, theta, p, result.order
    )
    if a_priori is not None and not math.isfinite(a_priori):
        a_priori = None  # an order of the caller's too low for the estimate
    order, quadrature, rounding = result.order, result.quadrature, result.rounding
    remainder, unit_values = result.remainder, result.values
    largest, condition = result.largest, result.condition
    coefficients, terms, peaks = parts.coefficients, parts.terms, parts.peaks
    remainder_peak = float(np.max(np.abs(remainder)))
    cancellation = float(
        np.max(np.abs(coefficients) @ np.abs(terms)) / largest
    )

    area_scale = extent * extent
    table = _finalize_unit_values(
        base, entry_ids, unit_values, kernel_type, parameter, extent, level
    )
    cert = {
        "method": UNWINDOWED_PROVENANCE_METHOD,
        "kernel_type": kernel_type,
        "parameter": parameter,
        "theta": theta,
        "theta_limit": limit,
        "tolerance": tolerance,
        "dim": dim,
        "q_order": q_order,
        "source_box_level": level,
        "p_star": p,
        "smooth_quad_order": order,
        "coefficients": [float(c) for c in coefficients],
        "per_channel_peak": [float(area_scale * peak) for peak in peaks],
        "remainder_peak": area_scale * remainder_peak,
        "cancellation_factor": cancellation,
        "condition_number": condition,
        "quadrature_estimate": quadrature,
        "rounding_estimate": rounding,
        "error_estimate": quadrature + rounding,
        "a_priori_estimate": a_priori,
        "a_priori_safety_factor": (
            None if a_priori is None else UNWINDOWED_SAFETY_FACTOR
        ),
        "setting_source": source,
        "truncation_tail_bound": 0.0,
        "assembled_max_abs_imag": float(
            area_scale * np.max(np.abs(np.imag(unit_values)))
        ),
        "channel_builder": "identity",
    }
    for key, value in unwindowed_table_provenance(cert).items():
        setattr(table, f"provenance_{key}", value)
    return table, cert


# }}}


# vim: foldmethod=marker
