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
from pathlib import Path
from types import MappingProxyType
from typing import TYPE_CHECKING, Any

import numpy as np

from volumential.tables.identity.layout import (
    IDENTITY_GENERATOR_REVISION,
    build_identity_table,
)
from volumential.tables.identity.legendre import accurate_gauss_rule
from volumential.tables.identity.polyharmonic import HIGHEST_POWER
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


if TYPE_CHECKING:
    import pathlib
    from collections.abc import Mapping

    from volumential.tables.table import NearFieldInteractionTable


_POWER_CACHE_FORMAT_VERSION = 1

#: Largest number of stored terms: the identity tables go up to
#: :data:`~volumential.tables.identity.polyharmonic.HIGHEST_POWER`.
MAX_UNWINDOWED_TERMS = HIGHEST_POWER // 2 + 1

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

#: ``(tolerance, largest theta)`` per dimension: up to that ``theta`` tables were
#: compared with ones from the windowed assembly at a raised order, and in 2D with
#: Duffy quadrature, at orders 3 and 4 and in 2D also 8.
UNWINDOWED_THETA_LIMITS: Mapping[int, tuple[tuple[float, float], ...]] = (
    MappingProxyType({
        2: ((1.0e-12, 2.0), (1.0e-10, 8.0), (1.0e-8, 16.0)),
        3: ((1.0e-12, 2.0), (1.0e-10, 8.0), (1.0e-8, 16.0)),
    })
)

#: ``(largest theta, terms)``: the automatic number of stored terms.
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
    if kernel_type not in ("Helmholtz", "Yukawa"):
        raise NotImplementedError(
            "unwindowed RKE assembly supports Helmholtz and Yukawa"
        )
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


def unwindowed_theta_limit(dim: int, tolerance: float) -> float:
    """Largest ``|parameter| * b`` assembled at *tolerance*; 0 if none is.

    Read from ``UNWINDOWED_THETA_LIMITS``.
    """
    dim = _require_dimension(dim)
    tolerance = _require_finite_positive("tolerance", tolerance)
    return max(
        (limit for tol, limit in UNWINDOWED_THETA_LIMITS[dim] if tol <= tolerance),
        default=0.0,
    )


def _automatic_terms(theta: float) -> int:
    for largest, p_star in _AUTOMATIC_TERMS:
        if theta <= largest:
            return p_star
    return _AUTOMATIC_TERMS[-1][1]


def _probe_positions(
    base: NearFieldInteractionTable, entry_ids: np.ndarray
) -> np.ndarray:
    """Positions of the entries whose target is in or next to the source box."""
    n_pairs, n_q = int(base.n_pairs), int(base.n_q_points)
    rows, inverse = np.unique(
        (entry_ids // n_pairs) * n_q + (entry_ids % n_pairs) % n_q,
        return_inverse=True,
    )
    targets = np.array(
        [base.find_target_point(int(r % n_q), int(r // n_q)) for r in rows]
    )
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
    :arg p_star: number of stored terms, at most ``MAX_UNWINDOWED_TERMS``; by
        default chosen from ``theta``.
    :arg smooth_quad_order: Gauss nodes per axis for the remainder; by default
        raised until the entries of targets in and next to the source box stop
        changing at a quarter of *tolerance*, or less where rounding takes up
        more of it.  A given order is compared with a higher one on every entry,
        which costs more than the assembly itself.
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
            every table returned.  With another *p_star* than the automatic one
            both are doubled, with a given *smooth_quad_order* the first.  The sum
            is an estimate, not a bound.

    :raises RKEParameterRangeError: if ``theta`` is above the limit.
    :raises RKEWindowConditioningError: if ``rounding_estimate`` is above
        *tolerance*, which too many terms for ``theta`` bring about.
    :raises RKEQuadratureError: if ``quadrature_estimate`` does not fit into what
        rounding leaves of *tolerance*.
    """
    dim, q_order = _require_dim_q_order(dim, q_order)
    level = _require_integer("source_box_level", source_box_level, minimum=0)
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
    automatic = _automatic_terms(theta)
    p = automatic if p_star is None else _require_terms(p_star)
    if smooth_quad_order is not None:
        smooth_quad_order = _require_integer(
            "smooth_quad_order", smooth_quad_order, minimum=1
        )

    base, entry_ids = _unit_skeleton(dim, q_order)
    terms = np.stack([
        _build_or_load_power_term(
            cache_path,
            base,
            entry_ids,
            _term_name(dim, m),
            force_recompute=force_term_recompute,
        )
        for m in range(p)
    ])
    coefficients = unwindowed_coefficients(dim, kernel_type, theta, p)
    term_sum = coefficients @ terms
    profile = unwindowed_remainder_profile(dim, kernel_type, theta, p)

    def integrate(order: int, ids: np.ndarray) -> np.ndarray:
        return _smooth_remainder_entry_values(
            base,
            ids,
            profile,
            order,
            gauss_rule=accurate_gauss_rule,
            interpolate=False,
        )

    probe = _probe_positions(base, entry_ids)
    probe_ids = entry_ids[probe]
    # the largest probed entry, at a low order, is a scale for the choice below
    scale = max(
        float(np.max(np.abs(integrate(16, probe_ids) + term_sum[probe]))), 1.0e-300
    )
    own_terms = p != automatic
    rounding_margin = _CALLER_MARGIN if own_terms else 1.0

    def assembled(order: int) -> tuple[np.ndarray, np.ndarray, float, float]:
        """Remainder, unit-box entries, their largest value and the condition."""
        remainder = integrate(order, entry_ids)
        unit_values = remainder + term_sum
        if not np.all(np.isfinite(unit_values)):
            raise RuntimeError("unwindowed assembly produced non-finite entries")
        largest = max(float(np.max(np.abs(unit_values))), 1.0e-300)
        condition = float(
            (np.sum(peaks) + np.max(np.abs(remainder))) / largest
        )
        return remainder, unit_values, largest, condition

    def rounding_estimate(condition: float) -> float:
        rounding = rounding_margin * (
            _ROUNDING_FLOOR + _ROUNDING_PER_CONDITION * condition
        )
        if rounding > tolerance:
            raise RKEWindowConditioningError(
                f"rounding of about {rounding:.1e} expected from {p} terms at theta "
                f"= {theta:g} (condition {condition:.1e}), above the requested "
                f"{tolerance:.1e}"
            )
        return rounding

    peaks = np.max(np.abs(coefficients[:, None] * terms), axis=1)
    if smooth_quad_order is None:
        margin = _CALLER_MARGIN if own_terms else 1.0
        order, share = q_order + 2, 0.25 * tolerance
        while True:
            order, change = _choose_remainder_order(
                lambda n: integrate(n, probe_ids),
                scale,
                share / margin,
                order,
                repeats=2 if own_terms else 1,
            )
            quadrature = margin * change
            remainder, unit_values, largest, condition = assembled(order)
            rounding = rounding_estimate(condition)
            if quadrature + rounding <= tolerance:
                break
            # rounding takes more than three quarters: a higher order
            share = min(tolerance - rounding, 0.5 * share)
    else:
        order = smooth_quad_order
        remainder, unit_values, largest, condition = assembled(order)
        # every entry: an order too low for the source modes fails far away first
        change = remainder - integrate(max(order + 8, order * 3 // 2), entry_ids)
        quadrature = _CALLER_MARGIN * float(np.max(np.abs(change))) / largest
        rounding = rounding_estimate(condition)
        if quadrature + rounding > tolerance:
            raise RKEQuadratureError(
                f"an error of about {quadrature:.1e} expected from order {order} "
                f"and {rounding:.1e} from rounding, together above the requested "
                f"{tolerance:.1e}"
            )
    remainder_peak = float(np.max(np.abs(remainder)))
    cancellation = float(
        np.max(np.abs(coefficients) @ np.abs(terms)) / largest
    )

    area_scale = extent * extent
    yukawa = kernel_type == "Yukawa"
    result_dtype: Any = np.float64 if yukawa else np.complex128
    values = area_scale * (np.real(unit_values) if yukawa else unit_values)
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
        "truncation_tail_bound": 0.0,
        "assembled_max_abs_imag": float(
            area_scale * np.max(np.abs(np.imag(unit_values)))
        ),
        "channel_builder": "identity",
    }
    return table, cert


# }}}


# vim: foldmethod=marker
