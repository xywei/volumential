# SPDX-License-Identifier: MIT
"""Unwindowed Helmholtz and Yukawa tables from pure powers of the distance."""

from __future__ import annotations

import hashlib
import math
import numbers
import pathlib
import warnings
from dataclasses import dataclass
from functools import lru_cache
from types import MappingProxyType
from typing import TYPE_CHECKING, Any, NamedTuple

import numpy as np
from scipy import special

from volumential.tables.identity.layout import (
    IDENTITY_GENERATOR_REVISION,
    build_identity_table,
)
from volumential.tables.identity.legendre import accurate_gauss_rule
from volumential.tables.identity.polyharmonic import HIGHEST_POWER
from volumential.tables.windowed_rke._core import (
    _EULER_GAMMA,
    WINDOW_COVERAGE_RELATIVE_TOLERANCE,
    RKEParameterRangeError,
    RKEQuadratureError,
    RKEWindowConditioningError,
    _box_extent,
    _finalize_assembled_table,
    _load_channel_data,
    _RadialProfile,
    _real_parameter_unit_kernel,
    _req_int,
    _req_pos,
    _smooth_remainder_entry_values,
    _store_channel_data,
)


if TYPE_CHECKING:
    from collections.abc import Mapping

    from volumential.tables.table import NearFieldInteractionTable


#: Largest number of stored power terms supported by identity tables.
MAX_UNWINDOWED_TERMS = HIGHEST_POWER // 2 + 1
#: Validated ``(tolerance, max_theta)`` pairs per spatial dimension.
UNWINDOWED_THETA_LIMITS: Mapping[int, tuple[tuple[float, float], ...]] = (
    MappingProxyType({
        2: ((1.0e-12, 2.0), (1.0e-10, 8.0), (1.0e-8, 16.0)),
        3: ((1.0e-12, 2.0), (1.0e-10, 8.0), (1.0e-8, 16.0)),
    })
)
#: Lowest and highest quadrature order per dimension for the a-priori rule.
UNWINDOWED_RULE_ORDERS: Mapping[int, tuple[int, int]] = MappingProxyType(
    {2: (2, 8), 3: (2, 6)}
)
#: Largest ``theta`` at which the a-priori estimate was calibrated.
UNWINDOWED_RULE_MAX_THETA = 10.0
#: Smallest tolerance supported by stored power-term tables.
UNWINDOWED_SMALLEST_TOLERANCE = 1.0e-12
#: Safety factor between the a-priori estimate and requested tolerance.
UNWINDOWED_SAFETY_FACTOR = 2.0
#: Provenance ``method`` identifier for unwindowed RKE tables.
UNWINDOWED_PROVENANCE_METHOD = "unwindowed_rke"

_POWER_CACHE_FORMAT_VERSION, _SERIES_SWITCH, _PROFILE_BLOCK = 1, 1.0, 8192
_LOOSEST_TOLERANCE, _STORED_ERROR, _ROUNDING = 1.0e-4, 2.0e-13, 5.0e-16
_ROUNDING_FLOOR, _ROUNDING_PER_CONDITION, _CALLER_MARGIN = 2.0e-13, 1.5e-15, 2.0
_PROBE_DISTANCE = 0.1
_AUTOMATIC_TERMS = ((2.0, 5), (4.0, 4), (math.inf, 3))
_ORDER_LADDER = (8, 10, 12, 14, 16, 20, 24, 28, 32, 40, 48, 56, 64, 80, 96, 112)
_BALL = MappingProxyType({2: (0.6529, 0.8891), 3: (0.7726, 0.9284)})
_QUADRATURE = MappingProxyType({
    2: ((-0.8066, -1.181, -0.8143, -0.3341, 0.3747, 1.368),
        (-0.9207, 0.3891, 0.5198)),
    3: ((0.3977, -0.7487, -0.5721, 0.1956, 1.64, 3.155),
        (-1.334, 0.2524, 0.531)),
})
_RULE_ORDERS = MappingProxyType({
    2: (*range(2, 21), 22, 24, 28, 32, 40, 48, 56, 64, 80),
    3: (*range(2, 21), 22, 24, 28, 32, 40, 48, 56),
})
_PROVENANCE_KEYS = (
    "method", "kernel_type", "parameter", "theta", "tolerance", "p_star",
    "smooth_quad_order", "setting_source", "condition_number",
    "quadrature_estimate", "rounding_estimate", "error_estimate",
    "a_priori_estimate", "a_priori_safety_factor",
)


@dataclass(frozen=True)
class UnwindowedChoice:
    """Settings of an unwindowed assembly with its a-priori error estimate."""

    p_star: int
    smooth_quad_order: int
    a_priori_estimate: float
    safety_factor: float = UNWINDOWED_SAFETY_FACTOR


def _require_positive_real(name: str, value: Any) -> float:
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, numbers.Real):
        raise ValueError(
            f"{name} must be a real number, got {value!r} ({type(value).__name__})"
        )
    try:
        res = float(value)
    except OverflowError:
        res = math.inf
    if not (math.isfinite(res) and res > 0.0):
        raise ValueError(f"{name} must be finite and positive, got {value!r}")
    return res


def _require_kernel_type(kernel_type: Any) -> str:
    if isinstance(kernel_type, str) and kernel_type in ("Helmholtz", "Yukawa"):
        return kernel_type
    raise NotImplementedError(
        f"unwindowed RKE supports Helmholtz and Yukawa, got {kernel_type!r}"
    )


def _unit_gl(count: int) -> tuple[np.ndarray, np.ndarray]:
    x, w = accurate_gauss_rule(count)
    return 0.5 * (1.0 + x), 0.5 * w

def _require_terms(p_star: Any) -> int:
    p = _req_int("p_star", p_star, 1)
    if p > MAX_UNWINDOWED_TERMS:
        raise ValueError(
            f"p_star must be at most {MAX_UNWINDOWED_TERMS}, got {p_star!r}"
        )
    return p

def _validate_unwindowed_args(
    dim: Any, kernel_type: Any, q_order: Any, theta: Any
) -> tuple[int, str, int, float]:
    return (
        _req_int("dim", dim, 2, 3), _require_kernel_type(kernel_type),
        _req_int("q_order", q_order, 1), _require_positive_real("theta", theta),
    )

def _require_rule_range(dim: int, q_order: int, theta: float) -> None:
    lo, hi = UNWINDOWED_RULE_ORDERS[dim]
    if not lo <= q_order <= hi:
        raise RKEParameterRangeError(
            f"error estimate measured for orders {lo} to {hi} in {dim}D, "
            f"not {q_order}"
        )
    if theta > UNWINDOWED_RULE_MAX_THETA:
        raise RKEParameterRangeError(
            f"theta = {theta:g} exceeds {UNWINDOWED_RULE_MAX_THETA:g}, "
            "the largest calibrated: use a smaller box or windowed assembly"
        )

def unwindowed_theta_limit(dim: int, tolerance: float) -> float:
    """Largest ``|parameter| * b`` assembled at *tolerance*; 0 if none is."""
    dim = _req_int("dim", dim, 2, 3)
    tol = _require_positive_real("tolerance", tolerance)
    return max(
        (lim for t, lim in UNWINDOWED_THETA_LIMITS[dim] if t <= tol), default=0.0
    )

def _largest_entry(dim: int, kernel_type: str, theta: float, q_order: int) -> float:
    a, b = _BALL[dim]
    rad, (s, w) = a * q_order**-b, _unit_gl(32)
    t = s * s
    z, yuk = np.maximum(theta * rad * t, 1.0e-290), kernel_type == "Yukawa"
    knl = (
        np.exp(-z if yuk else 1j * z) if dim == 3
        else (special.k0(z) if yuk else 0.5j * np.pi * special.hankel1(0, z))
    )
    return float(rad**2 * abs(np.sum(w * 2.0 * s * t * knl)))

@lru_cache(maxsize=256)
def _largest_term_entries(dim: int, q_order: int) -> tuple[float, ...]:
    a, b = _BALL[dim]
    rad, (x, w) = a * q_order**-b, _unit_gl(q_order)
    first = (
        2.0 * math.pi * rad**2 if dim == 3
        else abs(math.pi * rad**2 * (math.log(rad) - 0.5))
    )
    dist = math.sqrt(dim) * (1.0 + 2.0 * x[-1] - x)
    lg = np.log(dist) if dim == 2 else 1.0 / dist
    return (
        first,
        *(float(np.max(w**dim * dist ** (2 * m) * lg))
          for m in range(1, MAX_UNWINDOWED_TERMS)),
    )


def _term_ratios(dim: int, count: int) -> np.ndarray:
    if dim == 2:
        return np.array([
            1.0 / (4**m * math.factorial(m) ** 2) for m in range(count)
        ])
    return np.array([1.0 / math.factorial(2 * m) for m in range(count)])


def _coefficient_sizes(dim: int, theta: float) -> np.ndarray:
    cnt = MAX_UNWINDOWED_TERMS + 1
    pref = 2.0 * np.pi if dim == 2 else 4.0 * np.pi
    return _term_ratios(dim, cnt) * theta ** (2 * np.arange(cnt)) / pref


def _lowest_order(q_order: int, p: int) -> int:
    return p + (q_order + 1) // 2


def _estimate_parts(
    dim: int, kernel_type: str, q_order: int, theta: float
) -> tuple[np.ndarray, np.ndarray]:
    largest = _largest_entry(dim, kernel_type, theta, q_order)
    sizes = _coefficient_sizes(dim, theta) / largest
    kappa = np.cumsum(sizes[:-1] * np.array(_largest_term_entries(dim, q_order)))
    fixed = _STORED_ERROR + _ROUNDING * min(max(q_order, 4), 6) * (1.0 + kappa)
    return fixed, sizes[1:] * np.exp(_QUADRATURE[dim][0])


def _quadrature_decay(dim: int, q_order: int, p: int, order: int) -> float:
    s0, s1, s2 = _QUADRATURE[dim][1]
    return float((order - s0 - s1 * q_order - s2 * p) ** (-2 * p - 2))


def unwindowed_a_priori_estimate(
    dim: int, kernel_type: str, q_order: int, theta: float,
    p_star: int, smooth_quad_order: int,
) -> float:
    """Estimated relative error of an unwindowed table without assembling it."""
    dim, kernel_type, q_order, theta = _validate_unwindowed_args(
        dim, kernel_type, q_order, theta
    )
    p = _require_terms(p_star)
    order = _req_int("smooth_quad_order", smooth_quad_order, 1)
    _require_rule_range(dim, q_order, theta)
    if order < _lowest_order(q_order, p):
        return math.inf
    fixed, factor = _estimate_parts(dim, kernel_type, q_order, theta)
    return float(
        fixed[p - 1] + factor[p - 1] * _quadrature_decay(dim, q_order, p, order)
    )


def _search(
    dim: int, kernel_type: str, q_order: int, theta: float, tolerance: float
) -> UnwindowedChoice | None:
    fixed, factor = _estimate_parts(dim, kernel_type, q_order, theta)
    for order in _RULE_ORDERS[dim]:
        for p in range(1, MAX_UNWINDOWED_TERMS + 1):
            if order < _lowest_order(q_order, p):
                break
            est = float(
                fixed[p - 1]
                + factor[p - 1] * _quadrature_decay(dim, q_order, p, order)
            )
            if UNWINDOWED_SAFETY_FACTOR * est <= tolerance:
                return UnwindowedChoice(p, order, est)
    return None


def _largest_theta(
    dim: int, kernel_type: str, q_order: int, tolerance: float, above: float
) -> float:
    lo, hi = 0.0, above
    while hi - lo > 0.005 * above:
        mid = 0.5 * (lo + hi)
        if _search(dim, kernel_type, q_order, mid, tolerance) is None:
            hi = mid
        else:
            lo = mid
    return lo


def choose_unwindowed_parameters(
    dim: int, kernel_type: str, q_order: int, theta: float, tolerance: float
) -> UnwindowedChoice:
    """Choose ``(p_star, smooth_quad_order)`` for an unwindowed table."""
    dim, kernel_type, q_order, theta = _validate_unwindowed_args(
        dim, kernel_type, q_order, theta
    )
    tol = _require_positive_real("tolerance", tolerance)
    if tol < UNWINDOWED_SMALLEST_TOLERANCE:
        raise RKEParameterRangeError(
            f"tolerance {tol:.1e} is below {UNWINDOWED_SMALLEST_TOLERANCE:.0e}, "
            "the smallest supported by stored power tables"
        )
    _require_rule_range(dim, q_order, theta)
    limit = unwindowed_theta_limit(dim, tol)
    choice = (
        _search(dim, kernel_type, q_order, theta, min(tol, _LOOSEST_TOLERANCE))
        if theta <= limit else None
    )
    if choice is None:
        largest = (
            limit if theta > limit and _search(dim, kernel_type, q_order, limit, tol)
            else _largest_theta(dim, kernel_type, q_order, tol, min(theta, limit))
        )
        raise RKEParameterRangeError(
            f"theta = {theta:g} exceeds {largest:.3g}, the largest for "
            f"{kernel_type} q={q_order} in {dim}D at {tol:.1e}"
        )
    return choice


def _squared_parameter(kernel_type: str, theta: float) -> float:
    _require_kernel_type(kernel_type)
    return theta * theta if kernel_type == "Yukawa" else -theta * theta


def _term_name(dim: int, m: int) -> str:
    return f"PowerLog{2 * m}" if dim == 2 else f"Power{2 * m - 1}"


def unwindowed_coefficients(
    dim: int, kernel_type: str, theta: float, p_star: int
) -> np.ndarray:
    """Coefficients of ``r^(2m-1)`` (3D) or ``r^(2m) log r`` (2D), ``m < p_star``."""
    dim, p = _req_int("dim", dim, 2, 3), _req_int("p_star", p_star, 1)
    zeta = _squared_parameter(kernel_type, float(theta))
    pref = -1.0 / (2.0 * np.pi) if dim == 2 else 1.0 / (4.0 * np.pi)
    return pref * _term_ratios(dim, p) * zeta ** np.arange(p)

def _horner(coeffs: np.ndarray, x: np.ndarray) -> np.ndarray:
    res = np.full(x.shape, coeffs[-1])
    for c in coeffs[-2::-1]:
        res = res * x + c
    return res

def unwindowed_remainder_profile(
    dim: int, kernel_type: str, theta: float, p_star: int
) -> _RadialProfile:
    """Radial profile of the kernel minus its first *p_star* singular terms."""
    dim, p = _req_int("dim", dim, 2, 3), _req_int("p_star", p_star, 1)
    theta = _req_pos("theta", theta)
    zeta, yuk = _squared_parameter(kernel_type, theta), kernel_type == "Yukawa"
    kr = _real_parameter_unit_kernel(dim, kernel_type, theta)[2]
    cnt = p + 12
    ratios, m = _term_ratios(dim, cnt), np.arange(cnt)
    if dim == 2:
        pref = 1.0 / (2.0 * np.pi)
        harm = np.concatenate(([0.0], np.cumsum(1.0 / m[1:])))
        lp = np.log(0.5 * theta) + _EULER_GAMMA - harm
        smooth = -ratios * (lp if yuk else lp - 0.5j * np.pi)
    else:
        pref = 1.0 / (4.0 * np.pi)
        smooth = -(theta if yuk else -1j * theta) * ratios / (2 * m + 1)
    kept, sw = np.where(m >= p, ratios, 0.0), _SERIES_SWITCH / theta

    def _series(r: np.ndarray) -> np.ndarray:
        x = zeta * (r * r)
        if dim == 2:
            lg = np.log(np.where(r > 0, r, 1))
            return pref * (_horner(smooth, x) - lg * _horner(kept, x))
        return pref * (_horner(smooth, x) + zeta * r * _horner(kept[1:], x))

    def _diff(r: np.ndarray) -> np.ndarray:
        x = zeta * (r * r)
        if dim == 2:
            return np.asarray(kr(r)) + pref * np.log(r) * _horner(ratios[:p], x)
        z, poly = theta * r, x * _horner(ratios[1:p], x) if p > 1 else 0.0
        if yuk:
            return pref * (np.expm1(-z) - poly) / r
        half = np.sin(0.5 * z)
        out = np.empty(r.shape, dtype=np.complex128)
        out.real = pref * (-2.0 * half * half - poly) / r
        out.imag = pref * np.sin(z) / r
        return out

    def _eval(r: Any) -> Any:
        ra = np.asarray(r, dtype=np.float64)
        flat = np.atleast_1d(ra).ravel()
        res = np.empty(flat.shape, dtype=np.float64 if yuk else np.complex128)
        for lo in range(0, flat.size, _PROFILE_BLOCK):
            blk = slice(lo, lo + _PROFILE_BLOCK)
            rr = flat[blk]
            sm = np.flatnonzero(rr <= sw)
            if sm.size < rr.size:
                res[blk] = _diff(np.maximum(rr, sw))
            if sm.size:
                res[lo + sm] = _series(rr[sm])
        return res[0].item() if ra.ndim == 0 else res.reshape(ra.shape)

    return _eval


def _build_or_load_power_term(
    cache_path: str | pathlib.Path, base: NearFieldInteractionTable,
    entry_ids: np.ndarray, name: str, *, force_recompute: bool = False,
) -> np.ndarray:
    key = (
        f"v{_POWER_CACHE_FORMAT_VERSION}|g{IDENTITY_GENERATOR_REVISION}|"
        f"d{int(base.dim)}|q{int(base.quad_order)}|{name}"
    )
    fpath = pathlib.Path(f"{cache_path}.powers") / (
        f"term_{hashlib.sha256(key.encode('ascii')).hexdigest()[:24]}.npz"
    )
    if not force_recompute and (
        saved := _load_channel_data(fpath, entry_ids, 1)
    ) is not None:
        return saved[0]
    table, _ = build_identity_table(int(base.dim), name, int(base.quad_order))
    ids, vals = table.get_reduced_table_data()
    if not np.array_equal(ids, entry_ids):
        raise RuntimeError(f"the {name} table has other representatives")
    data = np.array(vals, dtype=np.float64)[None, :]
    _store_channel_data(fpath, entry_ids, data)
    return data[0]


def _unit_skeleton(
    dim: int, q_order: int
) -> tuple[NearFieldInteractionTable, np.ndarray]:
    from sumpy.kernel import LaplaceKernel

    from volumential.tables.table import NearFieldInteractionTable

    base = NearFieldInteractionTable(
        dim=dim, quad_order=q_order, dtype=np.float64,
        sumpy_kernel=LaplaceKernel(dim), derive_kernel_func=False,
        source_box_extent=1.0, progress_bar=False,
    )
    ids = np.sort(np.asarray(base._get_invariant_entry_ids(), dtype=np.int64))
    return base, ids


def get_power_term_table(
    cache_path: str | pathlib.Path, dim: int, q_order: int, m: int, *,
    source_box_level: int = 0, root_extent: float = 1.0,
    force_recompute: bool = False,
) -> NearFieldInteractionTable:
    """Return the scaled table of ``r^(2m-1)`` (3D) or ``r^(2m) log r`` (2D)."""
    dim, q_order = _req_int("dim", dim, 2, 3), _req_int("q_order", q_order, 1)
    m = _req_int("m", m, 0, MAX_UNWINDOWED_TERMS - 1)
    lvl = _req_int("source_box_level", source_box_level, 0)
    ext = _box_extent(root_extent, lvl)
    base, ids = _unit_skeleton(dim, q_order)
    vals = _build_or_load_power_term(
        cache_path, base, ids, _term_name(dim, m), force_recompute=force_recompute
    )
    if dim == 2 and ext != 1.0:
        vals = vals + math.log(ext) * _build_or_load_power_term(
            cache_path, base, ids, f"Power{2 * m}", force_recompute=force_recompute
        )
    return _finalize_assembled_table(
        base, ids, ext ** (2 * m + 2) * vals, np.float64,
        source_box_extent=ext, source_box_level=lvl,
    )


def _automatic_terms(theta: float) -> int:
    for lim, p in _AUTOMATIC_TERMS:
        if theta <= lim:
            return p
    return _AUTOMATIC_TERMS[-1][1]


def _entry_targets(
    base: NearFieldInteractionTable, ids: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    np_, nq = int(base.n_pairs), int(base.n_q_points)
    rows, inv = np.unique((ids // np_) * nq + (ids % np_) % nq, return_inverse=True)
    tgts = np.array([
        base.find_target_point(int(r % nq), int(r // nq)) for r in rows
    ])
    return tgts, inv


def _probe_positions(base: NearFieldInteractionTable, ids: np.ndarray) -> np.ndarray:
    tgts, inv = _entry_targets(base, ids)
    off = tgts - np.clip(tgts, 0.0, 1.0)
    return np.flatnonzero((np.sum(off * off, axis=1) <= _PROBE_DISTANCE**2)[inv])


def _choose_remainder_order(
    integrate: Any, scale: float, tol: float, first: int, repeats: int = 1
) -> tuple[int, float]:
    prev, est, chg, order = None, math.inf, [], first
    for order in (n for n in _ORDER_LADDER if n >= first):
        vals = integrate(order)
        if prev is not None:
            chg.append(float(np.max(np.abs(vals - prev))) / scale)
            est = max(chg[-repeats:])
            if len(chg) >= repeats and est <= tol:
                return order, est
        prev = vals
    if not chg:
        raise RKEQuadratureError(f"remainder needs order above {order}")
    raise RKEQuadratureError(
        f"remainder still changes by {est:.1e} at order {order}, above {tol:.1e}"
    )


class _UnitValues(NamedTuple):
    order: int
    remainder: np.ndarray
    values: np.ndarray
    largest: float
    condition: float
    rounding: float
    quadrature: float = math.inf


class _UnitSplit:
    def __init__(
        self, base: NearFieldInteractionTable, entry_ids: np.ndarray,
        terms: np.ndarray, coefficients: np.ndarray, profile: _RadialProfile,
        theta: float, tolerance: float, rounding_margin: float,
    ) -> None:
        self.base, self.entry_ids, self.terms = base, entry_ids, terms
        self.coefficients, self.profile = coefficients, profile
        self.theta, self.tolerance = theta, tolerance
        self.rounding_margin = rounding_margin
        self.term_sum = coefficients @ terms
        self.peaks = np.max(np.abs(coefficients[:, None] * terms), axis=1)

    def integrate(self, order: int, ids: np.ndarray) -> np.ndarray:
        return _smooth_remainder_entry_values(
            self.base, ids, self.profile, order,
            gauss_rule=accurate_gauss_rule, interpolate=False,
        )

    def assembled(self, order: int) -> _UnitValues:
        rem = self.integrate(order, self.entry_ids)
        vals = rem + self.term_sum
        if not np.all(np.isfinite(vals)):
            raise RuntimeError("unwindowed assembly produced non-finite entries")
        largest = max(float(np.max(np.abs(vals))), 1.0e-300)
        cond = float((np.sum(self.peaks) + np.max(np.abs(rem))) / largest)
        rnd = self.rounding_margin * (
            _ROUNDING_FLOOR + _ROUNDING_PER_CONDITION * cond
        )
        if rnd > self.tolerance:
            raise RKEWindowConditioningError(
                f"rounding {rnd:.1e} expected from {self.coefficients.size} terms "
                f"at theta={self.theta:g} (cond={cond:.1e}) > {self.tolerance:.1e}"
            )
        return _UnitValues(order, rem, vals, largest, cond, rnd)


def _assemble_chosen(
    split: _UnitSplit, probe: np.ndarray, order: int
) -> _UnitValues | None:
    try:
        res = split.assembled(order)
    except RKEWindowConditioningError:
        return None
    hi = split.integrate(max(order + 2, -(-5 * order // 4)), split.entry_ids[probe])
    chg = float(np.max(np.abs(res.remainder[probe] - hi))) / res.largest
    if chg + res.rounding > split.tolerance:
        return None
    return res._replace(quadrature=chg)


def _assemble_searched(
    split: _UnitSplit, probe: np.ndarray, order: int, margin: float
) -> _UnitValues:
    pids = split.entry_ids[probe]
    probed = split.integrate(16, pids) + split.term_sum[probe]
    sc = max(float(np.max(np.abs(probed))), 1e-300)
    share = 0.25 * split.tolerance
    while True:
        order, chg = _choose_remainder_order(
            lambda n: split.integrate(n, pids), sc, share / margin, order,
            repeats=1 if margin == 1.0 else 2,
        )
        res = split.assembled(order)
        if (q_est := margin * chg) + res.rounding <= split.tolerance:
            return res._replace(quadrature=q_est)
        share = min(split.tolerance - res.rounding, 0.5 * share)


def _assemble_given(split: _UnitSplit, order: int) -> _UnitValues:
    res = split.assembled(order)
    hi = split.integrate(max(order + 8, order * 3 // 2), split.entry_ids)
    q_est = _CALLER_MARGIN * float(np.max(np.abs(res.remainder - hi))) / res.largest
    if q_est + res.rounding > split.tolerance:
        raise RKEQuadratureError(
            f"error {q_est:.1e} from order {order} and {res.rounding:.1e} rounding, "
            f"together above {split.tolerance:.1e}"
        )
    return res._replace(quadrature=q_est)


def _chosen_a_priori(
    dim: int, kernel_type: str, q_order: int, theta: float, tolerance: float
) -> UnwindowedChoice | None:
    try:
        return choose_unwindowed_parameters(
            dim, kernel_type, q_order, theta, tolerance
        )
    except RKEParameterRangeError:
        return None


def _a_priori_estimate_or_none(
    dim: int, kernel_type: str, q_order: int, theta: float, p: int, order: int
) -> float | None:
    try:
        return unwindowed_a_priori_estimate(
            dim, kernel_type, q_order, theta, p, order
        )
    except RKEParameterRangeError:
        return None


def unwindowed_table_provenance(certificate: Mapping[str, Any]) -> dict[str, Any]:
    """Return scalar provenance fields of an unwindowed table certificate."""
    return {
        k: certificate[k] for k in _PROVENANCE_KEYS if certificate[k] is not None
    }


def _finalize_unit_values(
    base: NearFieldInteractionTable, ids: np.ndarray, uvals: np.ndarray,
    kernel_type: str, parameter: float, extent: float, level: int,
) -> NearFieldInteractionTable:
    yuk = kernel_type == "Yukawa"
    vals = extent * extent * (np.real(uvals) if yuk else uvals)
    tbl = _finalize_assembled_table(
        base, ids, np.ascontiguousarray(vals),
        np.float64 if yuk else np.complex128,
        source_box_extent=extent, source_box_level=level,
    )
    tbl._table_cache_request_kernel_type = kernel_type  # type: ignore[attr-defined]
    tbl._table_kernel_parameters = {"lam" if yuk else "k": parameter}  # type: ignore[attr-defined]
    return tbl


def assemble_unwindowed_parameterized_table(
    cache_path: str | pathlib.Path, dim: int, kernel_type: str, q_order: int,
    parameter: float, *, source_box_level: int = 0, root_extent: float = 2.0,
    tolerance: float = 1.0e-10, p_star: int | None = None,
    smooth_quad_order: int | None = None, force_term_recompute: bool = False,
) -> tuple[NearFieldInteractionTable, dict[str, Any]]:
    """Assemble a fixed-parameter Helmholtz or Yukawa table without a window."""
    dim, q_order = _req_int("dim", dim, 2, 3), _req_int("q_order", q_order, 1)
    lvl = _req_int("source_box_level", source_box_level, 0)
    if np.iscomplexobj(parameter) and np.any(np.imag(parameter) != 0.0):
        raise ValueError(
            f"unwindowed assembly takes real parameters, got {parameter!r}"
        )
    param, tol = _req_pos("parameter", parameter), _req_pos("tolerance", tolerance)
    ext = _box_extent(root_extent, lvl)
    theta = param * ext
    _squared_parameter(kernel_type, 1.0)
    limit = unwindowed_theta_limit(dim, tol)
    if theta > limit * (1.0 + WINDOW_COVERAGE_RELATIVE_TOLERANCE):
        raise RKEParameterRangeError(
            f"theta = {theta:g} exceeds {limit:g} for {tol:.1e} in {dim}D"
        )
    if p_star is not None:
        p_star = _require_terms(p_star)
    if smooth_quad_order is not None:
        smooth_quad_order = _req_int("smooth_quad_order", smooth_quad_order, 1)
    choice = None
    if p_star is None and smooth_quad_order is None:
        choice = _chosen_a_priori(dim, kernel_type, q_order, theta, tol)
    else:
        p_chk = _automatic_terms(theta) if p_star is None else p_star
        o_chk = (
            _ORDER_LADDER[-1] if smooth_quad_order is None else smooth_quad_order
        )
        est = _a_priori_estimate_or_none(
            dim, kernel_type, q_order, theta, p_chk, o_chk
        )
        if est is not None and est > tol:
            ch = _chosen_a_priori(dim, kernel_type, q_order, theta, tol)
            adv = (
                "no setting is known to reach it" if ch is None
                else f"p_star={ch.p_star} and "
                f"smooth_quad_order={ch.smooth_quad_order} should reach it"
            )
            at_o = (
                "at any order" if smooth_quad_order is None
                else f"at smooth_quad_order={smooth_quad_order}"
            )
            msg = (
                f"estimated error {est:.1e} for {p_chk} stored terms {at_o}, "
                f"theta={theta:g}, is above the requested {tol:.1e}; {adv}"
                if math.isfinite(est)
                else f"no error estimate for {p_chk} stored terms {at_o}, "
                f"theta={theta:g}; {adv}"
            )
            warnings.warn(msg, stacklevel=2)

    base, ids = _unit_skeleton(dim, q_order)
    stored: dict[int, np.ndarray] = {}

    def _split(p: int, margin: float = 1.0) -> _UnitSplit:
        for m in range(p):
            if m not in stored:
                stored[m] = _build_or_load_power_term(
                    cache_path, base, ids, _term_name(dim, m),
                    force_recompute=force_term_recompute,
                )
        return _UnitSplit(
            base, ids, np.stack([stored[m] for m in range(p)]),
            unwindowed_coefficients(dim, kernel_type, theta, p),
            unwindowed_remainder_profile(dim, kernel_type, theta, p),
            theta, tol, margin,
        )

    probe = _probe_positions(base, ids)
    source, parts, res = "rule", None, None
    if choice is not None:
        parts = _split(choice.p_star)
        res = _assemble_chosen(parts, probe, choice.smooth_quad_order)
    if parts is None or res is None:
        auto_p = _automatic_terms(theta)
        p_use = auto_p if p_star is None else p_star
        margin = 1.0 if p_use == auto_p else _CALLER_MARGIN
        parts = _split(p_use, margin)
        if smooth_quad_order is None:
            source = "search" if p_star is None else "caller"
            res = _assemble_searched(parts, probe, q_order + 2, margin)
        else:
            source = "caller"
            res = _assemble_given(parts, smooth_quad_order)
    p = int(parts.coefficients.size)
    ap = _a_priori_estimate_or_none(dim, kernel_type, q_order, theta, p, res.order)
    if ap is not None and not math.isfinite(ap):
        ap = None
    area = ext * ext
    tbl = _finalize_unit_values(base, ids, res.values, kernel_type, param, ext, lvl)
    cert = {
        "method": UNWINDOWED_PROVENANCE_METHOD, "kernel_type": kernel_type,
        "parameter": param, "theta": theta, "theta_limit": limit, "tolerance": tol,
        "dim": dim, "q_order": q_order, "source_box_level": lvl, "p_star": p,
        "smooth_quad_order": res.order,
        "coefficients": [float(c) for c in parts.coefficients],
        "per_channel_peak": [float(area * pk) for pk in parts.peaks],
        "remainder_peak": area * float(np.max(np.abs(res.remainder))),
        "cancellation_factor": float(
            np.max(np.abs(parts.coefficients) @ np.abs(parts.terms)) / res.largest
        ),
        "condition_number": res.condition, "quadrature_estimate": res.quadrature,
        "rounding_estimate": res.rounding,
        "error_estimate": res.quadrature + res.rounding,
        "a_priori_estimate": ap,
        "a_priori_safety_factor": None if ap is None else UNWINDOWED_SAFETY_FACTOR,
        "setting_source": source, "truncation_tail_bound": 0.0,
        "assembled_max_abs_imag": float(area * np.max(np.abs(np.imag(res.values)))),
        "channel_builder": "identity",
    }
    for k, v in unwindowed_table_provenance(cert).items():
        setattr(tbl, f"provenance_{k}", v)
    return tbl, cert
