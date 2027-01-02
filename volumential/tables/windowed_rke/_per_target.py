# SPDX-License-Identifier: MIT
"""Per-target unwindowed RKE tables and polynomial-reduced stored powers."""

from __future__ import annotations

import hashlib
import math
import pathlib
from dataclasses import dataclass
from functools import lru_cache
from itertools import pairwise
from types import MappingProxyType
from typing import TYPE_CHECKING, Any

import numpy as np

from volumential.mesh.lagrange import evaluate_lagrange_basis_1d_all
from volumential.tables.identity.legendre import accurate_gauss_rule
from volumential.tables.windowed_rke._core import (
    RKEParameterRangeError,
    _box_extent,
    _build_radial_ppoly,
    _load_channel_data,
    _RadialProfile,
    _real_parameter_unit_kernel,
    _req_int,
    _smooth_remainder_entry_values,
    _store_channel_data,
)
from volumential.tables.windowed_rke._unwindowed import (
    MAX_UNWINDOWED_TERMS,
    _build_or_load_power_term,
    _coefficient_sizes,
    _entry_targets,
    _finalize_unit_values,
    _require_kernel_type,
    _require_positive_real,
    _term_name,
    _unit_gl,
    _unit_skeleton,
    _validate_unwindowed_args,
    unwindowed_coefficients,
    unwindowed_remainder_profile,
    unwindowed_table_provenance,
)


if TYPE_CHECKING:
    from collections.abc import Callable, Mapping, Sequence

    from volumential.tables.table import NearFieldInteractionTable


#: Provenance ``method`` identifier for per-target unwindowed RKE tables.
UNWINDOWED_PER_TARGET_PROVENANCE_METHOD = "unwindowed_rke_per_target"
#: Calibrated quadrature-order ranges per spatial dimension.
UNWINDOWED_PER_TARGET_ORDERS: Mapping[int, tuple[int, int]] = MappingProxyType(
    {2: (2, 12), 3: (2, 6)}
)
#: Largest ``theta`` supported by per-target unwindowed assembly.
UNWINDOWED_PER_TARGET_MAX_THETA = 32.0
#: Smallest tolerance supported by per-target unwindowed assembly.
UNWINDOWED_PER_TARGET_SMALLEST_TOLERANCE = 1.0e-10
#: Safety factor between the per-target estimate and requested tolerance.
UNWINDOWED_PER_TARGET_SAFETY_FACTOR = 2.0

#: Power indices reduced by truncated even Chebyshev polynomials.
REDUCED_POWERS = tuple(range(1, MAX_UNWINDOWED_TERMS))
#: Extent margin ``D / r_max`` for the Chebyshev reduction interval.
EXTENT_MARGIN = 1.1

_REDUCED_POWER_FORMAT_VERSION, _CELL_DEGREE, _BLOCK = 1, 15, 8192
_PROFILE_BLOCK, _NODE_BLOCK, _INTERPOLATE_FROM = 16384, 2_000_000, 100_000
_LOOSEST_TOLERANCE, _SMALLEST_THETA = 1.0e-4, 1.0e-3
_UNIT_ROUNDOFF, _STORED_ERROR, _SECOND_SET_ORDER = 2.0**-53, 2.0e-13, 20
_ORDERS = MappingProxyType({
    2: (8, 12, 16, 20, 24, 28, 32, 40, 48, 56, 64, 80, 96, 112, 128, 160, 192),
    3: (8, 12, 16, 20, 24, 28, 32, 40, 48, 56, 64, 80, 96, 112, 128),
})
_LATTICE_SUMS = MappingProxyType({
    2: (6.027, 4.659, 4.281, 4.132, 4.064, 4.032),
    3: (16.53, 8.402, 6.946, 6.426, 6.202, 6.098),
})


@dataclass(frozen=True)
class PowerSet:
    """One stored set of reduced-power integrals and the Gauss orders it serves."""

    lowest_order: int
    degree: int
    extent: float
    stored: np.ndarray


@dataclass(frozen=True, eq=False)
class UnwindowedPerTargetChoice:
    """Per-target term counts, quadrature orders, and error estimates."""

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
        """Largest estimated total error across all targets."""
        return float(np.max(self.quadrature_estimates + self.rounding_estimates))

    @property
    def groups(self) -> tuple[tuple[int, int, int], ...]:
        """``(p_star, smooth_quad_order, target_count)`` for each setting."""
        sets, cnts = np.unique(
            np.stack([self.p_star, self.smooth_quad_order]),
            axis=1, return_counts=True,
        )
        return tuple(
            (int(p), int(n), int(c)) for p, n, c in zip(*sets, cnts, strict=True)
        )


def _multiprecision(digits: int) -> Any:
    from mpmath import MPContext

    ctx = MPContext()
    ctx.dps = digits
    return ctx


def _chebyshev_coefficients(mp: Any, dim: int, m: int, degree: int) -> list[Any]:
    res = []
    for k in range(degree // 2 + 1):
        if dim == 3:
            s = mp.mpf(2 * m - 1)
            val = (
                2 * mp.gamma(s + 1) / 2**s
                * mp.rgamma(s / 2 + k + 1) * mp.rgamma(s / 2 - k + 1)
            )
        elif k <= m:
            val = (
                2 * mp.factorial(2 * m) / mp.mpf(4) ** m
                / mp.factorial(m + k) / mp.factorial(m - k)
                * (mp.psi(0, 2 * m + 1) - mp.log(2)
                   - (mp.psi(0, m + k + 1) + mp.psi(0, m - k + 1)) / 2)
            )
        else:
            val = (
                mp.factorial(2 * m) * (-1) ** (k - m - 1) * mp.factorial(k - m - 1)
                / mp.mpf(4) ** m / mp.factorial(m + k)
            )
        res.append(val / 2 if k == 0 else val)
    return res


def _rest_of_series(mp: Any, dim: int, m: int, coeffs: list[Any], x: Any) -> Any:
    t, b1, b2 = 4 * x * x - 2, mp.mpf(0), mp.mpf(0)
    for a in coeffs[:0:-1]:
        b1, b2 = a + t * b1 - b2, b1
    pw = x ** (2 * m - 1) if dim == 3 else x ** (2 * m) * mp.log(x)
    return pw - (coeffs[0] + t / 2 * b1 - b2)


@lru_cache(maxsize=64)
def _radial_edges(dim: int, degree: int) -> np.ndarray:
    cnt, end = 16 if degree <= 16 else 32, 1.0 / EXTENT_MARGIN
    edges = [i / cnt for i in range(cnt) if i / cnt < end] + [end]
    if dim == 2:
        edges[1:1] = [2.0**-j / cnt for j in range(10, 0, -1)]
    res = np.array(edges)
    res.setflags(write=False)
    return res


def _radial_coefficients(dim: int, degree: int) -> np.ndarray:
    mp, cnt = _multiprecision(45), _CELL_DEGREE + 1
    ang = (np.arange(cnt) + 0.5) * np.pi / cnt
    xform = np.cos(np.outer(np.arange(cnt), ang)) * 2.0 / cnt
    xform[0] *= 0.5
    edges = _radial_edges(dim, degree)
    vals = np.empty((len(REDUCED_POWERS), edges.size - 1, cnt))
    pts = [
        [
            (mp.mpf(lo) + mp.mpf(hi)) / 2
            + (mp.mpf(hi) - mp.mpf(lo)) / 2 * mp.mpf(float(c))
            for c in np.cos(ang)
        ]
        for lo, hi in pairwise(edges)
    ]
    for i, m in enumerate(REDUCED_POWERS):
        ser = _chebyshev_coefficients(mp, dim, m, degree)
        for j, row in enumerate(pts):
            vals[i, j] = [float(_rest_of_series(mp, dim, m, ser, x)) for x in row]
    return vals @ xform.T


@lru_cache(maxsize=64)
def reduced_power_peaks(dim: int, degree: int) -> np.ndarray:
    """Largest ``|x^s [log x] - series|`` on ``[0, 1/EXTENT_MARGIN]`` per power."""
    mp = _multiprecision(30)
    x = np.linspace(0.0, 1.0 / EXTENT_MARGIN, 257)
    cheb = np.cos(2.0 * np.outer(np.arccos(x), np.arange(degree // 2 + 1)))
    lg = np.log(np.where(x > 0.0, x, 1.0))
    peaks = np.array([
        float(np.max(np.abs(
            (x ** (2 * m - 1) if dim == 3 else x ** (2 * m) * lg)
            - cheb @ np.array(
                [float(a) for a in _chebyshev_coefficients(mp, dim, m, degree)]
            )
        )))
        for m in REDUCED_POWERS
    ])
    peaks.setflags(write=False)
    return peaks


class ReducedPowers:
    """Polynomial-reduced radial functions ``h_1, ..., h_5`` on ``[0, D]``."""

    def __init__(
        self, dim: int, degree: int, extent: float, coefficients: np.ndarray
    ) -> None:
        self.dim, self.degree, self.extent = dim, degree, extent
        self.coefficients, self.edges = coefficients, _radial_edges(dim, degree)
        self.scales = np.array([
            extent ** (2 * m - 1 if dim == 3 else 2 * m) for m in REDUCED_POWERS
        ])

    def __call__(self, r: np.ndarray, count: int | None = None) -> np.ndarray:
        """Evaluate the first *count* reduced powers at distances *r*."""
        x = np.ravel(r) / self.extent
        cnt = len(REDUCED_POWERS) if count is None else count
        out = np.empty((cnt, x.size))
        for lo_i in range(0, x.size, _BLOCK):
            blk = slice(lo_i, lo_i + _BLOCK)
            cell = np.clip(
                np.searchsorted(self.edges, x[blk], side="right") - 1,
                0, self.edges.size - 2,
            )
            lo, hi = self.edges[cell], self.edges[cell + 1]
            t = 2.0 * ((x[blk] - lo) / (hi - lo)) - 1.0
            for i in range(cnt):
                c = self.coefficients[i]
                b1, b2 = c[:, _CELL_DEGREE].take(cell), 0.0
                for k in range(_CELL_DEGREE - 1, 0, -1):
                    b1, b2 = c[:, k].take(cell) + 2.0 * t * b1 - b2, b1
                out[i, blk] = self.scales[i] * (c[:, 0].take(cell) + t * b1 - b2)
        return out.reshape((cnt, *np.shape(r)))


def _graded_offsets(
    lo: float, hi: float, first: float, count: int, widest: float
) -> tuple[np.ndarray, np.ndarray]:
    x, w = _unit_gl(count)
    offs, wts = [], []
    for sgn, end in ((-1.0, -lo), (1.0, hi)):
        a, wd = 0.0, min(first, widest)
        while end - a > 1.0e-13:
            b = end if end - (b0 := min(a + wd, end)) < 0.3 * wd else b0
            offs.append(sgn * (a + (b - a) * x))
            wts.append((b - a) * w)
            a, wd = b, min(2.0 * wd, widest)
    return np.concatenate(offs), np.concatenate(wts)

def _cone_rule(dim: int, count: int) -> tuple[np.ndarray, np.ndarray]:
    x, w = _unit_gl(count)
    if dim == 3:
        return x, w * x * x
    y, v = _unit_gl(count + count // 2)
    u = np.concatenate([0.125 * y**3, *(lo + lo * x for lo in (0.125, 0.25, 0.5))])
    wu = np.concatenate([0.375 * y**2 * v, *(lo * w for lo in (0.125, 0.25, 0.5))])
    return u, wu * u


def _box_integrals(
    nodes: np.ndarray, target: Sequence[float] | np.ndarray,
    functions: Callable[[np.ndarray], np.ndarray], *,
    tangential: int = 14, radial: int = 36, widest: float = 0.5,
) -> np.ndarray:
    """Integrate radial *functions* against all Lagrange modes over ``[0, 1]^d``."""
    x = np.asarray(target, dtype=np.float64)
    dim, q = x.size, nodes.size

    def _modes(y: np.ndarray) -> np.ndarray:
        return np.moveaxis(evaluate_lagrange_basis_1d_all(nodes, y), 0, -1)

    foot = np.clip(x, 0.0, 1.0)
    dist, total = float(np.sqrt(np.sum((x - foot) ** 2))), 0.0
    if dist > 0.0:
        rules = [
            _graded_offsets(
                -foot[b], 1.0 - foot[b], 0.8 * dist, tangential, widest
            )
            for b in range(dim)
        ]
        basis = [_modes(foot[b] + o) * w[:, None] for b, (o, w) in enumerate(rules)]
        sq = [((foot[b] - x[b]) + o) ** 2 for b, (o, _) in enumerate(rules)]
        rest = sq[1] if dim == 2 else sq[1][:, None] + sq[2]
        nparts = 1 if dim == 2 else max(1, sq[0].size // 16)
        for some in np.array_split(np.arange(sq[0].size), nparts):
            r_b = np.sqrt(sq[0][some].reshape((-1,) + (1,) * (dim - 1)) + rest)
            vals = functions(r_b) @ basis[-1]
            if dim == 3:
                vals = np.matmul(basis[1].T, vals)
            total = total + np.tensordot(vals, basis[0][some], axes=((1,), (0,)))
        return np.moveaxis(np.asarray(total), -1, 1)

    u, wts = _cone_rule(dim, radial)
    for ax in range(dim):
        oth = [b for b in range(dim) if b != ax]
        for side in (0.0, 1.0):
            ht = abs(side - x[ax])
            rules = [
                _graded_offsets(-x[b], 1.0 - x[b], 0.8 * ht, tangential, widest)
                for b in oth
            ]
            norm = _modes(x[ax] + u * (side - x[ax])) * (wts * ht)[:, None]
            basis = [
                _modes(x[b] + u[:, None] * o) * w[:, None]
                for b, (o, w) in zip(oth, rules, strict=True)
            ]
            sq = [o * o for o, _ in rules]
            face = np.sqrt(ht * ht + (sq[0] if dim == 2 else sq[0][:, None] + sq[1]))
            for some in np.array_split(np.arange(u.size), 1 if dim == 2 else 6):
                vals = functions(u[some].reshape((-1,) + (1,) * (dim - 1)) * face)
                if dim == 2:
                    vals = np.matmul(vals[:, :, None, :], basis[0][some])[:, :, 0]
                else:
                    vals = np.matmul(
                        basis[0][some].swapaxes(1, 2),
                        np.matmul(vals, basis[1][some]),
                    )
                part = np.tensordot(vals, norm[some], axes=((1,), (0,)))
                total = total + np.moveaxis(part, -1, 1 + ax)
    return np.asarray(total).reshape((-1,) + (q,) * dim)


box_integrals = _box_integrals


def reduced_degree(q_order: int, lowest_order: int) -> int:
    """Largest even polynomial degree ``N <= 2 * lowest_order - q_order``."""
    return 2 * ((2 * lowest_order - q_order) // 2)


def _cache_file(
    cache_path: str | pathlib.Path, kind: str, key: str
) -> pathlib.Path:
    raw = f"v{_REDUCED_POWER_FORMAT_VERSION}|{kind}|{key}".encode("ascii")
    dig = hashlib.sha256(raw).hexdigest()[:24]
    return pathlib.Path(f"{cache_path}.powers") / f"{kind}_{dig}.npz"


def load_or_build_reduced_powers(
    cache_path: str | pathlib.Path, dim: int, degree: int, extent: float,
    *, force_recompute: bool = False,
) -> ReducedPowers:
    """Load or build cached polynomial-reduced radial power functions."""
    fpath = _cache_file(cache_path, "radial", f"d{dim}|n{degree}")
    shape = (
        len(REDUCED_POWERS), _radial_edges(dim, degree).size - 1, _CELL_DEGREE + 1
    )
    ids = np.arange(math.prod(shape[1:]), dtype=np.int64)
    data = None if force_recompute else _load_channel_data(fpath, ids, shape[0])
    if data is None:
        data = np.ascontiguousarray(
            _radial_coefficients(dim, degree)
        ).reshape(shape[0], -1)
        _store_channel_data(fpath, ids, data)
    return ReducedPowers(dim, degree, extent, data.reshape(shape))


def load_or_build_set(
    cache_path: str | pathlib.Path, functions: ReducedPowers, nodes: np.ndarray,
    entry_ids: np.ndarray, target_of_entry: np.ndarray,
    mode_of_entry: np.ndarray, positions: np.ndarray, *,
    force_recompute: bool = False,
) -> np.ndarray:
    """Load or compute cached reduced-power integrals for *entry_ids*."""
    dim = functions.dim
    fpath = _cache_file(
        cache_path, "reduced",
        f"d{dim}|q{nodes.size}|n{functions.degree}|e{functions.extent:.17g}",
    )
    if not force_recompute and (
        saved := _load_channel_data(fpath, entry_ids, len(REDUCED_POWERS))
    ) is not None:
        return saved
    used, row = np.unique(target_of_entry, return_inverse=True)
    ctr = positions[used] - 0.5
    axes = np.argsort(-np.abs(ctr), axis=1, kind="stable")
    folded = np.take_along_axis(np.abs(ctr), axes, axis=1)
    _, first, img = np.unique(
        np.round(folded, 11), axis=0, return_index=True, return_inverse=True
    )
    modes = np.take_along_axis(
        np.where(ctr[row] < 0.0, nodes.size - 1 - mode_of_entry, mode_of_entry),
        axes[row], axis=1,
    )
    img = np.ravel(img)[row]
    slow = functions.degree < 4.0 * functions.extent
    cfg = (
        {"tangential": 16, "radial": 28, "widest": 0.35} if dim == 2
        else {"tangential": (10 if slow else 14) + 2 * (nodes.size > 4),
              "radial": 24 if slow else 28, "widest": 0.5}
    )
    data = np.empty((len(REDUCED_POWERS), entry_ids.size))
    for i, rep in enumerate(first):
        ent = np.flatnonzero(img == i)
        vals = box_integrals(nodes, 0.5 + folded[rep], functions, **cfg)
        data[:, ent] = vals[(slice(None), *modes[ent].T)]
    _store_channel_data(fpath, entry_ids, data)
    return data


def unit_nodes(q_order: int) -> np.ndarray:
    """Gauss-Legendre nodes of the source modes on ``[0, 1]``."""
    return _unit_gl(q_order)[0]


@dataclass(frozen=True)
class _ModeNumbers:
    chebyshev: float
    peak: float
    integral: float


@lru_cache(maxsize=64)
def _mode_numbers(dim: int, q_order: int) -> _ModeNumbers:
    nodes, cnt = unit_nodes(q_order), 4 * q_order
    ang = (np.arange(cnt) + 0.5) * np.pi / cnt
    vals = evaluate_lagrange_basis_1d_all(nodes, 0.5 * (1.0 + np.cos(ang)))
    xform = np.cos(np.outer(np.arange(q_order), ang)) * 2.0 / cnt
    xform[0] *= 0.5
    sizes = np.abs(
        evaluate_lagrange_basis_1d_all(nodes, (np.arange(2000) + 0.5) / 2000)
    )
    return _ModeNumbers(
        float(np.max(np.sum(np.abs(vals @ xform.T), axis=1))) ** dim,
        float(np.max(sizes)) ** dim,
        float(np.max(np.mean(sizes, axis=1))) ** dim,
    )


@lru_cache(maxsize=4096)
def scaled_size(dim: int, kernel_type: str, q_order: int, theta: float) -> float:
    """Estimate ``theta^2`` times the largest central-target table entry."""
    nodes = unit_nodes(q_order)
    ctr = nodes[np.argmin(np.abs(nodes - 0.5))]
    knl = _real_parameter_unit_kernel(dim, kernel_type, theta)[2]
    vals = _box_integrals(
        nodes, np.full(dim, ctr), lambda r: np.asarray(knl(r))[None],
        tangential=8, radial=20,
    )
    return theta * theta * float(np.max(np.abs(vals)))


def _leading_term_integrals(
    dim: int, modes: _ModeNumbers, farthest: float
) -> tuple[float, float]:
    vol = modes.integral / modes.peak
    if dim == 3:
        rad = (vol / (4.0 / 3.0 * math.pi)) ** (1.0 / 3.0)
        return 2.0 * math.pi * rad**2 * modes.peak, 4.0 * math.pi * rad * modes.peak
    rad = min(1.0, math.sqrt(vol / math.pi))
    near = math.pi * rad**2 * (0.5 - math.log(rad)) * modes.peak
    return (
        near + modes.integral * math.log(max(farthest, 1.0)),
        2.0 * math.pi * rad * modes.peak,
    )


class _Targets:
    def __init__(self, positions: np.ndarray) -> None:
        self.positions = positions
        gap = np.maximum(np.maximum(positions - 1.0, -positions), 0.0)
        sq = np.sum(gap * gap, axis=1)
        self.distance = np.sqrt(sq)
        far = np.maximum(np.abs(positions), np.abs(positions - 1.0))
        self.farthest = np.sqrt(np.sum(far * far, axis=1))
        ht = np.sqrt(np.maximum(sq[:, None] - gap * gap, 0.0))
        z = 2.0 * (positions + 1j * ht) - 1.0
        rt = np.sqrt(z * z - 1.0)
        rho = np.maximum(np.abs(z + rt), np.abs(z - rt))
        self.log_rho = np.log(np.maximum(rho, 1.0)).T


@lru_cache(maxsize=32)
def _near_targets(dim: int, q_order: int) -> _Targets:
    return _Targets(_entry_targets(*_unit_skeleton(dim, q_order))[0])


class _Estimates:
    def __init__(
        self, dim: int, kernel_type: str, q_order: int, theta: float
    ) -> None:
        theta = max(theta, _SMALLEST_THETA)
        self.dim, self.q_order, self.theta = dim, q_order, theta
        self.yukawa = kernel_type == "Yukawa"
        self.modes = _mode_numbers(dim, q_order)
        self.size = scaled_size(dim, kernel_type, q_order, theta)
        self.coefficients = _coefficient_sizes(dim, theta)

    def _wave(self, order: int) -> float:
        k = 2 * order - self.q_order + 1
        amp = 0.25 if self.dim == 2 else self.theta / (4.0 * math.pi)
        exp = k * math.log(self.theta / 4.0) - math.lgamma(k + 1.0)
        return self.theta**2 / self.size * amp * math.exp(min(exp, 700.0))

    def _attenuation(self, targets: _Targets) -> Any:
        return np.exp(-self.theta * targets.distance) if self.yukawa else 1.0

    def split(self, order: int) -> np.ndarray:
        k = 2 * order - self.q_order + 1
        tau = self.theta / (2.0 * k)
        if tau >= 1.0:
            return np.full(MAX_UNWINDOWED_TERMS, math.inf)
        p = np.arange(1, MAX_UNWINDOWED_TERMS + 1)
        res = (
            self.modes.chebyshev * np.array(_LATTICE_SUMS[self.dim])
            * tau ** (2 * p + 2)
            / (self.size * (1.0 if self.yukawa else 1.0 - tau * tau))
        ) + self._wave(order)
        if self.dim == 2:
            res[2 * p - 2 > 2 * order - self.q_order] = math.inf
        return res

    def plain(self, order: int, targets: _Targets) -> np.ndarray:
        k = 2 * order - self.q_order + 1
        tau = self.theta / (2.0 * k)
        if tau >= 1.0:
            return np.full(targets.distance.size, math.inf)
        dec = k * (1.0 if self.yukawa else math.sqrt(1.0 - tau * tau))
        res = (
            self.modes.chebyshev * tau * tau / self.size
            * np.sum(np.exp(-dec * targets.log_rho), axis=0)
        )
        return res + self._wave(order) * self._attenuation(targets)

    def plain_rounding(self, targets: _Targets) -> np.ndarray:
        sz, sl = _leading_term_integrals(
            self.dim, self.modes, float(np.max(targets.farthest))
        )
        d_cl = np.maximum(targets.distance, 1e-100) ** (self.dim - 1)
        slopes = np.minimum(sl, self.modes.integral / d_cl)
        cnt = self.dim + 2 + self.theta * targets.farthest
        return (
            self.theta**2 / self.size * self.coefficients[0] * _UNIT_ROUNDOFF
            * self._attenuation(targets) * (cnt * sz + math.sqrt(self.dim) * slopes)
        )

    def split_rounding(self, stored: PowerSet) -> np.ndarray:
        sz = _leading_term_integrals(self.dim, self.modes, stored.extent)[0]
        cnt = self.dim + 2
        lead = self.coefficients[0] * sz * (
            _STORED_ERROR + (cnt + self.theta * stored.extent) * _UNIT_ROUNDOFF
        )
        pws = np.array([
            2 * m - 1 if self.dim == 3 else 2 * m for m in REDUCED_POWERS
        ])
        rest = (
            self.coefficients[1:MAX_UNWINDOWED_TERMS] * stored.extent**pws
            * reduced_power_peaks(self.dim, stored.degree) * self.modes.integral
            * (2 * cnt + math.sqrt(self.dim) * stored.degree) * _UNIT_ROUNDOFF
        )
        return self.theta**2 / self.size * (
            lead + np.concatenate([[0.0], np.cumsum(rest)])
        )


@lru_cache(maxsize=32)
def stored_power_sets(dim: int, q_order: int) -> tuple[PowerSet, PowerSet]:
    """Return the two cached target sets serving both kernels and all ``theta``."""
    tgts = _near_targets(dim, q_order)
    lim = (
        UNWINDOWED_PER_TARGET_SMALLEST_TOLERANCE
        / UNWINDOWED_PER_TARGET_SAFETY_FACTOR
    )
    scan = 2.0 ** (np.arange(42) / 8.0)
    orders = [n for n in _ORDERS[dim] if n > q_order]
    need = {n: np.zeros(tgts.distance.size, dtype=bool) for n in orders}
    for kt in ("Yukawa", "Helmholtz"):
        ests = [_Estimates(dim, kt, q_order, float(th)) for th in scan]
        for n in orders:
            ok = [i for i, e in enumerate(ests) if np.min(e.split(n)) <= lim]
            for e in ests[: min(max(ok, default=0) + 1, scan.size - 1) + 1]:
                need[n] |= e.plain(n, tgts) > lim
    sec = orders.index(_SECOND_SET_ORDER)
    res = []
    pairs = (
        (orders[0], orders[1 : max(sec, 2)]), (_SECOND_SET_ORDER, orders[sec:])
    )
    for first, chosen in pairs:
        st = np.logical_or.reduce([need[n] for n in chosen])
        st.setflags(write=False)
        ext = EXTENT_MARGIN * float(np.max(tgts.farthest[st]))
        res.append(PowerSet(first, reduced_degree(q_order, first), ext, st))
    return res[0], res[1]


def set_for_order(dim: int, q_order: int, order: int) -> PowerSet:
    """Return the stored :class:`PowerSet` serving Gauss *order*."""
    first, second = stored_power_sets(dim, q_order)
    return first if order < second.lowest_order else second


def choose_unwindowed_per_target_parameters(
    dim: int, kernel_type: str, q_order: int, theta: float, tolerance: float
) -> UnwindowedPerTargetChoice:
    """Choose per-target power counts and Gauss orders for an unwindowed table."""
    dim, kernel_type, q_order, theta = _validate_unwindowed_args(
        dim, kernel_type, q_order, theta
    )
    tol = _require_positive_real("tolerance", tolerance)
    if tol < UNWINDOWED_PER_TARGET_SMALLEST_TOLERANCE:
        raise RKEParameterRangeError(
            f"tolerance {tol:.1e} is below "
            f"{UNWINDOWED_PER_TARGET_SMALLEST_TOLERANCE:.0e}"
        )
    lo, hi = UNWINDOWED_PER_TARGET_ORDERS[dim]
    if not lo <= q_order <= hi:
        raise RKEParameterRangeError(
            f"per-target covers orders {lo} to {hi} in {dim}D, "
            f"not at order {q_order}"
        )
    if theta > UNWINDOWED_PER_TARGET_MAX_THETA:
        raise RKEParameterRangeError(
            f"theta = {theta:g} exceeds {UNWINDOWED_PER_TARGET_MAX_THETA:g}, "
            "the largest one calibrated"
        )
    lim = min(tol, _LOOSEST_TOLERANCE) / UNWINDOWED_PER_TARGET_SAFETY_FACTOR
    tgts = _near_targets(dim, q_order)
    est = _Estimates(dim, kernel_type, q_order, theta)
    cnt = tgts.distance.size
    terms, order = np.zeros(cnt, dtype=int), np.zeros(cnt, dtype=int)
    quad, rnd = np.full(cnt, math.inf), np.zeros(cnt)
    open_ = np.ones(cnt, dtype=bool)
    p_rnd, split_done = est.plain_rounding(tgts), False
    for n in (n for n in _ORDERS[dim] if n > q_order):
        pl = est.plain(n, tgts)
        done = open_ & (pl + p_rnd <= lim)
        order[done], quad[done], rnd[done] = n, pl[done], p_rnd[done]
        open_ &= ~done
        if not open_.any():
            break
        if split_done:
            continue
        st = set_for_order(dim, q_order, n)
        sp, sr = est.split(n), est.split_rounding(st)
        best = int(np.argmin(sp + sr))
        if sp[best] + sr[best] <= lim:
            split_done = True
            done = open_ & st.stored
            terms[done], order[done] = best + 1, n
            quad[done], rnd[done] = sp[best], sr[best]
            open_ &= ~done
            if not open_.any():
                break
    if open_.any():
        raise RKEParameterRangeError(
            f"no Gauss order up to {_ORDERS[dim][-1]} meets {tol:.1e} for "
            f"{kernel_type} q={q_order}, theta={theta:g} in {dim}D"
        )
    for arr in (terms, order, quad, rnd, tgts.positions):
        arr.setflags(write=False)
    return UnwindowedPerTargetChoice(
        dim, kernel_type, q_order, theta, tol, tgts.positions,
        terms, order, quad, rnd,
    )


class _Entries:
    def __init__(self, dim: int, q_order: int) -> None:
        self.dim, self.q_order = dim, q_order
        self.base, self.ids = _unit_skeleton(dim, q_order)
        self.positions, self.target = _entry_targets(self.base, self.ids)
        axes = np.asarray(self.base._get_all_mode_axes(), dtype=np.int64)
        np_, nq = int(self.base.n_pairs), int(self.base.n_q_points)
        self.mode = axes[(self.ids % np_) // nq]


class _StoredPowers:
    def __init__(
        self, cache_path: str | pathlib.Path, entries: _Entries,
        *, force_recompute: bool = False,
    ) -> None:
        self.cache_path, self.entries = cache_path, entries
        self.force_recompute = force_recompute
        self._sets: dict[int, tuple[ReducedPowers, np.ndarray, np.ndarray]] = {}

    def leading(self) -> np.ndarray:
        e = self.entries
        return _build_or_load_power_term(
            self.cache_path, e.base, e.ids, _term_name(e.dim, 0),
            force_recompute=self.force_recompute,
        )

    def reduced(
        self, stored: PowerSet
    ) -> tuple[ReducedPowers, np.ndarray, np.ndarray]:
        if stored.degree not in self._sets:
            e = self.entries
            fns = load_or_build_reduced_powers(
                self.cache_path, e.dim, stored.degree, stored.extent,
                force_recompute=self.force_recompute,
            )
            wh = np.flatnonzero(stored.stored[e.target])
            data = load_or_build_set(
                self.cache_path, fns, unit_nodes(e.q_order), e.ids[wh],
                e.target[wh], e.mode[wh], e.positions,
                force_recompute=self.force_recompute,
            )
            self._sets[stored.degree] = fns, wh, data
        return self._sets[stored.degree]


def build_unwindowed_per_target_terms(
    cache_path: str | pathlib.Path, dim: int, q_order: int, *,
    force_recompute: bool = False,
) -> int:
    """Build and cache all stored per-target reduced-power terms, returning bytes."""
    dim, q_order = _req_int("dim", dim, 2, 3), _req_int("q_order", q_order, 1)
    choose_unwindowed_per_target_parameters(dim, "Yukawa", q_order, 1.0, 1.0e-10)
    pws = _StoredPowers(
        cache_path, _Entries(dim, q_order), force_recompute=force_recompute
    )
    total = pws.leading().nbytes
    for st in stored_power_sets(dim, q_order):
        fns, _, data = pws.reduced(st)
        total += data.nbytes + fns.coefficients.nbytes
    return int(total)


def _integrate(
    entries: _Entries, chosen: np.ndarray, profile: _RadialProfile,
    order: int, nearest: float,
) -> np.ndarray:
    tgts, inv = np.unique(entries.target[chosen], return_inverse=True)
    nodes = order**entries.dim
    if tgts.size * nodes >= _INTERPOLATE_FROM:
        pos = entries.positions[tgts]
        far = np.maximum(np.abs(pos), np.abs(pos - 1.0))
        farthest = float(np.sqrt(np.max(np.sum(far * far, axis=1))))
        profile = _build_radial_ppoly(
            profile, nearest, farthest, 0.5 * (nearest + farthest),
            deg=14, tol=4.0e-14,
        )
    base_prof = profile

    def _blocked(r: Any) -> np.ndarray:
        fl = np.ravel(r)
        return np.concatenate([
            np.asarray(base_prof(fl[i : i + _PROFILE_BLOCK]))
            for i in range(0, fl.size, _PROFILE_BLOCK)
        ]).reshape(np.shape(r))

    res = np.empty(chosen.size, dtype=np.complex128)
    step = max(1, _NODE_BLOCK // nodes)
    for lo in range(0, tgts.size, step):
        some = np.flatnonzero((inv >= lo) & (inv < lo + step))
        res[some] = _smooth_remainder_entry_values(
            entries.base, entries.ids[chosen[some]], _blocked, order,
            gauss_rule=accurate_gauss_rule, interpolate=False,
        )
    return res


def assemble_unwindowed_per_target_table(
    cache_path: str | pathlib.Path, dim: int, kernel_type: str, q_order: int,
    parameter: float, *, source_box_level: int = 0, root_extent: float = 2.0,
    tolerance: float = 1.0e-10, force_term_recompute: bool = False,
) -> tuple[NearFieldInteractionTable, dict[str, Any]]:
    """Assemble a per-target unwindowed Helmholtz/Yukawa table (``theta <= 32``)."""
    dim, q_order = _req_int("dim", dim, 2, 3), _req_int("q_order", q_order, 1)
    kernel_type = _require_kernel_type(kernel_type)
    lvl = _req_int("source_box_level", source_box_level, 0)
    param = _require_positive_real("parameter", parameter)
    ext = _box_extent(root_extent, lvl)
    choice = choose_unwindowed_per_target_parameters(
        dim, kernel_type, q_order, param * ext, tolerance
    )
    entries = _Entries(dim, q_order)
    pws = _StoredPowers(cache_path, entries, force_recompute=force_term_recompute)
    uvals = np.empty(entries.ids.size, dtype=np.complex128)
    parts = np.zeros(entries.ids.size)
    dist = _near_targets(dim, q_order).distance
    for p, order, _ in choice.groups:
        grp = (choice.p_star == p) & (choice.smooth_quad_order == order)
        ch = np.flatnonzero(grp[entries.target])
        if p == 0:
            knl = _real_parameter_unit_kernel(dim, kernel_type, choice.theta)[2]
            uvals[ch] = _integrate(entries, ch, knl, order, float(np.min(dist[grp])))
            parts[ch] = np.abs(uvals[ch])
            continue
        coeffs = unwindowed_coefficients(dim, kernel_type, choice.theta, p)
        fns, wh, st = pws.reduced(set_for_order(dim, q_order, order))
        pl = np.searchsorted(wh, ch)
        if np.any(pl >= wh.size) or np.any(wh[pl] != ch):
            raise RuntimeError("stored powers lack a target of this table")
        terms = np.concatenate([
            coeffs[:1, None] * pws.leading()[None, ch],
            coeffs[1:, None] * st[: p - 1, pl],
        ])
        lead = unwindowed_remainder_profile(dim, kernel_type, choice.theta, 1)
        rest = coeffs[1:]

        def _rem(
            r: Any, _ld: Any = lead, _rs: np.ndarray = rest,
            _fn: ReducedPowers = fns,
        ) -> np.ndarray:
            ra = np.asarray(r, dtype=np.float64)
            v = np.asarray(_ld(ra))
            if _rs.size == 0:
                return v
            return v - np.tensordot(_rs, _fn(ra, _rs.size), axes=1)

        rem = _integrate(entries, ch, _rem, order, 0.0)
        uvals[ch] = rem + np.sum(terms, axis=0)
        parts[ch] = np.abs(rem) + np.sum(np.abs(terms), axis=0)
    if not np.all(np.isfinite(uvals)):
        raise RuntimeError("unwindowed assembly produced non-finite entries")
    largest = max(float(np.max(np.abs(uvals))), 1.0e-300)
    tbl = _finalize_unit_values(
        entries.base, entries.ids, uvals, kernel_type, param, ext, lvl
    )
    cert = {
        "method": UNWINDOWED_PER_TARGET_PROVENANCE_METHOD,
        "kernel_type": kernel_type, "parameter": param, "theta": choice.theta,
        "theta_limit": UNWINDOWED_PER_TARGET_MAX_THETA,
        "tolerance": choice.tolerance, "dim": dim, "q_order": q_order,
        "source_box_level": lvl, "p_star": int(np.max(choice.p_star)),
        "smooth_quad_order": int(np.max(choice.smooth_quad_order)),
        "settings": choice.groups,
        "condition_number": float(np.max(parts)) / largest,
        "quadrature_estimate": float(np.max(choice.quadrature_estimates)),
        "rounding_estimate": float(np.max(choice.rounding_estimates)),
        "error_estimate": choice.a_priori_estimate,
        "a_priori_estimate": choice.a_priori_estimate,
        "a_priori_safety_factor": choice.safety_factor, "setting_source": "rule",
        "truncation_tail_bound": 0.0,
        "assembled_max_abs_imag": float(
            ext * ext * np.max(np.abs(np.imag(uvals)))
        ),
        "channel_builder": "identity",
    }
    for k, v in unwindowed_table_provenance(cert).items():
        setattr(tbl, f"provenance_{k}", v)
    return tbl, cert
