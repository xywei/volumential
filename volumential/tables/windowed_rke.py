# SPDX-License-Identifier: MIT
"""Certified windowed reduced kernel expansion (RKE) near-field table assembly.

Separates a parameterized screened kernel (Helmholtz, Yukawa, or complex-damped)
into a parameter-independent family of singular Gaussian-windowed channels
``psi_m(r)`` and a smooth bounded remainder ``R(r)``. Channel families are built
jointly in milliseconds via batched 1D separable quadrature
and cached on disk; new parameters require
only cheap smooth Gauss-Legendre integration of ``R(r)`` and linear
recombination.
"""

from __future__ import annotations

import hashlib
import os
import pathlib
import tempfile
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np

from functools import lru_cache
from itertools import pairwise
from math import prod, sqrt
from numpy.polynomial import Polynomial
from volumential.mesh.lagrange import (
    barycentric_lagrange_weights,
    evaluate_lagrange_basis_1d_all,
)

if TYPE_CHECKING:
    from volumential.tables.table import NearFieldInteractionTable

_RadialProfile = Callable[[Any], Any]
_AssemblyResult = tuple["NearFieldInteractionTable", dict[str, Any]]

_EULER_GAMMA = 0.57721566490153286060651209008240243104215933593992
_EXPINT_CF_MAX_ITERATIONS = 500
_REAL_TABLE_IMAG_REL_TOL = 1.0e-12
_CHANNEL_CACHE_FORMAT_VERSION = 2

#: Relative tolerance on the closed coverage disk ``|zeta| <= (Theta / b)^2``.
WINDOW_COVERAGE_RELATIVE_TOLERANCE = 1.0e-12

#: Highest order the table manager's automatic builder assembles this way. It is
#: the highest one whose tables were measured against references.
MAX_AUTOMATIC_WINDOWED_ORDER = 8

#: Largest ``|parameter| * box_extent`` the automatic builder assembles, and
#: the ``window_theta`` it assembles with.
AUTOMATIC_WINDOW_THETA = 16.0

#: ``provenance_method`` of the tables :func:`build_windowed_table` makes.
WINDOWED_PROVENANCE_METHOD = "windowed_rke"


class RKEAssemblyError(RuntimeError):
    """Base exception for refused RKE near-field table assemblies."""


class RKEWindowCoverageError(RKEAssemblyError):
    """Raised when ``|zeta|^{1/2} * b`` exceeds the declared ``window_theta``."""


class RKEWindowConditioningError(RKEAssemblyError):
    """Raised when the windowed recombination condition number exceeds ``max_condition``."""


# {{{ input validation helpers


def _require_integer(name: str, value: Any, *, minimum: int = 0) -> int:
    if isinstance(value, (bool, np.bool_)):
        raise ValueError(f"{name} must be an integer, got {value!r}")
    try:
        ival = int(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{name} must be an integer, got {value!r}") from exc
    if ival != value or ival < minimum:
        raise ValueError(f"{name} must be an integer >= {minimum}, got {value!r}")
    return ival


def _require_dimension(dim: Any) -> int:
    d = _require_integer("dim", dim, minimum=2)
    if d not in (2, 3):
        raise ValueError(f"windowed RKE supports dim in (2, 3), got {dim!r}")
    return d


def _require_dim_q_order(dim: Any, q_order: Any) -> tuple[int, int]:
    return _require_dimension(dim), _require_integer("q_order", q_order, minimum=1)


def _require_finite_positive(name: str, value: Any) -> float:
    if isinstance(value, (bool, np.bool_)):
        raise ValueError(f"{name} must be a positive real number, got {value!r}")
    fval = float(value)
    if not (np.isfinite(fval) and fval > 0.0):
        raise ValueError(f"{name} must be finite and positive, got {value!r}")
    return fval


def _require_finite_nonzero_zeta(zeta: complex) -> complex:
    z = complex(zeta)
    if not (np.isfinite(z.real) and np.isfinite(z.imag)) or z == 0.0:
        raise ValueError("zeta must be finite and nonzero")
    return z


def _box_extent(root_extent: float, source_box_level: int) -> float:
    return _require_finite_positive(
        "box_extent", float(root_extent) * 0.5**source_box_level
    )


def _basis_l1_norms_1d(q_order: int, extent: float) -> np.ndarray:
    """1D L1 norms of the Gauss-Legendre cardinal basis on ``[0, extent]``."""
    q = _require_integer("q_order", q_order, minimum=1)
    h = _require_finite_positive("extent", extent)
    if q == 1:
        return np.array([h], dtype=np.float64)
    xi = 0.5 * h * (np.polynomial.legendre.leggauss(q)[0] + 1.0)
    bary_w = barycentric_lagrange_weights(xi)
    # Piecewise Gauss-Legendre over subintervals between roots resolves |L_k|
    gl_x, gl_w = np.polynomial.legendre.leggauss(max(16, 2 * q))
    cuts = np.concatenate(([0.0], xi, [h]))
    half = 0.5 * np.diff(cuts)[:, None]
    mid = 0.5 * (cuts[:-1] + cuts[1:])[:, None]
    pts = (mid + half * gl_x[None, :]).ravel()
    wts = (half * gl_w[None, :]).ravel()
    vals = evaluate_lagrange_basis_1d_all(xi, pts, weights=bary_w)
    return np.abs(vals) @ wts


def _basis_l1_norms(table_or_q, extent: float | None = None) -> np.ndarray:
    """Tensor-product L1 norms of the cardinal basis for *table* (or 1D if ``extent`` given)."""
    if extent is not None:
        return _basis_l1_norms_1d(int(table_or_q), float(extent))
    norms_1d = _basis_l1_norms_1d(
        int(table_or_q.quad_order), float(table_or_q.source_box_extent)
    )
    dim = int(table_or_q.dim)
    prod = norms_1d
    for _ in range(dim - 1):
        prod = np.multiply.outer(prod, norms_1d)
    return prod.ravel()


# }}}


# {{{ windowed channel profiles (joint vectorized evaluation)


def _generalized_exponential_integral_cf(order: float, x: np.ndarray) -> np.ndarray:
    """Evaluate ``E_order(x)`` for ``x > 1`` via Lentz continued fraction."""
    order = float(order)
    x = np.asarray(x, dtype=np.float64)
    tiny = 1.0e-300
    b = x + order
    c = np.full_like(x, 1.0 / tiny)
    d = 1.0 / b
    value = d.copy()
    for iteration in range(1, _EXPINT_CF_MAX_ITERATIONS + 1):
        num = -iteration * (iteration + order - 1.0)
        b = b + 2.0
        d = b + num * d
        d = np.where(np.abs(d) < tiny, tiny, d)
        c = b + num / c
        c = np.where(np.abs(c) < tiny, tiny, c)
        d = 1.0 / d
        update = d * c
        value = value * update
        if np.all(np.abs(update - 1.0) <= 8.0 * np.finfo(float).eps):
            return np.exp(-x) * value
    raise RuntimeError("generalized exponential-integral CF did not converge")


def _normalized_windowed_profiles_all(
    dim: int, p_star: int, r: np.ndarray, window_scale: float
) -> np.ndarray:
    """Evaluate all normalized channels ``psi_0..psi_{p_star-1}`` jointly.

    Computes ``erfc`` and ``exp`` once in 3D and shares recurrences across all
    ``p_star`` channels. Returns array of shape ``(p_star, *r.shape)``.
    """
    import scipy.special as sps

    r_arr = np.asarray(r, dtype=np.float64)
    orig_shape = r_arr.shape
    r_flat = r_arr.ravel()
    x = np.maximum((r_flat * r_flat) / (4.0 * window_scale), 1.0e-300)
    out = np.empty((p_star, r_flat.size), dtype=np.float64)

    if dim == 2:
        for m in range(p_star):
            out[m] = 0.5 * sps.expn(m + 1, x)
        return out.reshape((p_star, *orig_shape))

    # 3D: z_0 = sqrt(pi) * erfc(sqrt(x)) / sqrt(x)
    # Small x <= 1: upward recurrence z_m = (exp(-x) - x * z_{m-1}) / (m - 0.5)
    # Large x > 1: bidirectional Olver/Miller stability from crossover
    #   m_star = clip(floor(x - 0.5), 1, p_star - 1): evaluate CF at m_star,
    #   step downward for m < m_star ((m-0.5)/x <= 1) and upward for m > m_star
    #   (x/(m+0.5) < 1) so every recurrence step is strictly contractive.
    scale = (window_scale**-0.5) / (2.0 * np.sqrt(np.pi))
    sqrt_x = np.sqrt(x)
    z0 = np.sqrt(np.pi) * sps.erfc(sqrt_x) / sqrt_x
    out[0] = scale * z0
    if p_star == 1:
        return out.reshape((p_star, *orig_shape))

    large = x > 1.0
    small = ~large
    if np.any(small):
        xs = x[small]
        ex_s = np.exp(-xs)
        cur = z0[small]
        for m in range(1, p_star):
            cur = (ex_s - xs * cur) / (m - 0.5)
            out[m, small] = scale * cur
    if np.any(large):
        large_idx = np.flatnonzero(large)
        xl = x[large_idx]
        ex_l = np.exp(-xl)
        m_stars = np.clip(np.floor(xl - 0.5).astype(np.int64), 1, p_star - 1)
        for ms in np.unique(m_stars):
            sub = m_stars == ms
            sub_idx = large_idx[sub]
            xm, exm = xl[sub], ex_l[sub]
            cur0 = _generalized_exponential_integral_cf(float(ms) + 0.5, xm)
            out[ms, sub_idx] = scale * cur0
            cur = cur0
            for m in range(int(ms), 1, -1):
                cur = (exm - (m - 0.5) * cur) / xm
                out[m - 1, sub_idx] = scale * cur
            cur = cur0
            for m in range(int(ms), p_star - 1):
                cur = (exm - xm * cur) / (m + 0.5)
                out[m + 1, sub_idx] = scale * cur
    return out.reshape((p_star, *orig_shape))


def windowed_channel_profile(
    dim: int, m: int, window_scale: float
) -> _RadialProfile:
    """Radial profile ``chi_m(r)`` of the physical windowed channel."""
    dim = _require_dimension(dim)
    m = _require_integer("m", m, minimum=0)
    t_w = _require_finite_positive("window_scale", window_scale)
    factor = t_w**m

    def profile(r):
        r_arr = np.asarray(r, dtype=np.float64)
        vals = factor * _normalized_windowed_profiles_all(dim, m + 1, r_arr, t_w)[m]
        return float(vals) if (np.isscalar(r) or r_arr.ndim == 0) else vals

    return profile


def _selected_decay_root(zeta: complex) -> np.complex128:
    decay = np.complex128(np.sqrt(np.complex128(zeta)))
    if decay.real < 0.0 or (decay.real == 0.0 and decay.imag > 0.0):
        decay = -decay
    return decay


def _windowed_coefficients(scaled_zeta: complex, p_star: int) -> np.ndarray:
    coeffs = np.empty(p_star, dtype=np.complex128)
    val = np.complex128(1.0)
    for m in range(p_star):
        coeffs[m] = val
        val = val * (-complex(scaled_zeta)) / (m + 1)
    return coeffs


def windowed_remainder_profile(
    dim: int,
    zeta: complex,
    kernel_radial: _RadialProfile,
    window_scale: float,
    p_star: int,
) -> _RadialProfile:
    """Radial profile of the smooth windowed remainder ``R(r)``.

    Evaluates all ``p_star`` channels jointly in a single vectorized pass and
    supplies the analytic removable limit at ``r = 0``.
    """
    dim = _require_dimension(dim)
    p_star = _require_integer("p_star", p_star, minimum=1)
    t_w = _require_finite_positive("window_scale", window_scale)
    zeta = _require_finite_nonzero_zeta(zeta)

    prefactor = 1.0 / (2.0 * np.pi) if dim == 2 else 1.0 / (4.0 * np.pi)
    coefficients = _windowed_coefficients(zeta * t_w, p_star)
    decay = _selected_decay_root(zeta)

    if dim == 2:
        origin_value = (-np.log(decay * np.sqrt(t_w)) - 0.5 * _EULER_GAMMA) / (
            2.0 * np.pi
        )
        for m in range(1, p_star):
            origin_value -= prefactor * coefficients[m] / (2.0 * m)
    else:
        origin_value = (-decay + 1.0 / np.sqrt(np.pi * t_w)) / (4.0 * np.pi)
        for m in range(1, p_star):
            origin_value -= (
                prefactor
                * coefficients[m]
                / (2.0 * np.sqrt(np.pi * t_w) * (m - 0.5))
            )

    scaled_coeffs = prefactor * coefficients  # (p_star,)

    def remainder_radial(r):
        r_arr = np.asarray(r, dtype=np.float64)
        at_origin = r_arr == 0.0
        safe_r = np.where(at_origin, 1.0, r_arr)
        psi_all = _normalized_windowed_profiles_all(dim, p_star, safe_r, t_w)
        channel_sum = np.tensordot(scaled_coeffs, psi_all, axes=(0, 0))
        res = np.asarray(kernel_radial(safe_r)) - channel_sum
        res = np.where(at_origin, origin_value, res)
        if np.isscalar(r) or r_arr.ndim == 0:
            return np.asarray(res).item()
        return res

    return remainder_radial


# }}}


# {{{ channel family construction, caching, and smooth remainder integration


def _windowed_channel_skeleton(
    dim: int,
    q_order: int,
    source_box_level: int,
    root_extent: float,
    window_theta: float,
    m: int,
) -> NearFieldInteractionTable:
    from sumpy.kernel import LaplaceKernel

    from volumential.tables.table import NearFieldInteractionTable

    box_extent = float(root_extent) * 0.5**source_box_level
    tbl = NearFieldInteractionTable(
        dim=dim,
        quad_order=q_order,
        dtype=np.float64,
        sumpy_kernel=LaplaceKernel(dim),
        derive_kernel_func=False,
        source_box_extent=box_extent,
        progress_bar=False,
    )
    tbl.source_box_level = source_box_level
    tbl.window_theta = float(window_theta)
    tbl.channel_index = int(m)
    return tbl


def _reduced_entry_groups(
    table: NearFieldInteractionTable, entry_ids: np.ndarray | None = None
) -> tuple[np.ndarray, dict[tuple[int, int], list[tuple[int, int]]]]:
    ids = (
        np.asarray(table._get_invariant_entry_ids(), dtype=np.int64)
        if entry_ids is None
        else np.asarray(entry_ids, dtype=np.int64)
    )
    n_pairs, n_q = np.int64(table.n_pairs), np.int64(table.n_q_points)
    cases = (ids // n_pairs).astype(np.int64)
    rem = ids % n_pairs
    smodes = (rem // n_q).astype(np.int64)
    tpts = (rem % n_q).astype(np.int64)
    groups: dict[tuple[int, int], list[tuple[int, int]]] = {}
    for pos in range(len(ids)):
        groups.setdefault((int(cases[pos]), int(tpts[pos])), []).append(
            (pos, int(smodes[pos]))
        )
    return ids, groups


def _channel_family_cache_path(
    cache_path: str | Path,
    dim: int,
    q_order: int,
    source_box_level: int,
    root_extent: float,
    window_theta: float,
    p_star: int,
    heat_order: int,
) -> Path:
    key_str = (
        f"v{_CHANNEL_CACHE_FORMAT_VERSION}|d{dim}|q{q_order}|l{source_box_level}|"
        f"r{float(root_extent):.17g}|t{float(window_theta):.17g}|"
        f"p{p_star}|h{heat_order}"
    )
    digest = hashlib.sha256(key_str.encode("ascii")).hexdigest()[:24]
    cache_dir = Path(f"{cache_path}.windowed")
    return cache_dir / f"family_{digest}.npz"


def _build_or_load_channel_family(
    cache_path: str | Path,
    dim: int,
    q_order: int,
    *,
    source_box_level: int,
    root_extent: float,
    window_theta: float,
    p_star: int,
    heat_order: int = 16,
    force_recompute: bool = False,
) -> tuple[NearFieldInteractionTable, np.ndarray, np.ndarray]:
    """Return ``(skeleton_table, entry_ids, channel_data[p_star, n_entries])``."""
    base = _windowed_channel_skeleton(
        dim, q_order, source_box_level, root_extent, window_theta, 0
    )
    entry_ids, groups = _reduced_entry_groups(base)
    fpath = _channel_family_cache_path(
        cache_path, dim, q_order, source_box_level, root_extent,
        window_theta, p_star, heat_order,
    )

    if not force_recompute and fpath.exists():
        try:
            with np.load(fpath, allow_pickle=False) as arc:
                saved_ids = arc["entry_ids"]
                saved_data = arc["channel_data"]
                saved_sha = str(arc["sha256"].item())
            if (
                np.array_equal(saved_ids, entry_ids)
                and saved_data.shape == (p_star, len(entry_ids))
                and np.all(np.isfinite(saved_data))
                and hashlib.sha256(saved_data.tobytes()).hexdigest() == saved_sha
            ):
                return base, entry_ids, saved_data
        except Exception:
            pass

    keys = list(groups.keys())
    targets = np.asarray(
        [base.find_target_point(t, c) for c, t in keys], dtype=np.float64
    )
    batch = separable_windowed_channel_family_batch(
        targets,
        dim=dim,
        q_order=q_order,
        source_box_extent=float(base.source_box_extent),
        window_theta=window_theta,
        p_star=p_star,
        quadrature_order=heat_order,
    )
    modes = np.asarray(base._get_all_mode_axes(), dtype=np.int64)
    channel_data = np.empty((p_star, len(entry_ids)), dtype=np.float64)
    for idx, key in enumerate(keys):
        positions, smodes = np.asarray(groups[key], dtype=np.int64).T
        channel_data[:, positions] = batch[idx][(slice(None), *modes[smodes].T)]

    # Atomic cache publish
    fpath.parent.mkdir(parents=True, exist_ok=True)
    sha = hashlib.sha256(channel_data.tobytes()).hexdigest()
    fd, tmp_name = tempfile.mkstemp(dir=fpath.parent, suffix=".tmp.npz")
    os.close(fd)
    try:
        np.savez(
            tmp_name,
            entry_ids=entry_ids,
            channel_data=channel_data,
            sha256=np.array(sha),
        )
        os.replace(tmp_name, fpath)
    finally:
        if os.path.exists(tmp_name):
            os.unlink(tmp_name)
    return base, entry_ids, channel_data


def get_windowed_channel_table(
    cache_path: str | pathlib.Path,
    dim: int,
    q_order: int,
    m: int,
    *,
    source_box_level: int = 0,
    root_extent: float = 2.0,
    window_theta: float = 16.0,
    force_recompute: bool = False,
) -> NearFieldInteractionTable:
    """Return the cached normalized windowed channel table ``psi_m``."""
    dim, q_order = _require_dim_q_order(dim, q_order)
    m = _require_integer("m", m, minimum=0)
    source_box_level = _require_integer("source_box_level", source_box_level, minimum=0)
    window_theta = _require_finite_positive("window_theta", window_theta)
    base, entry_ids, data = _build_or_load_channel_family(
        cache_path, dim, q_order,
        source_box_level=source_box_level, root_extent=root_extent,
        window_theta=window_theta, p_star=m + 1, force_recompute=force_recompute,
    )
    base.channel_index = m
    base.set_reduced_table_data(entry_ids, data[m])
    base.is_built = True
    return base


def _build_radial_ppoly(
    fn: _RadialProfile,
    r_min: float,
    r_max: float,
    r_cut: float,
    *,
    deg: int = 12,
    tol: float = 1.0e-14,
) -> _RadialProfile:
    """Build an adaptive piecewise Chebyshev interpolant of 1D radial *fn*.

    Evaluates directly in the Chebyshev basis via Clenshaw's recurrence (no
    monomial Vandermonde conversion), so the Chebyshev tail check certifies the
    actual evaluated polynomial to *tol*.
    """
    k = np.arange(deg + 1)
    t_nodes = np.cos(np.pi * k / deg)
    c_mat = np.cos(np.outer(k, k) * np.pi / deg)
    w_dct = np.full(deg + 1, 2.0 / deg)
    w_dct[0] = 1.0 / deg
    w_dct[-1] = 1.0 / deg
    t_mat = c_mat * w_dct[None, :]
    t_mat[0, :] *= 0.5
    t_mat[-1, :] *= 0.5

    r_lo = max(0.0, float(r_min) * 0.999)
    r_hi = float(r_max) * 1.001 + 1.0e-9
    if r_lo < r_cut < r_hi:
        edges = list(np.linspace(r_lo, r_cut, 9))
        edges.extend(np.linspace(r_cut, r_hi, 9)[1:])
    else:
        edges = list(np.linspace(r_lo, r_hi, 13))
    work = [(edges[i], edges[i + 1]) for i in range(len(edges) - 1)]
    done: list[tuple[float, float, np.ndarray]] = []
    for _ in range(10):
        if not work:
            break
        pa_arr = np.array([p[0] for p in work], dtype=np.float64)
        pb_arr = np.array([p[1] for p in work], dtype=np.float64)
        pts = 0.5 * (pa_arr + pb_arr)[:, None] + 0.5 * (pb_arr - pa_arr)[:, None] * t_nodes[None, :]
        vals = np.asarray(fn(pts.ravel())).reshape(len(work), deg + 1)
        cheb_c = vals @ t_mat.T
        next_work = []
        for idx, (pa, pb) in enumerate(work):
            c = cheb_c[idx]
            scale = max(float(np.max(np.abs(c))), 1.0e-30)
            if float(np.max(np.abs(c[-2:]))) > tol * scale and (pb - pa) > 1.0e-6:
                mid = 0.5 * (pa + pb)
                next_work.append((pa, mid))
                next_work.append((mid, pb))
            else:
                done.append((pa, pb, c))
        work = next_work
    for pa, pb in work:
        pts = 0.5 * (pa + pb) + 0.5 * (pb - pa) * t_nodes
        done.append((pa, pb, np.asarray(fn(pts)) @ t_mat.T))
    done.sort(key=lambda item: item[0])
    ea = np.array([d[0] for d in done], dtype=np.float64)
    eb = np.array([d[1] for d in done], dtype=np.float64)
    mid2 = ea + eb
    inv_h = 1.0 / (eb - ea)
    coeffs = np.ascontiguousarray(np.stack([d[2] for d in done], axis=0))
    n_panels = len(done)

    def _eval(r):
        r_arr = np.asarray(r, dtype=np.float64)
        r_flat = r_arr.ravel()
        idx = np.clip(np.searchsorted(ea, r_flat, side="right") - 1, 0, n_panels - 1)
        u = (2.0 * r_flat - mid2[idx]) * inv_h[idx]
        two_u = 2.0 * u
        b1 = np.zeros(r_flat.size, dtype=coeffs.dtype)
        b2 = np.zeros(r_flat.size, dtype=coeffs.dtype)
        for j in range(deg, 0, -1):
            b0 = two_u * b1 - b2 + coeffs[idx, j]
            b2 = b1
            b1 = b0
        res = u * b1 - b2 + coeffs[idx, 0]
        return res.reshape(r_arr.shape)

    return _eval


def _smooth_remainder_entry_values(
    table: NearFieldInteractionTable,
    entry_ids: np.ndarray,
    remainder_radial: _RadialProfile,
    n_nodes: int,
    *,
    window_scale: float | None = None,
    theta_abs: float = 0.0,
) -> np.ndarray:
    """Integrate the smooth remainder over all unique ``(case, target)`` groups
    using batched tensor-product BLAS contractions."""
    dim = int(table.dim)
    q = int(table.quad_order)
    extent = float(table.source_box_extent)

    entry_ids = np.asarray(entry_ids, dtype=np.int64)
    if entry_ids.size == 0:
        return np.zeros(0, dtype=np.complex128)

    _, groups = _reduced_entry_groups(table, entry_ids)
    mode_axes = np.asarray(table._get_all_mode_axes(), dtype=np.int64)

    keys = list(groups.keys())
    targets = np.asarray(
        [table.find_target_point(t, c) for c, t in keys], dtype=np.float64
    )

    if q > 1:
        xi = np.asarray([p[dim - 1] for p in table.q_points[:q]], dtype=np.float64)
        bary_w = barycentric_lagrange_weights(xi)
    else:
        xi = None
        bary_w = None

    def _run_bucket(bucket_indices: np.ndarray, bucket_n: int, eval_fn: _RadialProfile):
        if bucket_indices.size == 0:
            return
        gl_x, gl_w = np.polynomial.legendre.leggauss(bucket_n)
        axis_nodes = 0.5 * extent * (gl_x + 1.0)
        axis_weights = 0.5 * extent * gl_w
        if q > 1 and xi is not None:
            basis_mat = evaluate_lagrange_basis_1d_all(xi, axis_nodes, weights=bary_w)
        else:
            basis_mat = np.ones((1, bucket_n), dtype=np.float64)
        bw_mat = np.ascontiguousarray(basis_mat * axis_weights[None, :], dtype=np.float64)
        bw_mat_T = np.ascontiguousarray(bw_mat.T)
        grids = np.meshgrid(*([axis_nodes] * dim), indexing="ij")

        chunk = 64 if dim == 2 else 16
        for start in range(0, len(bucket_indices), chunk):
            sub_idx = bucket_indices[start : start + chunk]
            t_batch = targets[sub_idx]  # (B, dim)
            b_cnt = len(sub_idx)
            r2 = np.zeros((b_cnt, *grids[0].shape), dtype=np.float64)
            for ax in range(dim):
                diff = grids[ax][None, ...] - t_batch[:, ax].reshape(
                    (b_cnt,) + (1,) * dim
                )
                r2 += diff * diff
            rem_vals = np.asarray(eval_fn(np.sqrt(r2)))  # (B, n, ..., n)

            if dim == 2:
                mode_tables = (bw_mat @ rem_vals) @ bw_mat_T
            else:
                t1 = (
                    rem_vals.reshape(b_cnt * bucket_n * bucket_n, bucket_n) @ bw_mat_T
                ).reshape(b_cnt, bucket_n, bucket_n, q)
                t2 = np.matmul(
                    bw_mat, t1.reshape(b_cnt * bucket_n, bucket_n, q)
                ).reshape(b_cnt, bucket_n, q, q)
                mode_tables = np.matmul(
                    bw_mat, t2.reshape(b_cnt, bucket_n, q * q)
                ).reshape(b_cnt, q, q, q)

            for local_i, g_idx in enumerate(sub_idx):
                positions, sm_idx = np.asarray(groups[keys[int(g_idx)]], dtype=np.int64).T
                values[positions] = mode_tables[local_i][tuple(mode_axes[sm_idx].T)]

    values = np.zeros(len(entry_ids), dtype=np.complex128)
    # Split targets into near-window vs far (where Gaussian window < 1e-18 identically)
    n_far = n_nodes
    if window_scale is not None:
        far_candidate = max(12, 2 * q, int(np.ceil(theta_abs / 2.0)) + 10)
        if far_candidate == q or (far_candidate % 2 == 1 and q % 2 == 1):
            far_candidate += 1
        n_far = min(n_nodes, far_candidate)

    if window_scale is not None and n_far < n_nodes:
        clamped = np.clip(targets, 0.0, extent)
        min_d2 = np.sum((targets - clamped) ** 2, axis=1)
        far_mask = min_d2 > 160.0 * float(window_scale)
        near_idx = np.flatnonzero(~far_mask)
        far_idx = np.flatnonzero(far_mask)
    else:
        near_idx = np.arange(len(keys), dtype=np.int64)
        far_idx = np.empty(0, dtype=np.int64)

    # For large 3D workloads, approximate the smooth 1D radial remainder with an
    # adaptive Cython PPoly (certified to 1e-14) instead of 10M+ scalar special calls.
    eval_fn: _RadialProfile = remainder_radial
    if dim == 3 and (near_idx.size * (n_nodes**3) + far_idx.size * (n_far**3)) > 200_000:
        gl_x_hi, _ = np.polynomial.legendre.leggauss(n_nodes)
        ax_hi = 0.5 * extent * (gl_x_hi + 1.0)
        # Exact radial bounds over the quadrature grid
        r_min_est = float(
            np.min(np.sqrt(np.sum(np.min(np.abs(targets[:, :, None] - ax_hi[None, None, :]), axis=2) ** 2, axis=1)))
        )
        r_max_est = float(
            np.max(np.sqrt(np.sum(np.maximum(np.abs(targets), np.abs(targets - extent)) ** 2, axis=1)))
        )
        r_cut = 14.0 * np.sqrt(float(window_scale)) if window_scale is not None else 0.5 * r_max_est
        eval_fn = _build_radial_ppoly(remainder_radial, r_min_est, r_max_est, r_cut)

    _run_bucket(near_idx, n_nodes, eval_fn)
    _run_bucket(far_idx, n_far, eval_fn)
    return values


def _resolve_smooth_quad_order(
    smooth_quad_order: int | None, q_order: int, theta_abs: float, window_theta: float
) -> int:
    if smooth_quad_order is None:
        smooth_quad_order = max(
            16,
            2 * q_order,
            int(np.ceil(theta_abs / 2.0)) + 16,
            int(np.ceil(1.25 * window_theta)) + 8,
        )
    if smooth_quad_order == q_order or (
        smooth_quad_order % 2 == 1 and q_order % 2 == 1
    ):
        smooth_quad_order += 1
    return smooth_quad_order


def _finalize_assembled_table(
    base: NearFieldInteractionTable,
    entry_ids: np.ndarray,
    values: np.ndarray,
    result_dtype: Any,
    *,
    source_box_extent: float | None = None,
    source_box_level: int = 0,
) -> NearFieldInteractionTable:
    from volumential.tables.table import NearFieldInteractionTable

    extent = float(base.source_box_extent) if source_box_extent is None else float(source_box_extent)
    scale = extent / float(base.source_box_extent)
    tbl = NearFieldInteractionTable(
        dim=int(base.dim),
        quad_order=int(base.quad_order),
        dtype=result_dtype,
        sumpy_kernel=None,
        derive_kernel_func=False,
        source_box_extent=extent,
        precomputed_q_points=base.q_points * scale,
        progress_bar=False,
    )
    tbl.kernel_type = None
    tbl.kernel_func = None
    tbl.source_box_level = int(source_box_level)
    tbl.set_reduced_table_data(entry_ids, np.asarray(values, dtype=result_dtype))
    tbl.build_routing = None
    tbl.build_fallback_reason = None
    tbl.builder_revision = None
    tbl.is_built = True
    return tbl


def _real_parameter_unit_kernel(
    dim: int, kernel_type: str, theta: float
) -> tuple[complex, Any, _RadialProfile]:
    """Return ``(zeta_unit, result_dtype, unit_kernel_radial)`` on ``[0, 1]^d``."""
    import scipy.special as sps

    if kernel_type == "Yukawa":
        zeta_unit = complex(theta * theta)
        result_dtype = np.float64
        if dim == 2:
            return zeta_unit, result_dtype, lambda r: sps.k0(theta * np.asarray(r)) / (2.0 * np.pi)
        return zeta_unit, result_dtype, lambda r: np.exp(-theta * np.asarray(r)) / (4.0 * np.pi * np.asarray(r))
    if kernel_type == "Helmholtz":
        zeta_unit = complex(-(theta * theta))
        result_dtype = np.complex128
        if dim == 2:
            return zeta_unit, result_dtype, lambda r: 0.25j * sps.hankel1(0, theta * np.asarray(r))
        return zeta_unit, result_dtype, lambda r: np.exp(1j * theta * np.asarray(r)) / (4.0 * np.pi * np.asarray(r))
    raise NotImplementedError("windowed RKE assembly supports Helmholtz and Yukawa")


def damped_kernel_radial(dim: int, zeta: complex) -> _RadialProfile:
    """Radial kernel profile for a complex squared frequency ``zeta``."""
    import scipy.special as sps

    dim = _require_dimension(dim)
    zeta = _require_finite_nonzero_zeta(zeta)
    decay = _selected_decay_root(zeta)
    if dim == 2:
        return lambda r: sps.kv(0, decay * np.asarray(r, dtype=np.complex128)) / (2.0 * np.pi)
    return lambda r: np.exp(-decay * np.asarray(r)) / (4.0 * np.pi * np.asarray(r))


def _assemble_windowed_unit(
    cache_path: str | pathlib.Path,
    dim: int,
    q_order: int,
    zeta_unit: complex,
    unit_kernel_radial: _RadialProfile,
    *,
    physical_zeta: complex | None = None,
    source_box_level: int = 0,
    root_extent: float = 2.0,
    window_theta: float = 16.0,
    p_star: int = 6,
    smooth_quad_order: int | None = None,
    max_condition: float = 1.0e6,
    force_channel_recompute: bool = False,
    heat_order: int = 16,
    result_dtype: Any = np.complex128,
) -> tuple[NearFieldInteractionTable, dict[str, Any]]:
    dim, q_order = _require_dim_q_order(dim, q_order)
    source_box_level = _require_integer("source_box_level", source_box_level, minimum=0)
    p_star = _require_integer("p_star", p_star, minimum=1)
    if smooth_quad_order is not None:
        smooth_quad_order = _require_integer("smooth_quad_order", smooth_quad_order, minimum=1)
    window_theta = _require_finite_positive("window_theta", window_theta)
    max_condition = _require_finite_positive("max_condition", max_condition)
    zeta_unit = _require_finite_nonzero_zeta(zeta_unit)
    box_extent = _box_extent(root_extent, source_box_level)
    window_scale = (box_extent / window_theta) ** 2
    theta_abs = float(np.sqrt(abs(zeta_unit)))
    if theta_abs > window_theta * (1.0 + WINDOW_COVERAGE_RELATIVE_TOLERANCE):
        raise RKEWindowCoverageError(
            f"local parameter |zeta|**0.5 * b = {theta_abs:g} exceeds window_theta = {window_theta:g}"
        )

    smooth_quad_order = _resolve_smooth_quad_order(
        smooth_quad_order, q_order, theta_abs, window_theta
    )
    # Assemble on the unit reference box [0, 1]^d so a single cached channel
    # family serves every tree level and arbitrary box_extent > 0 without
    # float64 scaling loss; physical entries scale exactly by box_extent**2.
    unit_base, entry_ids, channel_data = _build_or_load_channel_family(
        cache_path, dim, q_order,
        source_box_level=0, root_extent=1.0,
        window_theta=window_theta, p_star=p_star, heat_order=heat_order,
        force_recompute=force_channel_recompute,
    )
    window_scale_unit = 1.0 / (window_theta * window_theta)

    prefactor = 1.0 / (2.0 * np.pi) if dim == 2 else 1.0 / (4.0 * np.pi)
    coefficients = _windowed_coefficients(zeta_unit * window_scale_unit, p_star)
    remainder_radial = windowed_remainder_profile(
        dim, zeta_unit, unit_kernel_radial, window_scale_unit, p_star
    )
    remainder_values = _smooth_remainder_entry_values(
        unit_base,
        entry_ids,
        remainder_radial,
        smooth_quad_order,
        window_scale=window_scale_unit,
        theta_abs=theta_abs,
    )

    # Single vectorized GEMV recombination across all p_star channels, then scale to box_extent
    scaled_coeffs = prefactor * coefficients
    area_scale = box_extent * box_extent
    per_channel_peak = [
        float(area_scale * abs(scaled_coeffs[m]) * np.max(np.abs(channel_data[m])))
        if entry_ids.size
        else 0.0
        for m in range(p_star)
    ]
    values = area_scale * (remainder_values + (scaled_coeffs @ channel_data))
    if not np.all(np.isfinite(values)):
        raise RuntimeError("windowed assembly produced non-finite entries")

    remainder_peak = (
        float(area_scale * np.max(np.abs(remainder_values))) if values.size else 0.0
    )
    max_entry = float(np.max(np.abs(values))) if values.size else 0.0
    condition = (sum(per_channel_peak) + remainder_peak) / max(max_entry, 1.0e-300)
    if condition > max_condition:
        raise RKEWindowConditioningError(
            f"ill-conditioned windowed assembly (condition {condition:.3e} > {max_condition:.1e})"
        )

    max_imag = float(np.max(np.abs(values.imag))) if values.size else 0.0
    if np.dtype(result_dtype) == np.dtype(np.float64):
        ref_scale = max(float(np.max(np.abs(values.real))), 1.0e-300)
        if max_imag > _REAL_TABLE_IMAG_REL_TOL * ref_scale:
            raise RuntimeError(
                f"assembled real table has non-negligible imaginary part ({max_imag:g})"
            )
        values = np.ascontiguousarray(values.real)

    result = _finalize_assembled_table(
        unit_base,
        entry_ids,
        values,
        result_dtype,
        source_box_extent=box_extent,
        source_box_level=source_box_level,
    )
    diag_zeta = physical_zeta if physical_zeta is not None else (
        zeta_unit / area_scale if area_scale > 0.0 else complex("nan")
    )
    cert = {
        "kernel_type": None,
        "parameter": None,
        "zeta": repr(diag_zeta),
        "zeta_real": float(diag_zeta.real),
        "zeta_imag": float(diag_zeta.imag),
        "theta": theta_abs,
        "dim": dim,
        "q_order": q_order,
        "source_box_level": source_box_level,
        "window_theta": window_theta,
        "window_scale_t_w": float(window_scale),
        "p_star": p_star,
        "smooth_quad_order": smooth_quad_order,
        "coefficient_bound": float(np.max(np.abs(coefficients))),
        "per_channel_peak": per_channel_peak,
        "remainder_peak": remainder_peak,
        "condition_number": float(condition),
        "truncation_tail_bound": 0.0,
        "assembled_max_abs_imag": max_imag,
        "channel_builder": "separable",
        "channel_quadrature_orders": {"heat": heat_order},
    }
    return result, cert


def assemble_windowed_parameterized_table(
    cache_path: str | pathlib.Path,
    dim: int,
    kernel_type: str,
    q_order: int,
    parameter: float,
    *,
    source_box_level: int = 0,
    root_extent: float = 2.0,
    window_theta: float = 16.0,
    p_star: int = 6,
    smooth_quad_order: int | None = None,
    max_condition: float = 1.0e6,
    force_channel_recompute: bool = False,
    heat_order: int = 16,
) -> tuple[NearFieldInteractionTable, dict[str, Any]]:
    """Assemble a certified fixed-parameter near-field table from windowed channels.

    Supports ``"Helmholtz"`` (outgoing, ``k = parameter``) and ``"Yukawa"``
    (``lam = parameter``) in 2D and 3D for arbitrary ``q_order >= 1`` and
    ``window_theta > 0``.
    """
    dim, q_order = _require_dim_q_order(dim, q_order)
    source_box_level = _require_integer("source_box_level", source_box_level, minimum=0)
    window_theta = _require_finite_positive("window_theta", window_theta)
    parameter = _require_finite_positive("parameter", parameter)
    theta = parameter * _box_extent(root_extent, source_box_level)
    if theta > window_theta * (1.0 + WINDOW_COVERAGE_RELATIVE_TOLERANCE):
        raise RKEWindowCoverageError(
            f"local parameter theta = {theta:g} exceeds window_theta = {window_theta:g}"
        )
    zeta_unit, result_dtype, unit_kernel_radial = _real_parameter_unit_kernel(
        dim, kernel_type, theta
    )
    try:
        param_sq = parameter * parameter
        phys_zeta = complex(param_sq if kernel_type == "Yukawa" else -param_sq)
    except OverflowError:
        phys_zeta = complex(float("inf") if kernel_type == "Yukawa" else float("-inf"))
    table, cert = _assemble_windowed_unit(
        cache_path, dim, q_order, zeta_unit, unit_kernel_radial,
        physical_zeta=phys_zeta, source_box_level=source_box_level,
        root_extent=root_extent, window_theta=window_theta, p_star=p_star,
        smooth_quad_order=smooth_quad_order, max_condition=max_condition,
        force_channel_recompute=force_channel_recompute,
        heat_order=heat_order, result_dtype=result_dtype,
    )
    table._table_cache_request_kernel_type = kernel_type
    table._table_kernel_parameters = {
        "k" if kernel_type == "Helmholtz" else "lam": float(parameter)
    }
    cert.update(kernel_type=kernel_type, parameter=parameter, theta=theta)
    return table, cert


def assemble_windowed_damped_table(
    cache_path: str | pathlib.Path,
    dim: int,
    q_order: int,
    zeta: complex,
    *,
    source_box_level: int = 0,
    root_extent: float = 2.0,
    window_theta: float = 16.0,
    p_star: int = 6,
    smooth_quad_order: int | None = None,
    max_condition: float = 1.0e6,
    force_channel_recompute: bool = False,
    heat_order: int = 16,
) -> tuple[NearFieldInteractionTable, dict[str, Any]]:
    """Assemble a certified fixed-parameter table at a complex squared frequency ``zeta``."""
    dim = _require_dimension(dim)
    source_box_level = _require_integer("source_box_level", source_box_level, minimum=0)
    zeta_c = _require_finite_nonzero_zeta(zeta)
    box_extent = _box_extent(root_extent, source_box_level)
    zeta_unit = zeta_c * (box_extent * box_extent)
    table, cert = _assemble_windowed_unit(
        cache_path, dim, q_order, zeta_unit, damped_kernel_radial(dim, zeta_unit),
        physical_zeta=zeta_c, source_box_level=source_box_level,
        root_extent=root_extent, window_theta=window_theta, p_star=p_star,
        smooth_quad_order=smooth_quad_order, max_condition=max_condition,
        force_channel_recompute=force_channel_recompute,
        heat_order=heat_order, result_dtype=np.complex128,
    )
    cert.update(kernel_type="Damped", zeta_phase_fraction=float(np.angle(zeta_c) / np.pi))
    return table, cert


# }}}


# {{{ tables of sumpy kernels


@dataclass(frozen=True)
class WindowedTable:
    """The Helmholtz or Yukawa potential table of one parameter value.

    :attr dim: the spatial dimension, 2 or 3.
    :attr family: ``"Helmholtz"`` or ``"Yukawa"``.
    :attr parameter: the wavenumber or the screening parameter: a ``float``,
        or a ``complex`` wavenumber if its imaginary part is not zero.
    """

    dim: int
    family: str
    parameter: float | complex

    @property
    def parameter_name(self) -> str:
        """The parameter's name in :attr:`kernel`: ``"k"`` or ``"lam"``."""
        return "k" if self.family == "Helmholtz" else "lam"

    @property
    def cache_name(self) -> str:
        """The ``kernel_type`` of the table's cache record, such as ``"Yukawa[lam=2.0]"``.

        The parameter is written with :func:`repr`, which tells any two
        ``float64`` values apart.
        """
        return f"{self.family}[{self.parameter_name}={self.parameter!r}]"

    @property
    def kernel(self) -> Any:
        """The :mod:`sumpy` kernel, with the default parameter name."""
        from sumpy.kernel import HelmholtzKernel, YukawaKernel

        if self.family == "Yukawa":
            return YukawaKernel(self.dim)
        return HelmholtzKernel(
            self.dim, allow_evanescent=isinstance(self.parameter, complex))

    @property
    def value_dtype(self) -> type[np.generic]:
        """The dtype of the table's entries, ``float64`` or ``complex128``."""
        return np.float64 if self.family == "Yukawa" else np.complex128

    def limit_exceeded(self, q_order: int, box_extent: float) -> str | None:
        """Why the automatic builder does not assemble the table, or *None* if it does."""
        name = "wavenumber k" if self.family == "Helmholtz" else "screening parameter lam"
        value = complex(self.parameter)
        if not np.isfinite(value):
            return f"the {name} = {self.parameter!r} is not finite"
        if isinstance(self.parameter, complex):
            if self.family == "Yukawa":
                return f"the {name} = {self.parameter!r} is not real"
            if value.imag < 0.0:
                return f"the {name} = {self.parameter!r} has a negative imaginary part"
        elif value.real <= 0.0:
            return f"the {name} = {self.parameter!r} is not positive"
        if q_order > MAX_AUTOMATIC_WINDOWED_ORDER:
            return (
                f"the order {q_order} is above {MAX_AUTOMATIC_WINDOWED_ORDER}, the "
                "highest one windowed tables are measured at")
        theta = abs(value) * float(box_extent)
        if theta > AUTOMATIC_WINDOW_THETA * (1.0 + WINDOW_COVERAGE_RELATIVE_TOLERANCE):
            return (
                f"|{self.parameter_name}| times the box width is {theta:g}, above "
                f"{AUTOMATIC_WINDOW_THETA:g}, the largest one the window covers")
        if theta * theta < np.finfo(np.float64).tiny:
            return f"the {name} = {self.parameter!r} is too small for double precision"
        return None


def scalar_kernel_parameter(value: Any) -> float | complex | None:
    """*value* as a ``float``, or a ``complex`` if its imaginary part is not zero.

    Takes numbers and one-entry arrays; gives *None* for anything else.
    """
    try:
        arr = np.asarray(value)
        if arr.size != 1 or arr.dtype.kind not in "iufc":
            return None
        number = complex(arr.item())
    except (TypeError, ValueError, OverflowError):
        return None
    if number.imag == 0.0:
        return number.real
    return complex(number.real + 0.0, number.imag)  # no -0.0 in the name


def kernel_parameter_name(kernel: Any) -> str | None:
    """The argument giving the parameter of a Helmholtz or Yukawa *kernel*, else *None*."""
    from sumpy.kernel import HelmholtzKernel, YukawaKernel

    if type(kernel) is HelmholtzKernel:
        return str(kernel.helmholtz_k_name)
    if type(kernel) is YukawaKernel:
        return str(kernel.yukawa_lambda_name)
    return None


def find_windowed_table(kernel: Any, parameter: Any = None) -> WindowedTable | None:
    """The table of the :mod:`sumpy` *kernel*, or *None* if this module has none for it.

    Takes the Helmholtz and Yukawa potentials in 2D and 3D, and a diagonal
    component of :func:`~volumential.kernels.free_space.maxwell_vector_potential`,
    which is the 3D Helmholtz potential.  A subclass, a derivative or another
    scaling is not taken.

    :arg parameter: the value of the argument :func:`kernel_parameter_name`
        names; a Maxwell component carries its own.
    """
    from volumential.kernels.free_space import maxwell_wave_number

    name = kernel_parameter_name(kernel)
    if name is None:
        family, value = "Helmholtz", scalar_kernel_parameter(maxwell_wave_number(kernel))
    else:
        family = "Helmholtz" if hasattr(kernel, "helmholtz_k_name") else "Yukawa"
        value = scalar_kernel_parameter(parameter)
    if value is None or kernel.dim not in (2, 3):
        return None
    return WindowedTable(int(kernel.dim), family, value)


def assemble_windowed_table(
    cache_path: str | pathlib.Path,
    spec: WindowedTable,
    q_order: int,
    **options: Any,
) -> tuple[NearFieldInteractionTable, dict[str, Any]]:
    """Assemble *spec*'s table: by the damped route for a complex wavenumber, else the real one.

    :arg options: as for :func:`assemble_windowed_parameterized_table`.
    """
    if isinstance(spec.parameter, complex):
        if spec.family != "Helmholtz" or spec.parameter.imag < 0.0:
            raise ValueError(
                "windowed tables need a real screening parameter, or a wavenumber "
                f"whose imaginary part is not negative; got {spec}")
        table, cert = assemble_windowed_damped_table(
            cache_path, spec.dim, q_order, -(spec.parameter * spec.parameter), **options)
        # as the real route does; a backend may check them
        setattr(table, "_table_cache_request_kernel_type", spec.family)  # noqa: B010
        setattr(table, "_table_kernel_parameters", {"k": spec.parameter})  # noqa: B010
        return table, cert
    return assemble_windowed_parameterized_table(
        cache_path, spec.dim, spec.family, q_order, spec.parameter, **options)


def build_windowed_table(
    cache_path: str | pathlib.Path,
    spec: WindowedTable,
    q_order: int,
    *,
    kernel: Any = None,
    source_box_level: int = 0,
    root_extent: float = 1.0,
    force_channel_recompute: bool = False,
) -> tuple[NearFieldInteractionTable, dict[str, Any]]:
    """Build the table the manager's automatic builder caches for *spec*.

    :arg cache_path: the channel family goes to ``<cache_path>.windowed/``.
    :arg kernel: the kernel object the table carries, by default
        :attr:`WindowedTable.kernel`.
    :returns: the table, whose ``build_method`` is ``"ExternalAssembly"``, and
        its provenance: ``method`` is ``"windowed_rke"``, with the parameter
        and the scalar entries of the assembly's certificate.
    """
    from volumential.tables.table import (
        EXTERNAL_TABLE_BUILD_METHOD,
        NearFieldInteractionTable,
    )

    assembled, cert = assemble_windowed_table(
        cache_path, spec, q_order,
        source_box_level=source_box_level, root_extent=root_extent,
        window_theta=AUTOMATIC_WINDOW_THETA,
        force_channel_recompute=force_channel_recompute,
    )
    table = NearFieldInteractionTable(
        dim=spec.dim, quad_order=int(q_order), dtype=spec.value_dtype,
        sumpy_kernel=spec.kernel if kernel is None else kernel,
        derive_kernel_func=False,
        source_box_extent=float(assembled.source_box_extent),
        progress_bar=False,
    )
    if spec.dim == 2:
        # the mode integrals every other builder stores in 2D
        table.build_normalizer_table()
        setattr(table, "has_normalizers", True)  # noqa: B010
    ids, values = assembled.get_reduced_table_data()
    if not np.array_equal(np.sort(table._get_invariant_entry_ids()), np.sort(ids)):
        raise RuntimeError(
            f"the table of {kernel} has other representatives than a scalar potential's")
    table.set_reduced_table_data(ids, values)
    table.build_method = EXTERNAL_TABLE_BUILD_METHOD
    provenance: dict[str, Any] = {
        "method": WINDOWED_PROVENANCE_METHOD,
        "family": spec.family,
        "parameter": spec.parameter,
        **{key: cert[key] for key in (
            "theta", "window_theta", "p_star", "smooth_quad_order", "condition_number")},
        "heat_order": cert["channel_quadrature_orders"]["heat"],
    }
    name = kernel_parameter_name(table.integral_knl) or spec.parameter_name
    setattr(table, "_table_kernel_parameters", {name: spec.parameter})  # noqa: B010
    setattr(table, "source_box_level", int(source_box_level))  # noqa: B010
    setattr(table, "kernel_type_cached", None)  # noqa: B010
    for key, value in provenance.items():
        setattr(table, f"provenance_{key}", value)
    table.is_built = True
    return table, provenance


# }}}


# {{{ Separable quadrature for windowed RKE channel entries


@lru_cache(maxsize=32)
def _unit_gauss_nodes_and_bary_weights(q: int):
    nodes = 0.5 * (1.0 + np.polynomial.legendre.leggauss(q)[0])
    weights = barycentric_lagrange_weights(nodes) if q > 1 else np.ones(1)
    return nodes, weights


@lru_cache(maxsize=32)
def _gl_rule(order: int):
    return np.polynomial.legendre.leggauss(order)


def _gaussian_cardinals_recurrence(nodes, target, v, bounds):
    """Closed-form ``erfc`` moment recurrence (fast & machine-accurate for q <= 6)."""
    from scipy.special import erf, erfc

    left, right = bounds[0] - target, bounds[1] - target
    a, b = left / (2.0 * v), right / (2.0 * v)
    if left >= 0.0:
        mass = erfc(a) - erfc(b)
    elif right <= 0.0:
        mass = erfc(-b) - erfc(-a)
    else:
        mass = erf(b) - erf(a)

    q = len(nodes)
    moments = np.empty((q, v.size), dtype=np.float64)
    moments[0] = sqrt(np.pi) * mass
    if q > 1:
        el, er = np.exp(-a * a), np.exp(-b * b)
        for j in range(1, q):
            boundary = (left ** (j - 1)) * el - (right ** (j - 1)) * er
            m = 2.0 * v * boundary
            if j > 1:
                m = m + (2.0 * (j - 1)) * (v * v) * moments[j - 2]
            moments[j] = m

    # Monomial basis matrix M[i, j] for L_i(target + t) = sum_j M[i, j] t^j
    monomial = np.empty((q, q), dtype=np.float64)
    for i in range(q):
        others = np.delete(nodes, i)
        poly = (
            Polynomial.fromroots(others - target)
            if others.size
            else Polynomial([1.0])
        )
        monomial[i] = poly.coef / prod(nodes[i] - others)
    return monomial @ moments


def _gaussian_cardinals_quadrature(nodes, bary_w, target, v, bounds):
    """Unconditionally stable clipped 1D Gauss-Legendre integration for any q >= 1.

    Integrates ``L_i(y) * exp(-((y - target) / (2v))**2) / v`` over
    ``[bounds[0], bounds[1]]`` in target-relative coordinates
    ``delta = y - target`` clipped to ``[-13v, +13v]`` (outside which the
    Gaussian is < 5e-19), splitting at ``delta = 0`` if *target* lies inside
    the interval. Working in relative coordinates preserves full precision even
    when ``v << |target|`` (e.g. ``window_theta = 1e20``).
    """
    q = len(nodes)
    lo_b, hi_b = float(bounds[0]), float(bounds[1])
    cut = 13.0 * v
    d_lo = np.maximum(lo_b - target, -cut)
    d_hi = np.minimum(hi_b - target, cut)
    active = d_hi > d_lo
    out = np.zeros((q, v.size), dtype=np.float64)
    if not np.any(active):
        return out

    # Use enough 1D Gauss points to resolve both degree-(q-1) polynomial and
    # Gaussian width 2v over half-width <= 13v (sigma_span <= 6.5 -> 28 pts exact).
    n_gl = max(28, q + 22)
    gl_x, gl_w = _gl_rule(n_gl)

    def _integrate_panel(p_dlo, p_dhi, v_sub):
        half = 0.5 * (p_dhi - p_dlo)
        mid = 0.5 * (p_dhi + p_dlo)
        # delta = y - target, shape: (n_sub, n_gl)
        delta = mid[:, None] + half[:, None] * gl_x[None, :]
        z = delta / (2.0 * v_sub[:, None])
        gauss_w = (np.exp(-z * z) / v_sub[:, None]) * (half[:, None] * gl_w[None, :])
        # Only shift back to source coordinates when evaluating the smooth basis
        y = target + delta
        basis = evaluate_lagrange_basis_1d_all(nodes, y, weights=bary_w)
        return np.einsum("qsg,sg->qs", basis, gauss_w)

    idx = np.flatnonzero(active)
    lo_a, hi_a, v_a = d_lo[idx], d_hi[idx], v[idx]
    if lo_b < target < hi_b:
        # Split at delta = 0 for maximum resolution on both sides
        left_mask = lo_a < 0.0
        right_mask = hi_a > 0.0
        if np.any(left_mask):
            li = idx[left_mask]
            out[:, li] += _integrate_panel(
                lo_a[left_mask], np.minimum(hi_a[left_mask], 0.0), v_a[left_mask]
            )
        if np.any(right_mask):
            ri = idx[right_mask]
            out[:, ri] += _integrate_panel(
                np.maximum(lo_a[right_mask], 0.0), hi_a[right_mask], v_a[right_mask]
            )
    else:
        out[:, idx] = _integrate_panel(lo_a, hi_a, v_a)
    return out


def _gaussian_cardinals(nodes, target, v, bounds, bary_w=None):
    """Integrate the 1D Lagrange cardinal basis against ``exp(-((y-target)/(2v))^2)/v``."""
    v = np.asarray(v, dtype=np.float64)
    if len(nodes) <= 6 and float(np.max(v)) <= 0.3:
        return _gaussian_cardinals_recurrence(nodes, float(target), v, bounds)
    if bary_w is None:
        bary_w = barycentric_lagrange_weights(nodes) if len(nodes) > 1 else np.ones(1)
    return _gaussian_cardinals_quadrature(nodes, bary_w, float(target), v, bounds)


def _heat_s_grid(distances, theta, order):
    """Build composite Gauss-Legendre quadrature nodes and weights on s in [0, 1]."""
    breaks = {0.0, 1.0}
    for dist in np.asarray(distances, dtype=np.float64).ravel():
        scale = abs(float(dist)) * theta * 0.5
        for mult in (0.25, 1.0, 4.0):
            pt = mult * scale
            if 0.0 < pt < 1.0:
                breaks.add(pt)
    scales = sorted(breaks)
    for start, stop in pairwise(scales[1:]):
        nxt = start * 4.0
        while nxt < stop:
            breaks.add(nxt)
            nxt *= 4.0
    gl, gw = _gl_rule(order)
    cuts = np.asarray(sorted(breaks), dtype=np.float64)
    half = 0.5 * np.diff(cuts)[:, None]
    s = (cuts[:-1, None] + half * (1.0 + gl)).ravel()
    w = (half * gw).ravel()
    return s, w, order * (len(cuts) - 1)


def _validate_separable_args(
    dim, q_order, source_box_extent, window_theta, p_star, quadrature_order
) -> tuple[int, int, int, int, float, float]:
    dim, q = _require_dim_q_order(dim, q_order)
    p = _require_integer("p_star", p_star, minimum=1)
    order = _require_integer("quadrature_order", quadrature_order, minimum=1)
    h, theta = float(source_box_extent), float(window_theta)
    if not (np.isfinite(h) and h > 0.0 and np.isfinite(theta) and theta > 0.0):
        raise ValueError("require finite positive source_box_extent and window_theta")
    ratio = h / theta
    if not np.isfinite(ratio) or ratio > 1.0e150:
        raise ValueError(
            "source_box_extent / window_theta is too large to represent window scale t_w"
        )
    return dim, q, p, order, h, theta


def separable_windowed_channel_entries(
    target,
    *,
    dim,
    q_order,
    source_box_extent,
    window_theta,
    p_star,
    source_bounds=None,
    quadrature_order=16,
):
    """Return one target's normalized channel entries and the heat-node count.

    Works for arbitrary ``q_order >= 1`` and ``window_theta > 0``.
    """
    dim, q, p, order, h, theta = _validate_separable_args(
        dim, q_order, source_box_extent, window_theta, p_star, quadrature_order
    )
    x = np.asarray(target, dtype=float) / h
    if x.shape != (dim,) or not np.all(np.isfinite(x)):
        raise ValueError(f"target must be a finite length-{dim} coordinate")
    bounds = (
        np.tile([0.0, 1.0], (dim, 1))
        if source_bounds is None
        else np.asarray(source_bounds, dtype=float) / h
    )
    if bounds.shape != (dim, 2) or not np.all(
        (bounds[:, 0] >= 0.0) & (bounds[:, 0] < bounds[:, 1]) & (bounds[:, 1] <= 1.0)
    ):
        raise ValueError(
            "source_bounds must specify a positive subinterval on every axis"
        )

    s, weights, n_heat = _heat_s_grid(bounds - x[:, None], theta, order)
    nodes, bary_w = _unit_gauss_nodes_and_bary_weights(q)
    channels = s ** (2 * np.arange(p)[:, None] + 1) * weights
    v = s / theta
    factors = [
        _gaussian_cardinals(nodes, coord, v, interval, bary_w=bary_w)
        for coord, interval in zip(x, bounds, strict=True)
    ]
    subscripts = "ms,is,js->mij" if dim == 2 else "ms,is,js,ks->mijk"
    factor = (h / theta) ** 2 * (1.0 if dim == 2 else 1.0 / sqrt(np.pi))
    return factor * np.einsum(subscripts, channels, *factors), n_heat


def separable_windowed_channel_family_batch(
    targets,
    *,
    dim,
    q_order,
    source_box_extent,
    window_theta,
    p_star,
    quadrature_order=16,
):
    """Evaluate normalized windowed channels for a batch of targets simultaneously.

    Deduplicates all 1D target coordinates across the List 1 gallery (typically
    only 20–90 unique values even for thousands of 3D targets), evaluates the
    1D Gaussian cardinal factors once on a shared composite heat grid, and
    contracts all ``p_star`` channels via batched BLAS operations.

    :arg targets: array of physical target coordinates of shape ``(n_targets, dim)``.
    :returns: array of shape ``(n_targets, p_star, q_order, ..., q_order)``.
    """
    dim, q, p, order, h, theta = _validate_separable_args(
        dim, q_order, source_box_extent, window_theta, p_star, quadrature_order
    )

    pts = np.asarray(targets, dtype=np.float64) / h
    if pts.ndim != 2 or pts.shape[1] != dim:
        raise ValueError(f"targets must have shape (n_targets, {dim})")
    n_targets = pts.shape[0]
    if n_targets == 0:
        return np.empty((0, p, *([q] * dim)), dtype=np.float64)

    # Deduplicate exact 1D target coordinates so distinct nearby targets are never merged
    uniq_x, inv = np.unique(pts.ravel(), return_inverse=True)
    axis_idx = inv.reshape(n_targets, dim)

    # Build shared heat s-grid covering the transition scales of all unique 1D coords
    dists = np.concatenate((np.abs(uniq_x), np.abs(1.0 - uniq_x)))
    # Filter distances that differ by < 10% to keep panel count compact while exact
    pos_d = np.sort(dists[dists > 1e-14])
    rep_d = []
    for d in pos_d:
        if not rep_d or d > 1.25 * rep_d[-1]:
            rep_d.append(d)
    s, weights, _ = _heat_s_grid(rep_d, theta, order)
    v = s / theta
    nodes, bary_w = _unit_gauss_nodes_and_bary_weights(q)
    unit_bounds = np.array([0.0, 1.0], dtype=np.float64)

    # Compute 1D factor table F[u, i, s] ONCE for ~20-90 unique 1D coordinates
    n_uniq = uniq_x.size
    n_s = s.size
    factors_1d = np.empty((n_uniq, q, n_s), dtype=np.float64)
    for u in range(n_uniq):
        factors_1d[u] = _gaussian_cardinals(
            nodes, uniq_x[u], v, unit_bounds, bary_w=bary_w
        )

    channels = (s ** (2 * np.arange(p)[:, None] + 1)) * weights  # (p, n_s)
    scale = (h / theta) ** 2 * (1.0 if dim == 2 else 1.0 / sqrt(np.pi))
    scaled_ch = scale * channels  # (p, n_s)

    out = np.empty((n_targets, p, *([q] * dim)), dtype=np.float64)
    if dim == 2:
        # Batch over all targets: (T, q, s) * (T, q, s) -> (T, p, q, q)
        f0 = factors_1d[axis_idx[:, 0]]  # (T, q, S)
        f1 = factors_1d[axis_idx[:, 1]]  # (T, q, S)
        # Combine channel weights into f0: (T, p, q, S) @ (T, S, q) -> (T, p, q, q)
        f0_ch = f0[:, None, :, :] * scaled_ch[None, :, None, :]  # (T, p, q, S)
        out = np.matmul(
            f0_ch.reshape(n_targets, p * q, n_s),
            np.swapaxes(f1, 1, 2),
        ).reshape(n_targets, p, q, q)
    else:
        # 3D: contract in chunks to bound peak scratch memory
        chunk = 128
        for start in range(0, n_targets, chunk):
            end = min(n_targets, start + chunk)
            f0 = factors_1d[axis_idx[start:end, 0]]  # (B, q, S)
            f1 = factors_1d[axis_idx[start:end, 1]]  # (B, q, S)
            f2 = factors_1d[axis_idx[start:end, 2]]  # (B, q, S)
            # Pair f0 and f1 first: (B, q, q, S)
            f01 = f0[:, :, None, :] * f1[:, None, :, :]  # (B, q, q, S)
            # Multiply f2 with scaled_ch: (B, p, q, S) -> (B, p*q, S)
            f2_ch = (f2[:, None, :, :] * scaled_ch[None, :, None, :]).reshape(
                end - start, p * q, n_s
            )
            # BLAS batched GEMM: (B, p*q, S) @ (B, S, q*q) -> (B, p*q, q*q)
            prod_all = np.matmul(
                f2_ch,
                np.swapaxes(f01.reshape(end - start, q * q, n_s), 1, 2),
            )
            # Reshape (B, p, k, i, j) -> (B, p, i, j, k)
            out[start:end] = np.moveaxis(
                prod_all.reshape(end - start, p, q, q, q), 2, 4
            )
    return out


# }}}
