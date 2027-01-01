# SPDX-License-Identifier: MIT
"""Unwindowed tables with settings per target, for ``theta`` up to 32."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import numpy as np

from volumential.tables.identity.legendre import accurate_gauss_rule
from volumential.tables.windowed_rke._assembly import (
    _build_radial_ppoly,
    _smooth_remainder_entry_values,
)
from volumential.tables.windowed_rke._per_target_rule import (
    UNWINDOWED_PER_TARGET_MAX_THETA,
    UnwindowedPerTargetChoice,
    _near_targets,
    choose_unwindowed_per_target_parameters,
    set_for_order,
    stored_power_sets,
    unit_nodes,
)
from volumential.tables.windowed_rke._profiles import (
    _box_extent,
    _RadialProfile,
    _real_parameter_unit_kernel,
    _require_dim_q_order,
    _require_integer,
)
from volumential.tables.windowed_rke._reduced_powers import (
    PowerSet,
    ReducedPowers,
    load_or_build_reduced_powers,
    load_or_build_set,
)
from volumential.tables.windowed_rke._unwindowed import (
    _build_or_load_power_term,
    _entry_targets,
    _finalize_unit_values,
    _term_name,
    _unit_skeleton,
    unwindowed_coefficients,
    unwindowed_remainder_profile,
    unwindowed_table_provenance,
)
from volumential.tables.windowed_rke._unwindowed_rule import (
    _require_kernel_type,
    _require_positive_real,
)


if TYPE_CHECKING:
    import pathlib

    from volumential.tables.table import NearFieldInteractionTable


#: ``method`` in the certificate.
UNWINDOWED_PER_TARGET_PROVENANCE_METHOD = "unwindowed_rke_per_target"

#: Radii evaluated at a time.
_PROFILE_BLOCK = 16384

#: Gauss nodes, over all targets, integrated at a time.
_NODE_BLOCK = 2_000_000

#: From this many nodes on, the radial function is interpolated.
_INTERPOLATE_FROM = 100_000


class _Entries:
    """The entries of the unit-box table with their targets and source modes."""

    def __init__(self, dim: int, q_order: int) -> None:
        self.dim = dim
        self.q_order = q_order
        self.base, self.ids = _unit_skeleton(dim, q_order)
        self.positions, self.target = _entry_targets(self.base, self.ids)
        axes = np.asarray(self.base._get_all_mode_axes(), dtype=np.int64)
        n_q = int(self.base.n_q_points)
        self.mode = axes[(self.ids % int(self.base.n_pairs)) // n_q]


class _StoredPowers:
    """The stored integrals that an assembly uses, loaded or built when needed."""

    def __init__(
        self,
        cache_path: str | pathlib.Path,
        entries: _Entries,
        *,
        force_recompute: bool = False,
    ) -> None:
        self.cache_path = cache_path
        self.entries = entries
        self.force_recompute = force_recompute
        self._sets: dict[int, tuple[ReducedPowers, np.ndarray, np.ndarray]] = {}

    def leading(self) -> np.ndarray:
        """The table of ``1/r`` or ``log r``, every entry."""
        entries = self.entries
        return _build_or_load_power_term(
            self.cache_path,
            entries.base,
            entries.ids,
            _term_name(entries.dim, 0),
            force_recompute=self.force_recompute,
        )

    def reduced(
        self, stored: PowerSet
    ) -> tuple[ReducedPowers, np.ndarray, np.ndarray]:
        """The functions of a set, its entries' positions, and their integrals."""
        if stored.degree not in self._sets:
            entries = self.entries
            functions = load_or_build_reduced_powers(
                self.cache_path,
                entries.dim,
                stored.degree,
                stored.extent,
                force_recompute=self.force_recompute,
            )
            where = np.flatnonzero(stored.stored[entries.target])
            data = load_or_build_set(
                self.cache_path,
                functions,
                unit_nodes(entries.q_order),
                entries.ids[where],
                entries.target[where],
                entries.mode[where],
                entries.positions,
                force_recompute=self.force_recompute,
            )
            self._sets[stored.degree] = functions, where, data
        return self._sets[stored.degree]


def build_unwindowed_per_target_terms(
    cache_path: str | pathlib.Path,
    dim: int,
    q_order: int,
    *,
    force_recompute: bool = False,
) -> int:
    """Build everything the per-target assembly stores for an order, and cache it.

    The assembly does this itself for what it needs.  Returns the number of bytes of
    the stored numbers, which serve both kernels, every parameter and every box size.
    """
    dim, q_order = _require_dim_q_order(dim, q_order)
    # the order must be a supported one
    choose_unwindowed_per_target_parameters(dim, "Yukawa", q_order, 1.0, 1.0e-10)
    powers = _StoredPowers(
        cache_path, _Entries(dim, q_order), force_recompute=force_recompute
    )
    total = powers.leading().nbytes
    for stored in stored_power_sets(dim, q_order):
        functions, _, data = powers.reduced(stored)
        total += data.nbytes + functions.coefficients.nbytes
    return int(total)


def _in_blocks(profile: _RadialProfile) -> _RadialProfile:
    """*profile* evaluated on pieces whose temporary arrays stay in the cache."""

    def evaluate(r: Any) -> np.ndarray:
        flat = np.ravel(r)
        parts = [
            np.asarray(profile(flat[i : i + _PROFILE_BLOCK]))
            for i in range(0, flat.size, _PROFILE_BLOCK)
        ]
        return np.concatenate(parts).reshape(np.shape(r))

    return evaluate


def _remainder_profile(
    dim: int,
    kernel_type: str,
    theta: float,
    coefficients: np.ndarray,
    functions: ReducedPowers,
) -> _RadialProfile:
    """The kernel minus its leading term and ``c_m h_m`` for the other terms."""
    leading = unwindowed_remainder_profile(dim, kernel_type, theta, 1)
    rest = coefficients[1:]

    def evaluate(r: Any) -> np.ndarray:
        r = np.asarray(r, dtype=np.float64)
        values = np.asarray(leading(r))
        if rest.size == 0:
            return values
        return values - np.tensordot(rest, functions(r, rest.size), axes=1)

    return evaluate


def _integrate(
    entries: _Entries, chosen: np.ndarray, profile: _RadialProfile, order: int,
    nearest: float,
) -> np.ndarray:
    """Gauss sums of *profile* for the entries *chosen*, a few targets at a time."""
    targets, inverse = np.unique(entries.target[chosen], return_inverse=True)
    nodes = order**entries.dim
    if targets.size * nodes >= _INTERPOLATE_FROM:
        positions = entries.positions[targets]
        far = np.maximum(np.abs(positions), np.abs(positions - 1.0))
        farthest = float(np.sqrt(np.max(np.sum(far * far, axis=1))))
        profile = _build_radial_ppoly(
            profile,
            nearest,
            farthest,
            0.5 * (nearest + farthest),
            deg=14,
            tol=4.0e-14,
        )
    profile = _in_blocks(profile)
    res = np.empty(chosen.size, dtype=np.complex128)
    step = max(1, _NODE_BLOCK // nodes)
    for start in range(0, targets.size, step):
        some = np.flatnonzero((inverse >= start) & (inverse < start + step))
        res[some] = _smooth_remainder_entry_values(
            entries.base,
            entries.ids[chosen[some]],
            profile,
            order,
            gauss_rule=accurate_gauss_rule,
            interpolate=False,
        )
    return res


def _assemble_unit_values(
    entries: _Entries,
    choice: UnwindowedPerTargetChoice,
    powers: _StoredPowers,
) -> tuple[np.ndarray, np.ndarray]:
    """Every entry on the unit box, and the size of the parts it is summed from."""
    dim, kernel_type, theta = choice.dim, choice.kernel_type, choice.theta
    values = np.empty(entries.ids.size, dtype=np.complex128)
    parts = np.zeros(entries.ids.size)
    distance = _near_targets(dim, choice.q_order).distance
    for p, order, _ in choice.groups:
        group = (choice.p_star == p) & (choice.smooth_quad_order == order)
        chosen = np.flatnonzero(group[entries.target])
        nearest = float(np.min(distance[group]))
        if p == 0:
            kernel = _real_parameter_unit_kernel(dim, kernel_type, theta)[2]
            values[chosen] = _integrate(entries, chosen, kernel, order, nearest)
            parts[chosen] = np.abs(values[chosen])
            continue
        coefficients = unwindowed_coefficients(dim, kernel_type, theta, p)
        functions, where, stored = powers.reduced(
            set_for_order(dim, choice.q_order, order)
        )
        place = np.searchsorted(where, chosen)
        if np.any(place >= where.size) or np.any(where[place] != chosen):
            raise RuntimeError("the stored powers lack a target of this table")
        terms = np.concatenate([
            coefficients[:1, None] * powers.leading()[None, chosen],
            coefficients[1:, None] * stored[: p - 1, place],
        ])
        remainder = _integrate(
            entries,
            chosen,
            _remainder_profile(dim, kernel_type, theta, coefficients, functions),
            order,
            0.0,
        )
        values[chosen] = remainder + np.sum(terms, axis=0)
        parts[chosen] = np.abs(remainder) + np.sum(np.abs(terms), axis=0)
    if not np.all(np.isfinite(values)):
        raise RuntimeError("unwindowed assembly produced non-finite entries")
    return values, parts


def assemble_unwindowed_per_target_table(
    cache_path: str | pathlib.Path,
    dim: int,
    kernel_type: str,
    q_order: int,
    parameter: float,
    *,
    source_box_level: int = 0,
    root_extent: float = 2.0,
    tolerance: float = 1.0e-10,
    force_term_recompute: bool = False,
) -> tuple[NearFieldInteractionTable, dict[str, Any]]:
    """Assemble a fixed-parameter table without a window, ``theta`` up to 32.

    The sibling of
    :func:`~volumential.tables.windowed_rke.assemble_unwindowed_parameterized_table`
    for larger ``theta = parameter * b``, with the same table layout and for the same
    kernels, ``"Helmholtz"`` (outgoing) and ``"Yukawa"`` in 2D and 3D.  Two things
    differ.  Each target has its own number of power terms and Gauss order, from
    :func:`~volumential.tables.windowed_rke.choose_unwindowed_per_target_parameters`;
    those beyond a distance that depends on the order get plain Gauss quadrature of
    the kernel.  And from the powers after the first a polynomial is taken out before
    they are stored, so that no sum here cancels by many digits.

    The stored integrals serve both kernels, every parameter, level and root extent.
    They are cached under ``<cache_path>.powers/`` and take up to one and a half
    minutes to build in 3D.  The tables are made in double precision.  ``mpmath`` is
    needed for a few functions of one variable: to tabulate them at the first build,
    and in every process for the estimate of the rounding.

    :arg q_order: in ``UNWINDOWED_PER_TARGET_ORDERS``.
    :arg tolerance: requested error of an entry relative to the largest entry of
        the table, at least ``UNWINDOWED_PER_TARGET_SMALLEST_TOLERANCE``.
    :returns: the table and its certificate, a :class:`dict` with

        ``error_estimate``, ``a_priori_estimate``
            the largest error estimated for a target, relative to the largest entry
            of the table.  Both are the number the settings were chosen by: nothing
            is compared with a higher order.  It is an estimate, **not a bound**;
        ``a_priori_safety_factor``
            ``UNWINDOWED_PER_TARGET_SAFETY_FACTOR``.  In every table measured the
            error was below the estimate times this factor, which is no proof either;
        ``quadrature_estimate``, ``rounding_estimate``
            the largest value over the targets of either part;
        ``settings``
            ``(p_star, smooth_quad_order, number of targets)`` of each group;
        ``p_star``, ``smooth_quad_order``
            the largest of them;
        ``condition_number``
            the largest sum of the absolute values of the parts of an entry, over the
            largest entry of the table.

        :func:`~volumential.tables.windowed_rke.unwindowed_table_provenance` gives
        the scalars to the table manager, and the table has them as ``provenance_``
        attributes.

    :raises ValueError: for an argument that is not a number of the right type.
    :raises NotImplementedError: for another kernel.
    :raises RKEParameterRangeError: for an order, ``theta`` or tolerance outside the
        range where the settings were measured.
    """
    dim, q_order = _require_dim_q_order(dim, q_order)
    kernel_type = _require_kernel_type(kernel_type)
    level = _require_integer("source_box_level", source_box_level, minimum=0)
    parameter = _require_positive_real("parameter", parameter)
    extent = _box_extent(root_extent, level)
    choice = choose_unwindowed_per_target_parameters(
        dim, kernel_type, q_order, parameter * extent, tolerance
    )
    entries = _Entries(dim, q_order)
    powers = _StoredPowers(cache_path, entries, force_recompute=force_term_recompute)
    unit_values, parts = _assemble_unit_values(entries, choice, powers)
    largest = max(float(np.max(np.abs(unit_values))), 1.0e-300)
    table = _finalize_unit_values(
        entries.base, entries.ids, unit_values, kernel_type, parameter, extent, level
    )
    cert = {
        "method": UNWINDOWED_PER_TARGET_PROVENANCE_METHOD,
        "kernel_type": kernel_type,
        "parameter": parameter,
        "theta": choice.theta,
        "theta_limit": UNWINDOWED_PER_TARGET_MAX_THETA,
        "tolerance": choice.tolerance,
        "dim": dim,
        "q_order": q_order,
        "source_box_level": level,
        "p_star": int(np.max(choice.p_star)),
        "smooth_quad_order": int(np.max(choice.smooth_quad_order)),
        "settings": choice.groups,
        "condition_number": float(np.max(parts)) / largest,
        "quadrature_estimate": float(np.max(choice.quadrature_estimates)),
        "rounding_estimate": float(np.max(choice.rounding_estimates)),
        "error_estimate": choice.a_priori_estimate,
        "a_priori_estimate": choice.a_priori_estimate,
        "a_priori_safety_factor": choice.safety_factor,
        "setting_source": "rule",
        "truncation_tail_bound": 0.0,
        "assembled_max_abs_imag": float(
            extent * extent * np.max(np.abs(np.imag(unit_values)))
        ),
        "channel_builder": "identity",
    }
    for key, value in unwindowed_table_provenance(cert).items():
        setattr(table, f"provenance_{key}", value)
    return table, cert


# vim: foldmethod=marker
