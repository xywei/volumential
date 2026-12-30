# SPDX-License-Identifier: MIT
"""Identity-built tables in Volumential's near-field table layout.

The public entry points of :mod:`volumential.tables.identity`:

* :func:`identity_cardinal_rows` gives the rows of any targets, with no table
  involved: every source mode's integral at each target, in the order of
  :class:`~volumential.tables.table.NearFieldInteractionTable`'s modes;
* :func:`build_identity_table` builds a whole near-field table, computing
  only the (case, target) rows its stored symmetry representatives need and
  storing only those representatives;
* :func:`register_identity_table` builds one and registers it in a
  :class:`~volumential.tables.cache.NearFieldInteractionTableManager` through
  the external-assembly route, so that a later solve loads it from the cache.

The kernels are the Laplace and biharmonic potentials and their target
gradients in 2D and 3D (:data:`SUPPORTED_IDENTITY_KERNELS`); a pair in
:data:`IDENTITY_ORDER_LIMITS` up to the order given there, every other one up
to the configuration's ``max_q_order``.  The same entry points build the second
and third target derivatives of the biharmonic potentials
(:data:`INTERNAL_IDENTITY_KERNELS`), which are bases for the tables of other
kernels, and those of the pure powers of the distance
(:data:`POWER_IDENTITY_KERNELS`), the terms of an expansion of another radial
kernel about the target.
"""

from __future__ import annotations

import math
import time
from collections.abc import Mapping
from dataclasses import dataclass, field
from types import MappingProxyType
from typing import TYPE_CHECKING, Any

import numpy as np

from volumential.tables.identity.channels import InverseDistanceChannel
from volumential.tables.identity.log_channel import LogDistanceChannel
from volumential.tables.identity.planar_routes import (
    evaluate_planar_rows,
    make_planar_route_setup,
    mode_integrals,
    plan_planar_routes,
)
from volumential.tables.identity.polyharmonic import (
    _BIHARMONIC_SCALE_2D,
    _BIHARMONIC_SCALE_3D,
    HIGHEST_POWER,
    DistancePowerChannel,
    DistancePowerLogChannel,
    EvenPowerChannel,
)
from volumential.tables.identity.region import AxisAlignedBox
from volumential.tables.identity.routes import (
    ROUTE_NAMES,
    IdentityBuildConfig,
    IdentityRouteError,
    RoutePlan,
    RouteSetup,
    evaluate_rows,
    make_route_setup,
    plan_routes,
)
from volumential.tables.identity.second_derivatives import (
    DistanceHessianChannel,
    PowerLogHessianChannel,
)
from volumential.tables.identity.third_derivatives import (
    DistanceThirdDerivativeChannel,
    PowerLogThirdDerivativeChannel,
)


if TYPE_CHECKING:
    from volumential.tables.cache import (
        NearFieldInteractionTableManager,
        TableRequest,
    )
    from volumential.tables.table import NearFieldInteractionTable


__all__ = [
    "AUTOMATIC_IDENTITY_KERNELS",
    "IDENTITY_GENERATOR_REVISION",
    "IDENTITY_ORDER_LIMITS",
    "INTERNAL_IDENTITY_KERNELS",
    "POWER_IDENTITY_KERNELS",
    "SUPPORTED_IDENTITY_KERNELS",
    "IdentityBuildCertificate",
    "build_identity_table",
    "identity_cardinal_rows",
    "max_identity_order",
    "register_identity_table",
]

#: Revision of the generator; recorded in every certificate and provenance.
IDENTITY_GENERATOR_REVISION = 1

#: The ``(dim, kernel_type)`` pairs this release builds for a user's kernel.
SUPPORTED_IDENTITY_KERNELS = (
    (3, "Laplace"),
    (2, "Laplace"),
    (2, "Laplace-Dx"),
    (2, "Laplace-Dy"),
    (3, "Biharmonic"),
    (2, "Biharmonic"),
    (3, "Laplace-Dx"),
    (3, "Laplace-Dy"),
    (3, "Laplace-Dz"),
    (3, "Biharmonic-Dx"),
    (3, "Biharmonic-Dy"),
    (3, "Biharmonic-Dz"),
    (2, "Biharmonic-Dx"),
    (2, "Biharmonic-Dy"),
)

#: The pairs the table manager's automatic builder (``builder="auto"``) takes
#: to the identity builder: every supported one, up to the order
#: :func:`max_identity_order` gives.
AUTOMATIC_IDENTITY_KERNELS = SUPPORTED_IDENTITY_KERNELS

#: Pairs built as bases of other tables.  They are the second and the third
#: target derivatives of the biharmonic potential, named by their axes in
#: increasing order (the other orders are the same kernel and have no name).  The
#: builder and the table manager take them by name, as they take the pairs above.
#: The recipes for the Stokeslet and the Kelvin displacement, their first
#: derivatives and their stresses (:mod:`volumential.tables.recipes`) combine
#: them.
INTERNAL_IDENTITY_KERNELS = (
    (3, "Biharmonic-Dxx"),
    (3, "Biharmonic-Dxy"),
    (3, "Biharmonic-Dxz"),
    (3, "Biharmonic-Dyy"),
    (3, "Biharmonic-Dyz"),
    (3, "Biharmonic-Dzz"),
    (2, "Biharmonic-Dxx"),
    (2, "Biharmonic-Dxy"),
    (2, "Biharmonic-Dyy"),
    (3, "Biharmonic-Dxxx"),
    (3, "Biharmonic-Dxxy"),
    (3, "Biharmonic-Dxxz"),
    (3, "Biharmonic-Dxyy"),
    (3, "Biharmonic-Dxyz"),
    (3, "Biharmonic-Dxzz"),
    (3, "Biharmonic-Dyyy"),
    (3, "Biharmonic-Dyyz"),
    (3, "Biharmonic-Dyzz"),
    (3, "Biharmonic-Dzzz"),
    (2, "Biharmonic-Dxxx"),
    (2, "Biharmonic-Dxxy"),
    (2, "Biharmonic-Dxyy"),
    (2, "Biharmonic-Dyyy"),
)

#: The powers of the distance without a constant.  ``"Power<p>"`` is ``r^p`` and
#: ``"PowerLog<p>"`` is ``r^p log r``.  In 3D every ``p`` from -1; in 2D the even
#: ones, with and without the logarithm.  Near the target the Yukawa and the
#: Helmholtz kernels are sums of these with coefficients that hold all of the
#: parameter.  :func:`build_identity_table` and :func:`identity_cardinal_rows`
#: take them by name.  The table manager has no slot for them.
POWER_IDENTITY_KERNELS = (
    *((3, f"Power{p}") for p in range(-1, HIGHEST_POWER + 1)),
    *((2, f"PowerLog{p}") for p in range(0, HIGHEST_POWER + 1, 2)),
    *((2, f"Power{p}") for p in range(0, HIGHEST_POWER + 1, 2)),
)

_ALL_KERNELS = (SUPPORTED_IDENTITY_KERNELS + INTERNAL_IDENTITY_KERNELS
                + POWER_IDENTITY_KERNELS)

_ORDER_LIMITS: dict[tuple[int, str], int] = {
    (3, "Laplace-Dx"): 14,
    (3, "Laplace-Dy"): 14,
    (3, "Laplace-Dz"): 14,
}

#: Highest order built per pair, where it is below the configuration's
#: ``max_q_order``.  The 3D gradient tables are built, measured against
#: high-precision references and tested at orders 1 to 14.  At order 15 the
#: hardest rows measured exceed the gradients' bar, 5e-12 of the table scale
#: (5.5e-12), so above 14 the builder refuses, and Duffy quadrature builds
#: them.  Read-only.
IDENTITY_ORDER_LIMITS: Mapping[tuple[int, str], int] = MappingProxyType(
    _ORDER_LIMITS)

#: The table's ``kernel_type`` (its scaling class) for the supported pairs that
#: have one, as the table manager's ``get_kernel_function_type`` gives it.
_KERNEL_SCALE_TYPES: dict[tuple[int, str], str] = {
    (3, "Laplace"): "inv_power",
    (2, "Laplace"): "log",
}


def _family_and_axes(kernel_type: str) -> tuple[str, tuple[int, ...]]:
    """``"Biharmonic-Dxy"`` as ``("Biharmonic", (0, 1))``; ``()`` for a potential."""
    family, _, suffix = kernel_type.partition("-D")
    return family, tuple("xyz".index(axis) for axis in suffix)


def _power_and_log(kernel_type: str) -> tuple[int, bool] | None:
    """``"PowerLog4"`` as ``(4, True)``; ``None`` for a kernel of another kind."""
    if not kernel_type.startswith("Power"):
        return None
    suffix = kernel_type.removeprefix("Power")
    return int(suffix.removeprefix("Log")), suffix.startswith("Log")


@dataclass(frozen=True)
class IdentityBuildCertificate:
    """What an identity build did, recorded beside the table it produced.

    :attr q_order: the order.
    :attr source_box_extent: the source box width the table is for.
    :attr source_box_level: the level that width corresponds to.
    :attr n_representatives: stored entries (the symmetry representatives).
    :attr n_rows: (case, target) rows computed.
    :attr n_entries_computed: entries computed (``n_rows * q^d``).
    :attr rows_by_route: number of rows per route name.
    :attr route_threshold: the identity route's threshold in force.
    :attr route_threshold_uncapped: the threshold before the small-order cap.
    :attr table_scale: the unit-box table scale the error target refers to.
    :attr change_of_basis_amplification: per-axis max-norm amplification of
        the change from Legendre coefficients to cardinal values.
    :attr max_row_nodes: most Gauss nodes used in one axis of a row.
    :attr max_face_nodes: most Gauss nodes used by a semi-analytic face (0 in
        2D, where every edge has a closed form).
    :attr faces_recurrence: face problems solved by the in-face recurrence
        (0 in 2D).
    :attr faces_semianalytic: face problems solved semi-analytically (0 in
        2D).
    :attr faces_skipped: faces (edges in 2D) skipped in the identity because
        their plane (line) holds the target.
    :attr generator_revision: :data:`IDENTITY_GENERATOR_REVISION`.
    :attr seconds: wall time by stage (``setup``, ``representatives``, the
        enumeration of the stored entries, which the table object caches per
        process; ``plan``, ``rows``, ``scatter``, ``total``).
    :attr dim: the spatial dimension of the table.
    :attr kernel_type: the table's kernel name, as in
        :data:`SUPPORTED_IDENTITY_KERNELS`.
    :attr rows_beyond_budget: rows planned beyond the node budget, because
        they have no admissible route within it (see
        :class:`~volumential.tables.identity.routes.IdentityBuildConfig`).
        Not part of the provenance, whose ``max_row_nodes`` and
        ``max_face_nodes`` show such a build.
    """

    q_order: int
    source_box_extent: float
    source_box_level: int
    n_representatives: int
    n_rows: int
    n_entries_computed: int
    rows_by_route: Mapping[str, int]
    route_threshold: float
    route_threshold_uncapped: float
    table_scale: float
    change_of_basis_amplification: float
    max_row_nodes: int
    max_face_nodes: int
    faces_recurrence: int
    faces_semianalytic: int
    faces_skipped: int
    generator_revision: int = IDENTITY_GENERATOR_REVISION
    seconds: Mapping[str, float] = field(default_factory=dict)
    dim: int = 3
    kernel_type: str = "Laplace"
    rows_beyond_budget: int = 0

    def as_provenance(self) -> dict[str, Any]:
        """Scalar summary for ``register_external_table(provenance=...)``.

        Wall times are left out, so that the provenance of a table is the
        same for every build of it.
        """
        out: dict[str, Any] = {
            "method": "identity",
            "generator_revision": int(self.generator_revision),
            "q_order": int(self.q_order),
            "n_representatives": int(self.n_representatives),
            "n_rows": int(self.n_rows),
            "route_threshold": float(self.route_threshold),
            "route_threshold_uncapped": float(self.route_threshold_uncapped),
            "table_scale": float(self.table_scale),
            "change_of_basis_amplification": float(
                self.change_of_basis_amplification),
            "max_row_nodes": int(self.max_row_nodes),
            "max_face_nodes": int(self.max_face_nodes),
        }
        for name in ROUTE_NAMES:
            out[f"rows_route_{name}"] = int(self.rows_by_route.get(name, 0))
        return out


# {{{ validation


def _require_supported(dim: Any, kernel_type: Any) -> None:
    if (dim, kernel_type) not in _ALL_KERNELS:
        supported = ", ".join(f"({d}, {k!r})" for d, k in SUPPORTED_IDENTITY_KERNELS)
        raise NotImplementedError(
            f"the identity builder does not support dim={dim!r}, "
            f"kernel_type={kernel_type!r}; supported: {supported}"
        )


def _require_q_order(q_order: Any) -> int:
    """*q_order* as an ``int``, if it is a positive integer."""
    try:
        q = int(q_order)
    except (TypeError, ValueError):
        q = 0
    if isinstance(q_order, bool) or q != q_order or q < 1:
        raise ValueError(f"q_order must be a positive integer, got {q_order!r}")
    return q


def max_identity_order(
    dim: int, kernel_type: str, config: IdentityBuildConfig | None = None
) -> int:
    """The highest order the identity builder builds for ``(dim, kernel_type)``.

    The configuration's ``max_q_order``, or the pair's entry of
    :data:`IDENTITY_ORDER_LIMITS` where that is lower.

    :raises NotImplementedError: for a pair not in
        :data:`SUPPORTED_IDENTITY_KERNELS`.
    """
    _require_supported(dim, kernel_type)
    config = IdentityBuildConfig() if config is None else config
    limit = _ORDER_LIMITS.get((dim, kernel_type))
    if limit is None:
        return int(config.max_q_order)
    return min(int(config.max_q_order), limit)


def _require_order_supported(
    dim: int, kernel_type: str, q: int, config: IdentityBuildConfig
) -> None:
    """Refuse an order the builder does not build, before anything is computed.

    The pair's limit comes first: above it the table is not built at any
    configuration, and the refusal says how to build it instead.  An order
    within that limit but above the configuration's ``max_q_order`` is
    refused next.
    """
    limit = _ORDER_LIMITS.get((dim, kernel_type))
    if limit is not None and q > limit:
        raise NotImplementedError(
            f"the identity builder builds {kernel_type!r} in {dim}D up to order "
            f"{limit}, got q_order {q}: higher orders of this table are not "
            "validated; build it by Duffy quadrature (builder='duffy', or the "
            "table manager's automatic builder)"
        )
    if q > config.max_q_order:
        raise ValueError(
            f"q_order {q} exceeds max_q_order {config.max_q_order} of the "
            "identity builder configuration"
        )


def _require_level(level: Any) -> int:
    try:
        val = int(level)
    except (TypeError, ValueError):
        val = -1
    if isinstance(level, bool) or val != level or val < 0:
        raise ValueError(
            f"source_box_level must be a non-negative integer, got {level!r}")
    return val


def _require_extent(name: str, value: Any) -> float:
    val = float(value)
    if not (np.isfinite(val) and val > 0):
        raise ValueError(f"{name} must be positive and finite, got {value!r}")
    return val


# }}}


def _channel_for(dim: int, kernel_type: str) -> Any:
    """The channel that computes the table of ``(dim, kernel_type)``."""
    named = _power_and_log(kernel_type)
    if named is not None:
        power, logarithm = named
        if logarithm:
            return DistancePowerLogChannel(power=power, scale=1.0)
        if power % 2:
            return DistancePowerChannel(power=power, scale=1.0)
        return EvenPowerChannel(power=power, dim=dim)
    family, axes = _family_and_axes(kernel_type)
    if len(axes) == 3:
        if dim == 3:
            return DistanceThirdDerivativeChannel(axes, scale=_BIHARMONIC_SCALE_3D)
        return PowerLogThirdDerivativeChannel(axes, scale=_BIHARMONIC_SCALE_2D)
    if len(axes) == 2:
        if dim == 3:
            return DistanceHessianChannel(axes, scale=_BIHARMONIC_SCALE_3D)
        return PowerLogHessianChannel(axes, scale=_BIHARMONIC_SCALE_2D)
    axis = axes[0] if axes else None
    if family == "Biharmonic":
        if dim == 3:
            return DistancePowerChannel(power=1, scale=_BIHARMONIC_SCALE_3D,
                                        target_derivative=axis)
        return DistancePowerLogChannel(power=2, scale=_BIHARMONIC_SCALE_2D,
                                       target_derivative=axis)
    if dim == 3:
        return InverseDistanceChannel(target_derivative=axis)
    return LogDistanceChannel(target_derivative=axis)


def _sumpy_kernel_for(dim: int, kernel_type: str) -> Any:
    """The sumpy kernel the table manager attaches to ``(dim, kernel_type)``."""
    named = _power_and_log(kernel_type)
    if named is not None:
        from volumential.kernels.free_space import distance_power

        return distance_power(dim, named[0], logarithm=named[1])

    from sumpy.kernel import AxisTargetDerivative, BiharmonicKernel, LaplaceKernel

    family, axes = _family_and_axes(kernel_type)
    kernel = BiharmonicKernel(dim) if family == "Biharmonic" else LaplaceKernel(dim)
    for axis in reversed(axes):
        kernel = AxisTargetDerivative(axis, kernel)
    return kernel


def _route_setup(
    q: int, channel: Any, region: AxisAlignedBox, config: IdentityBuildConfig,
    nodes: np.ndarray,
) -> RouteSetup:
    if region.dim == 2:
        return make_planar_route_setup(q, channel, region, config, nodes=nodes)
    return make_route_setup(q, channel, region, config, nodes=nodes)


def _evaluate(
    xi: np.ndarray,
    setup: RouteSetup,
    channel: Any,
    region: AxisAlignedBox,
    on_rows: Any,
) -> dict[str, Any]:
    """Plan and evaluate the rows of *xi*; refuse before any row is computed."""
    return _evaluate_plan(xi, setup, _plan(xi, setup, region), channel, region,
                          on_rows)


def _plan(xi: np.ndarray, setup: RouteSetup, region: AxisAlignedBox) -> RoutePlan:
    """The route of every row of *xi*."""
    if region.dim == 2:
        return plan_planar_routes(xi, setup)
    return plan_routes(xi, setup, region)


def _evaluate_plan(
    xi: np.ndarray, setup: RouteSetup, plan: RoutePlan, channel: Any,
    region: AxisAlignedBox, on_rows: Any,
) -> dict[str, Any]:
    """Evaluate the rows of *xi* by their planned routes.

    A channel with its own ``evaluate_rows``, as the members of
    :mod:`~volumential.tables.identity.family` have, does it itself.
    """
    own = getattr(channel, "evaluate_rows", None)
    if own is not None:
        return own(xi, setup, plan, on_rows)
    evaluate = evaluate_planar_rows if region.dim == 2 else evaluate_rows
    return evaluate(xi, setup, plan, channel, region, on_rows)


def _to_physical(
    values: np.ndarray,
    modes: np.ndarray | None,
    channel: Any,
    region: AxisAlignedBox,
    setup: RouteSetup,
    xi: np.ndarray | None = None,
    rows: np.ndarray | None = None,
) -> None:
    """Turn reference-frame values into physical table values, in place.

    The values scale with the half-width ``w`` as ``w^(dim + degree)``; a 2D
    channel with a log term also gains ``scale * log(w)`` times its
    :meth:`~volumential.tables.identity.log_channel.PlanarChannel.log_term`:
    the mode integrals over the reference square for ``log r``, the same for
    every target, or the moments of ``|u - xi|^2`` for ``r^2 log r`` and of
    its derivative for a derivative of that, which depend on the target.
    *modes* indexes the mode of each value (``None`` for whole rows,
    ``values`` of shape ``(T, q^2)``); *xi* are the targets of the rows in the
    reference frame and *rows* the row of each value.
    """
    w = region.length_scale
    if getattr(channel, "has_log_term", False):
        if isinstance(channel, LogDistanceChannel):
            m = mode_integrals(setup.change_of_basis).ravel()
            shift = channel.scale * math.log(w) * (m if modes is None else m[modes])
            values += shift
        else:
            if xi is None:
                raise ValueError("a target-dependent log term needs the targets")
            term = channel.log_term(xi, setup.change_of_basis)
            # (q^2, T); explicit sizes, so that no targets give (q^2, 0)
            term = term.reshape(term.shape[0] * term.shape[1], term.shape[2])
            factor = channel.scale * math.log(w)
            if modes is None:
                values += factor * term.T
            else:
                values += factor * term[modes, rows]
    _scale_by_length(values, w, channel.dim + channel.degree)


def identity_cardinal_rows(
    targets: np.ndarray,
    q_order: int,
    *,
    kernel_type: str = "Laplace",
    source_box_extent: float = 1.0,
    config: IdentityBuildConfig | None = None,
) -> np.ndarray:
    """Integrals of every cardinal source mode against the kernel.

    The source box is ``[0, b]^d`` with ``b`` = *source_box_extent* and ``d``
    the targets' dimension, its modes the tensor Lagrange cardinal functions
    at the Gauss-Legendre nodes ``b (x_i + 1) / 2``, as in
    :class:`~volumential.tables.table.NearFieldInteractionTable`.  The kernel
    is ``1/(4 pi r)`` in 3D and ``-(1/(2 pi)) log r`` in 2D for
    ``"Laplace"``, and its derivative in the target's ``x``, ``y`` or ``z``
    for ``"Laplace-Dx"``, ``"Laplace-Dy"`` and ``"Laplace-Dz"`` (3D only),
    up to the order :func:`max_identity_order` gives.  For ``"Biharmonic"`` it is
    ``-r / (8 pi)`` in 3D and ``r^2 log r / (8 pi)`` in 2D, as
    :class:`sumpy.kernel.BiharmonicKernel` has it, and for
    ``"Biharmonic-Dx"``, ``"Biharmonic-Dy"`` and ``"Biharmonic-Dz"`` (3D only)
    the derivative of that in the target's coordinate.  Two or three axes, in
    increasing order, name a second or third derivative of it, as in
    ``"Biharmonic-Dxy"`` and ``"Biharmonic-Dxyy"``
    (:data:`INTERNAL_IDENTITY_KERNELS`).  ``"Power3"`` is ``r^3`` and
    ``"PowerLog4"`` is ``r^4 log r``, without a constant
    (:data:`POWER_IDENTITY_KERNELS`).

    :arg targets: target points of shape ``(T, d)``, ``d`` 2 or 3, in the same
        frame, anywhere: inside the box, outside it, or on its faces, edges
        and corners.
    :arg kernel_type: one of the kernels of :data:`SUPPORTED_IDENTITY_KERNELS`
        for that dimension.
    :returns: an array of shape ``(T, q^d)``: in 3D entry ``[t, a0 q^2 + a1 q +
        a2]`` is ``int l_a0(y0) l_a1(y1) l_a2(y2) G(x_t - y) dy``; in 2D entry
        ``[t, a0 q + a1]`` is ``int l_a0(y0) l_a1(y1) G(x_t - y) dy``, ``G``
        the kernel.
    :raises NotImplementedError: for a kernel this release does not build, or
        an order above its limit (:data:`IDENTITY_ORDER_LIMITS`).
    :raises IdentityRouteError: if some target has no admissible route.
    """
    config = IdentityBuildConfig() if config is None else config
    q = _require_q_order(q_order)
    pts = np.asarray(targets, dtype=np.float64)
    if pts.ndim != 2 or pts.shape[1] not in (2, 3):
        raise ValueError(
            f"targets must have shape (T, 2) or (T, 3), got {pts.shape}")
    dim = int(pts.shape[1])
    _require_supported(dim, kernel_type)
    _require_order_supported(dim, kernel_type, q, config)
    if not np.all(np.isfinite(pts)):
        raise ValueError("targets must be finite")
    region = AxisAlignedBox(
        _require_extent("source_box_extent", source_box_extent), dim=dim)
    channel = _channel_for(dim, kernel_type)
    phys = _physical_nodes(q, region.extent)
    nodes = region.to_reference(np.column_stack([phys] * dim))[:, 0]
    setup = _route_setup(q, channel, region, config, nodes)
    xi = region.to_reference(pts)
    out = np.empty((pts.shape[0], q**dim))

    def store(idx: np.ndarray, values: np.ndarray) -> None:
        out[idx] = values

    _evaluate(xi, setup, channel, region, store)
    _to_physical(out, None, channel, region, setup, xi=xi)
    if not np.all(np.isfinite(out)):
        bad = int(np.flatnonzero(~np.all(np.isfinite(out), axis=1))[0])
        raise IdentityRouteError(
            f"non-finite row at target {pts[bad].tolist()}; no route "
            "evaluated this target to a finite value"
        )
    return out


def _scale_by_length(values: np.ndarray, length: float, power: int) -> None:
    """Multiply *values* in place by ``length**power``, one factor at a time.

    The power itself can overflow where the scaled values are representable.
    A value that overflows becomes infinite without a warning: the callers
    refuse a non-finite result.
    """
    with np.errstate(over="ignore"):
        for _ in range(abs(int(power))):
            if power > 0:
                values *= length
            else:
                values /= length


def _physical_nodes(q: int, extent: float) -> np.ndarray:
    """The table's 1D points: ``0.5 b (x + 1)`` for the Gauss nodes ``x``."""
    nodes_1d, _ = np.polynomial.legendre.leggauss(q)
    return 0.5 * extent * (nodes_1d + 1.0)


class _RowIndex:
    """The rows of a table's stored entries, grouped without whole-table keys.

    A row is a (case, target point) pair; the build evaluates each row once
    and keeps the modes its stored entries read.  The rows are listed case by
    case and, within a case, by ascending target, which is the sorted order
    of the keys ``case q^d + target``.  Per stored entry only its position
    within its case's slice of the ascending ids is kept (4 bytes), grouped
    by row; everything else is per case or per row.
    """

    def __init__(self, ids: np.ndarray, n_q: int, n_cases: int) -> None:
        self.n_q = np.int64(n_q)
        n_pairs = self.n_q * self.n_q
        bounds = np.searchsorted(
            ids, np.arange(n_cases + 1, dtype=np.int64) * n_pairs)
        self.order = np.empty(ids.size, dtype=np.int32)
        cases, targets, counts = [], [], []
        for c in range(n_cases):
            lo, hi = int(bounds[c]), int(bounds[c + 1])
            if lo == hi:
                continue
            tgt = ids[lo:hi] % self.n_q
            self.order[lo:hi] = np.argsort(tgt, kind="stable")
            uniq, cnt = np.unique(tgt, return_counts=True)
            cases.append(np.full(uniq.size, c, dtype=np.int64))
            targets.append(uniq.astype(np.int64))
            counts.append(cnt.astype(np.int64))
        self.row_case = (np.concatenate(cases) if cases
                         else np.empty(0, dtype=np.int64))
        self.row_target = (np.concatenate(targets) if targets
                           else np.empty(0, dtype=np.int64))
        cnt_all = (np.concatenate(counts) if counts
                   else np.empty(0, dtype=np.int64))
        self.starts = np.zeros(cnt_all.size + 1, dtype=np.int64)
        np.cumsum(cnt_all, out=self.starts[1:])
        self.case_start = bounds[:-1].astype(np.int64)
        self.n_rows = int(self.row_case.size)

    def positions(self, idx: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Positions of the stored entries of rows *idx*, and each one's row slot."""
        lo = self.starts[idx]
        hi = self.starts[idx + 1]
        counts = hi - lo
        local = np.repeat(np.arange(idx.size, dtype=np.int64), counts)
        within = np.arange(int(counts.sum()), dtype=np.int64) - np.repeat(
            np.cumsum(counts) - counts, counts)
        flat = np.repeat(lo, counts) + within
        pos = self.case_start[self.row_case[idx]][local] + self.order[flat]
        return pos, local


class _PhysicalTerms:
    """:func:`_to_physical`'s terms, computed once and applied chunk by chunk.

    Each value goes through the same floating-point operations as in
    :func:`_to_physical` (the log term added, then one multiplication by the
    length scale per power), so a table built chunk by chunk has the same
    bits.
    """

    def __init__(self, channel: Any, region: AxisAlignedBox, setup: RouteSetup,
                 xi: np.ndarray) -> None:
        self.w = region.length_scale
        self.power = channel.dim + channel.degree
        self.mode_shift: np.ndarray | None = None
        self.row_term: np.ndarray | None = None
        self.factor = 0.0
        if getattr(channel, "has_log_term", False):
            self.factor = channel.scale * math.log(self.w)
            if isinstance(channel, LogDistanceChannel):
                self.mode_shift = mode_integrals(setup.change_of_basis).ravel()
            elif getattr(channel, "log_term_is_constant", False):
                self.mode_shift = channel.log_term(
                    xi[:1], setup.change_of_basis).ravel()
            else:
                term = channel.log_term(xi, setup.change_of_basis)
                self.row_term = term.reshape(term.shape[0] * term.shape[1],
                                             term.shape[2])

    def apply(self, values: np.ndarray, modes: np.ndarray,
              rows: np.ndarray) -> None:
        """Turn reference-frame *values* of (*modes*, *rows*) physical, in place."""
        if self.mode_shift is not None:
            values += self.factor * self.mode_shift[modes]
        elif self.row_term is not None:
            values += self.factor * self.row_term[modes, rows]
        _scale_by_length(values, self.w, self.power)


@dataclass(frozen=True)
class _Filled:
    """What :func:`_fill_table` did."""

    setup: RouteSetup
    plan: RoutePlan
    stats: Mapping[str, Any]
    n_entries: int
    seconds: Mapping[str, float]


def _fill_table(
    table: Any, channel: Any, region: AxisAlignedBox, config: IdentityBuildConfig,
) -> _Filled:
    """Compute the stored entries of an empty *table* of *channel*'s kernel."""
    dim, q = region.dim, int(table.quad_order)
    t_start = time.perf_counter()
    if dim == 2:
        # the mode integrals a Duffy build computes as well
        table.build_normalizer_table()
        setattr(table, "has_normalizers", True)  # noqa: B010
    first_points = np.asarray(table.q_points[:q], dtype=np.float64)
    nodes = region.to_reference(first_points)[:, dim - 1]
    setup = _route_setup(q, channel, region, config, nodes)
    t_setup = time.perf_counter()

    ids = np.asarray(table._get_invariant_entry_ids(), dtype=np.int64)
    if ids.size > 1 and not np.all(ids[:-1] < ids[1:]):
        # the scalar groups list their representatives in compact order; the
        # table stores them ascending, as set_reduced_table_data sorts them
        ids = np.sort(ids)
    t_ids = time.perf_counter()
    rows_index = _RowIndex(ids, q**dim, int(table.n_cases))
    all_targets = table._get_case_target_points()  # (dim, n_cases, q^dim)
    xi = region.to_reference(
        all_targets[:, rows_index.row_case, rows_index.row_target].T)
    plan = _plan(xi, setup, region)
    t_plan = time.perf_counter()

    values = np.empty(ids.size)
    physical = _PhysicalTerms(channel, region, setup, xi)
    scatter_seconds = 0.0

    def scatter(idx: np.ndarray, rows: np.ndarray) -> None:
        nonlocal scatter_seconds
        t0 = time.perf_counter()
        pos, local = rows_index.positions(idx)
        mode = (ids[pos] // rows_index.n_q) % rows_index.n_q
        chunk = rows[local, mode]
        physical.apply(chunk, mode, idx[local])
        values[pos] = chunk
        scatter_seconds += time.perf_counter() - t0

    stats = _evaluate_plan(xi, setup, plan, channel, region, scatter)
    t_rows = time.perf_counter()

    if not np.all(np.isfinite(values)):
        bad = int(np.flatnonzero(~np.isfinite(values))[0])
        raise IdentityRouteError(
            f"non-finite entry {int(ids[bad])} in the identity build at q = {q}")
    table.set_reduced_table_data(ids, values)
    return _Filled(
        setup=setup, plan=plan, stats=stats, n_entries=int(ids.size),
        seconds={
            "setup": t_setup - t_start,
            "representatives": t_ids - t_setup,
            "plan": t_plan - t_ids,
            "rows": t_rows - t_plan - scatter_seconds,
            "scatter": scatter_seconds,
        })


def build_identity_table(
    dim: int,
    kernel_type: str,
    q_order: int,
    *,
    source_box_level: int = 0,
    root_extent: float = 1.0,
    config: IdentityBuildConfig | None = None,
) -> tuple[NearFieldInteractionTable, IdentityBuildCertificate]:
    """Build a near-field table by the identity.

    Only the symmetry representatives the table stores are filled (the same
    entries a Duffy build computes and the table cache stores), from the
    (case, target) rows they need.  The table's ``build_method`` is
    ``"ExternalAssembly"``.  A 2D table also carries the mode integrals
    ``mode_normalizers`` a Duffy build computes, which the 2D Laplace level
    scaling uses.

    The biharmonic tables, gradients included, have no single-table level law
    in Volumential's List 1 path: a solve uses one table per source box level,
    so build (or register) one per level it needs.

    A 3D gradient table (``-Dx``, ``-Dy``, ``-Dz``) is invariant only
    under the symmetries of the box that keep its axis, with a sign where
    they reverse it, so it stores about three times as many representatives
    as the potential's.  The stored entries are listed from the symmetry
    group in closed form, case by case
    (:func:`~volumential.tables.orbits.enumerate_orbit_representatives`),
    and grouped by row without arrays over the whole table, so a build
    holds about 22 to 24 bytes per stored entry for a 3D gradient table
    (1.5 GiB at its order limit, 14) and about 30 for a 3D potential table
    (2.2 GiB at order 17), measured on a Haswell-class host.

    :arg dim: spatial dimension, 2 or 3.
    :arg kernel_type: ``"Laplace"`` or ``"Biharmonic"``, or either with
        ``-Dx``, ``-Dy`` or, in 3D, ``-Dz`` appended
        (:data:`SUPPORTED_IDENTITY_KERNELS`); or a second or third derivative
        of ``"Biharmonic"``, such as ``"Biharmonic-Dxy"``, as a base for another
        kernel's table (:data:`INTERNAL_IDENTITY_KERNELS`); or a power of the
        distance, such as ``"Power3"`` or, in 2D, ``"PowerLog4"``
        (:data:`POWER_IDENTITY_KERNELS`).
    :arg q_order: nodes per axis, from 1 to :func:`max_identity_order`.
    :arg source_box_level: the table is for boxes of width
        ``root_extent * 2**(-source_box_level)``.
    :arg root_extent: the root box width.
    :returns: the built table and its :class:`IdentityBuildCertificate`.
    :raises NotImplementedError: for any other ``(dim, kernel_type)``, or an
        order above the pair's limit (:data:`IDENTITY_ORDER_LIMITS`), before
        anything is computed.
    :raises IdentityRouteError: if some row has no admissible route; nothing
        is returned in that case.
    """
    from volumential.tables.table import (
        EXTERNAL_TABLE_BUILD_METHOD,
        NearFieldInteractionTable,
    )

    t_start = time.perf_counter()
    _require_supported(dim, kernel_type)
    config = IdentityBuildConfig() if config is None else config
    q = _require_q_order(q_order)
    _require_order_supported(dim, kernel_type, q, config)
    level = _require_level(source_box_level)
    extent = _require_extent("root_extent", root_extent) * 0.5**level
    region = AxisAlignedBox(extent, dim=dim)
    channel = _channel_for(dim, kernel_type)
    scale_type = _KERNEL_SCALE_TYPES.get((dim, kernel_type))

    table_kwargs: dict[str, Any] = {
        "quad_order": q,
        "dim": dim,
        "kernel_type": scale_type,
        "sumpy_kernel": _sumpy_kernel_for(dim, kernel_type),
        "source_box_extent": extent,
        "dtype": np.float64,
        "progress_bar": False,
    }
    table = NearFieldInteractionTable(**table_kwargs)
    t_table = time.perf_counter()
    filled = _fill_table(table, channel, region, config)
    setup, stats = filled.setup, filled.stats
    table.build_method = EXTERNAL_TABLE_BUILD_METHOD
    table.build_routing = None
    table.build_fallback_reason = None
    table.builder_revision = None
    # attributes a manager-built table carries as well
    setattr(table, "source_box_level", level)  # noqa: B010
    setattr(table, "kernel_type_cached", scale_type)  # noqa: B010
    table.is_built = True
    t_end = time.perf_counter()
    seconds = {
        **filled.seconds, "setup": t_table - t_start + filled.seconds["setup"],
        "total": t_end - t_start}

    certificate = IdentityBuildCertificate(
        q_order=q,
        source_box_extent=extent,
        source_box_level=level,
        n_representatives=filled.n_entries,
        n_rows=filled.plan.route.size,
        n_entries_computed=filled.plan.route.size * q**dim,
        rows_by_route={name: int(stats[f"rows_{name}"]) for name in ROUTE_NAMES},
        route_threshold=setup.threshold,
        route_threshold_uncapped=setup.threshold_uncapped,
        table_scale=setup.table_scale,
        change_of_basis_amplification=setup.amplification,
        max_row_nodes=int(stats["max_row_nodes"]),
        max_face_nodes=int(stats["max_face_nodes"]),
        faces_recurrence=int(stats["faces_recurrence"]),
        faces_semianalytic=int(stats["faces_semianalytic"]),
        faces_skipped=int(stats["faces_skipped"]),
        seconds=seconds,
        dim=dim,
        kernel_type=kernel_type,
        rows_beyond_budget=(0 if filled.plan.beyond_budget is None
                            else int(np.sum(filled.plan.beyond_budget))),
    )
    for key, val in certificate.as_provenance().items():
        setattr(table, f"provenance_{key}", val)
    return table, certificate


def register_identity_table(
    manager: NearFieldInteractionTableManager,
    dim: int,
    kernel_type: str,
    q_order: int,
    *,
    source_box_level: int = 0,
    config: IdentityBuildConfig | None = None,
) -> tuple[TableRequest, IdentityBuildCertificate]:
    """Build a table by the identity and register it in *manager*'s cache.

    The table is built for the manager's ``root_extent`` at
    *source_box_level*, so that ``manager.get_table(dim, kernel_type,
    q_order, source_box_level)`` loads it afterwards instead of building one
    by Duffy quadrature.  The certificate's scalar summary is stored as the
    record's provenance (``provenance_method == "identity"`` and so on).

    The record holds float64 values.  A ``float32`` or ``complex64`` manager
    takes it where its automatic builder builds the slot by the identity, and
    so casts the record on load; otherwise the registration is refused, since
    that manager could not load the record.

    A later request for the same slot that passes a ``build_config`` is not
    served from this record, which stores none: a writable manager builds
    that request's table by Duffy quadrature and returns it, and the record
    stays where the automatic builder builds the slot by the identity (see
    :data:`AUTOMATIC_IDENTITY_KERNELS`); a read-only manager raises
    :exc:`RuntimeError`.

    :returns: the cache request of the registered slot and the certificate.
    :raises RuntimeError: if *manager* is read-only, before anything is built.
    :raises NotImplementedError: for an unsupported pair or an order above
        its limit, before anything is built or registered.
    :raises ValueError: if *manager* could not load the record in its dtype.
    """
    from volumential.tables.cache import TableRequest

    _require_supported(dim, kernel_type)
    if (dim, kernel_type) in POWER_IDENTITY_KERNELS:
        raise NotImplementedError(
            f"the table manager has no slot for {kernel_type!r}: build the table "
            "with build_identity_table")
    config = IdentityBuildConfig() if config is None else config
    _require_order_supported(dim, kernel_type, _require_q_order(q_order),
                             config)
    if manager._read_only:
        raise RuntimeError(
            "register_identity_table is not supported in read-only mode")
    table, certificate = build_identity_table(
        dim, kernel_type, q_order,
        source_box_level=source_box_level,
        root_extent=float(manager.root_extent),
        config=config,
    )
    dtype = manager.dtype
    if manager._auto_builds_off_duffy(
            TableRequest.from_args(dim, kernel_type, q_order, source_box_level), {}):
        # the manager's lookups cast the float64 record to its dtype
        dtype = np.result_type(np.float64, dtype).type
    request = manager.register_external_table(
        dim, kernel_type, q_order, table,
        source_box_level=source_box_level,
        provenance=certificate.as_provenance(),
        dtype=dtype,
    )
    return request, certificate
