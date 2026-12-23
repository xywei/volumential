# SPDX-License-Identifier: MIT
r"""Near-field tables of a kernel family, from one description of the kernel.

A member is a homogeneous kernel written as data, a combination of monomials in
the offset ``d = u - xi`` (source minus target) times powers of its length, and
in 2D of its logarithm,

.. math:: k(d) = \sum_t c_t\, d^{\beta_t}\, r^{p_t} (\log r)^{m_t},

made from :func:`~volumential.tables.identity.family_terms.power` and
:func:`~volumential.tables.identity.family_terms.log_power` by differentiation,
sums and multiples::

    laplace = power(-1) / (4 * pi)
    biharmonic_dxy = -power(1).diff(0).diff(1) / (8 * pi)
    laplace_2d = -log_power(0) / (2 * pi)

Everything the table builder needs follows from that data:

* the volume recurrence of the Euler identity, whose only traces of the kernel
  are its degree of homogeneity and what its logarithm multiplies;
* the moments along a line, from a few functions of the offset along it
  (:func:`~volumential.tables.identity.family_terms.line_terms`);
* the faces next to the target, by recurrences that start from ``1/r`` and
  ``r`` (:mod:`~volumential.tables.identity.family_spatial`);
* the kernel's own values, for targets far from the box.

The numbers are computed by the Loopty kernels of
:mod:`~volumential.tables.identity.family_kernels`, compiled once for all
members and orders.  The choice of a route per row, and the symmetry and layout
of the stored table, are those of the hand-written builder
(:mod:`~volumential.tables.identity.routes`,
:mod:`~volumential.tables.identity.planar_routes` and
:mod:`~volumential.tables.identity.layout`).

A member needs a degree above minus the dimension, so that it can be integrated
through the target.  In 3D it may hold ``1/r``, ``r``, and the first derivative
of ``1/r`` and the first to third ones of ``r``; in 2D the same of ``log r`` and
``r^2 log r``.  Any other term is refused.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np

from volumential.tables.identity import family_planar, family_spatial
from volumential.tables.identity.family_compiled import kernel_schedule
from volumential.tables.identity.family_terms import (
    Kernel,
    combination,
    family_member,
    line_combination,
    line_terms,
    log_power,
    power,
)
from volumential.tables.identity.layout import (
    _evaluate,
    _fill_table,
    _route_setup,
)
from volumential.tables.identity.region import AxisAlignedBox, PlanarFace
from volumential.tables.identity.routes import (
    IdentityBuildConfig,
    RoutePlan,
    RouteSetup,
)


__all__ = [
    "FAMILY_CONFIG",
    "FamilyChannel",
    "Kernel",
    "PlanarFamilyChannel",
    "build_family_table",
    "combination",
    "family_channel",
    "family_member",
    "family_rows",
    "kernel_schedule",
    "line_combination",
    "line_terms",
    "log_power",
    "power",
]


#: The builder's settings for a member.  The recurrences may amplify rounding
#: by a third of what the hand-written builder allows, since the quadrature
#: rows that replace theirs are cheap here.
FAMILY_CONFIG = IdentityBuildConfig(error_target=3e-12, route_threshold_cap=30.0)


# {{{ members as channels of the route planner


def _require_integrable(kernel: Kernel) -> None:
    if kernel.dim + kernel.degree <= 0:
        raise NotImplementedError(
            f"a kernel of degree {kernel.degree} in {kernel.dim}D is not "
            "integrable at the target")


@dataclass(frozen=True)
class FamilyChannel:
    """A 3D member as a channel of the route planner and the evaluation."""

    member: Kernel
    dim: int = 3
    scale: float = 1.0

    def __post_init__(self) -> None:
        """Refuse a kernel that cannot be integrated through the target."""
        _require_integrable(self.member)

    @property
    def degree(self) -> int:
        """Degree of homogeneity."""
        return self.member.degree

    @property
    def threshold_channel(self) -> FamilyChannel | None:
        """The potential whose route threshold a directional kernel takes."""
        return None if self.member.is_radial else FamilyChannel(power(-1))

    @property
    def prefers_closed_faces(self) -> bool:
        """Whether the recurrences of a near face differentiate.

        Each derivative costs digits, so such a member takes Gauss quadrature
        wherever that is affordable.
        """
        return any(p < -1 for (_beta, p, _m), _ in self.member.terms)

    @property
    def center_potential(self) -> float:
        """The integral over the reference box at its centre, from its faces."""
        return family_spatial.center_potential(self.member)

    @property
    def has_parity(self) -> bool:
        """Whether mirrored targets have mirrored rows, up to their sign."""
        return self.member.has_parity

    def displacement_kernel(
        self, d0: np.ndarray, d1: np.ndarray, d2: np.ndarray, r2: np.ndarray
    ) -> np.ndarray:
        """Kernel values at offsets ``u - xi`` of squared length *r2*."""
        return self.member((d0, d1, d2), r2)

    def face_channel(self, normal_axis: int) -> _FamilyFaces:
        """The face moments on the faces normal to *normal_axis*."""
        return _FamilyFaces(self.member, normal_axis)

    def volume_moments(
        self, xi: np.ndarray, faces: Any, face_values: Any, n: int
    ) -> np.ndarray:
        """Volume moments ``(n^3, T)`` from the faces."""
        moments = np.stack(face_values).reshape(3, 2, n, n, -1)
        rows = family_spatial.euler_rows(self.member, xi, moments, np.eye(n))
        return np.moveaxis(rows.reshape(xi.shape[0], n**3), 0, 1)

    def evaluate_rows(
        self, xi: np.ndarray, setup: RouteSetup, plan: RoutePlan,
        on_rows: Callable[[np.ndarray, np.ndarray], None],
    ) -> dict[str, float | int]:
        """Evaluate the rows of *xi* by their planned routes."""
        return family_spatial.evaluate_rows(self, xi, setup, plan, on_rows)


@dataclass(frozen=True)
class _FamilyFaces:
    """A member's moments on faces of one orientation, for the route code."""

    kernel: Kernel
    normal: int

    def face_moments_recurrence(
        self, height: np.ndarray, eta0: np.ndarray, eta1: np.ndarray, n: int
    ) -> np.ndarray:
        """Face moments ``(n, n, N)`` by the recurrences."""
        return np.moveaxis(family_spatial.near_faces(
            self.kernel, self.normal, height, eta0, eta1, n), 0, 2)

    def face_moments_semianalytic(
        self, height: np.ndarray, eta0: np.ndarray, eta1: np.ndarray, n: int,
        gauss_axis: int, n_nodes: int,
    ) -> np.ndarray:
        """Face moments ``(n, n, N)`` by Gauss quadrature along *gauss_axis*."""
        return np.moveaxis(family_spatial.gauss_faces(
            self.kernel, self.normal, gauss_axis, height, eta0, eta1, n,
            n_nodes), 0, 2)


@dataclass(frozen=True)
class PlanarFamilyChannel:
    """A 2D member as a channel of the 2D route planner and the evaluation.

    It has the members of the protocol
    :class:`~volumential.tables.identity.log_channel.PlanarChannel`, with
    ``edge_moments`` in place of the segment methods.
    """

    member: Kernel
    dim: int = 2
    scale: float = 1.0
    target_derivative: None = None

    def __post_init__(self) -> None:
        """Refuse a kernel that cannot be integrated through the target."""
        _require_integrable(self.member)

    @property
    def degree(self) -> int:
        """Degree of homogeneity."""
        return self.member.degree

    @property
    def threshold_channel(self) -> PlanarFamilyChannel | None:
        """The potential whose route threshold a directional kernel takes."""
        return None if self.member.is_radial else PlanarFamilyChannel(log_power(0))

    @property
    def has_log_term(self) -> bool:
        """Whether a change of length adds a term, as for a member with a logarithm."""
        return self.member.log_part is not None

    @property
    def log_term_is_constant(self) -> bool:
        """Whether that term is the same for every target."""
        log_part = self.member.log_part
        return log_part is not None and log_part.degree == 0 and log_part.is_radial

    @property
    def center_potential(self) -> float:
        """The integral over the reference square at its centre."""
        return family_planar.center_potential(self.member)

    def kernel(self, d0: np.ndarray, d1: np.ndarray) -> np.ndarray:
        """Kernel values at offsets ``u - xi``."""
        return self.member((d0, d1), d0 * d0 + d1 * d1)

    def edge_moments(
        self, height: np.ndarray, axial: np.ndarray, n: int, normal_axis: int
    ) -> np.ndarray:
        """Moments ``(n, N)`` along lines normal to *normal_axis*."""
        return family_planar.line_moments(
            self.member, normal_axis, height, axial, n)

    def volume_moments(
        self, xi: np.ndarray, faces: Sequence[PlanarFace],
        edge_values: Sequence[np.ndarray], n: int,
    ) -> np.ndarray:
        """Volume moments ``(n^2, T)`` from the edges."""
        edges = np.empty((2, 2, n, xi.shape[0]))
        for face, values in zip(faces, edge_values, strict=True):
            edges[face.normal_axis, int(face.side < 0)] = values
        rows = family_planar.euler_rows(self.member, xi, edges, np.eye(n))
        return np.moveaxis(rows.reshape(xi.shape[0], n * n), 0, 1)

    def log_term(self, xi: np.ndarray, change_of_basis: np.ndarray) -> np.ndarray:
        """What ``log lam`` multiplies when lengths grow by ``lam``.

        :returns: the cardinal moments ``(q, q, T)``.
        """
        log_part = self.member.log_part
        n = change_of_basis.shape[0]
        if log_part is None:
            return np.zeros((n, n, xi.shape[0]))
        nodes, weights = family_planar.weighted_legendre(
            n, n // 2 + 1 + log_part.degree)
        return family_planar.polynomial_rows(
            log_part, xi, nodes, change_of_basis @ weights)

    def evaluate_rows(
        self, xi: np.ndarray, setup: RouteSetup, plan: RoutePlan,
        on_rows: Callable[[np.ndarray, np.ndarray], None],
    ) -> dict[str, float | int]:
        """Evaluate the rows of *xi* by their planned routes."""
        return family_planar.evaluate_rows(self, xi, setup, plan, on_rows)


def family_channel(kernel: Kernel) -> Any:
    """The channel of a member."""
    return (PlanarFamilyChannel if kernel.dim == 2 else FamilyChannel)(kernel)


# }}}


# {{{ rows and tables


def family_rows(
    kernel: Kernel, targets: np.ndarray, q_order: int, *,
    config: IdentityBuildConfig | None = None,
) -> np.ndarray:
    """Integrals of a member against every cardinal function of ``[-1, 1]^d``.

    :arg targets: targets of shape ``(T, d)`` in the reference frame.
    :returns: an array of shape ``(T, q_order**d)``.
    """
    xi = np.asarray(targets, dtype=np.float64)
    region = AxisAlignedBox(2.0, dim=kernel.dim)
    channel = family_channel(kernel)
    nodes = np.polynomial.legendre.leggauss(q_order)[0]
    setup = _route_setup(
        q_order, channel, region,
        FAMILY_CONFIG if config is None else config, nodes)
    out = np.empty((xi.shape[0], q_order**kernel.dim))

    def store(idx: np.ndarray, values: np.ndarray) -> None:
        out[idx] = values

    _evaluate(xi, setup, channel, region, store)
    return out


def build_family_table(
    kernel: Kernel, sumpy_kernel: Any, q_order: int, *,
    source_box_extent: float = 1.0,
    config: IdentityBuildConfig | None = None,
) -> tuple[Any, dict[str, float | int]]:
    """Build the near-field table of a member.

    :arg sumpy_kernel: the same kernel for sumpy; the table's symmetries and
        its evaluation at run time come from it.
    :returns: the table, holding its symmetry representatives, and the counts
        of the evaluation.
    """
    from volumential.tables.table import (
        EXTERNAL_TABLE_BUILD_METHOD,
        NearFieldInteractionTable,
    )

    options: dict[str, Any] = {
        "source_box_extent": source_box_extent, "dtype": np.float64,
        "progress_bar": False}
    table = NearFieldInteractionTable(
        quad_order=q_order, dim=kernel.dim, sumpy_kernel=sumpy_kernel, **options)
    filled = _fill_table(
        table, family_channel(kernel), AxisAlignedBox(source_box_extent, kernel.dim),
        FAMILY_CONFIG if config is None else config)
    table.build_method = EXTERNAL_TABLE_BUILD_METHOD
    table.is_built = True
    return table, {**filled.stats, "table_scale": filled.setup.table_scale}


# }}}
