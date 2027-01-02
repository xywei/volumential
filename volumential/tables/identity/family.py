# SPDX-License-Identifier: MIT
"""Near-field tables of a homogeneous kernel family from its algebraic terms."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np

from volumential.tables.identity import (
    family_planar,
    family_spatial,
    routes as _routes,
)
from volumential.tables.identity.family_compiled import (
    kernel_schedule,
    weighted_legendre,
)
from volumential.tables.identity.family_terms import (
    Kernel,
    combination,
    family_member,
    line_combination,
    line_terms,
    log_power,
    power,
)
from volumential.tables.identity.layout import _eval_rows, _fill_table
from volumential.tables.identity.legendre import accurate_gauss_rule
from volumential.tables.identity.polyharmonic import (
    PowerSeriesAccuracyEstimate,
    estimate_power_series_accuracy,
    max_power_series_theta,
    validate_power_series_accuracy,
)
from volumential.tables.identity.region import AxisAlignedBox, PlanarFace
from volumential.tables.identity.routes import IdentityBuildConfig


__all__ = [
    "FAMILY_CONFIG", "FamilyChannel", "Kernel", "PlanarFamilyChannel",
    "PowerSeriesAccuracyEstimate", "build_family_table", "combination",
    "estimate_power_series_accuracy", "family_channel", "family_member",
    "family_rows", "kernel_schedule", "line_combination", "line_terms",
    "log_power", "max_power_series_theta", "power",
    "validate_power_series_accuracy",
]

#: Default route-planner settings for the family builder.
FAMILY_CONFIG = IdentityBuildConfig(error_target=3e-12, route_threshold_cap=30.0)


class _FamilyChannelBase:
    member: Kernel
    dim: int
    scale: float
    gauss_rule = staticmethod(accurate_gauss_rule)

    def __post_init__(self) -> None:
        """Refuse a kernel that is not integrable at the target."""
        if self.member.dim + self.member.degree <= 0:
            raise NotImplementedError(
                f"a kernel of degree {self.member.degree} in {self.member.dim}D "
                "is not integrable at the target")

    @property
    def degree(self) -> int:
        """Degree of homogeneity."""
        return self.member.degree

    @property
    def center_potential(self) -> float:
        """Integral over ``[-1, 1]^dim`` at its centre."""
        mod = family_planar if self.dim == 2 else family_spatial
        return mod.center_potential(self.member)

    @property
    def threshold_channel(self) -> Any:
        """Potential whose route threshold a directional kernel takes."""
        return None if self.member.is_radial else (
            PlanarFamilyChannel(log_power(0)) if self.dim == 2
            else FamilyChannel(power(-1)))

    def evaluate_rows(
        self, xi: np.ndarray, setup: _routes.RouteSetup, plan: _routes.RoutePlan,
        on_rows: Callable[[np.ndarray, np.ndarray], None],
    ) -> dict[str, float | int]:
        """Evaluate rows of *xi* by their planned routes."""
        mod = family_planar if self.dim == 2 else family_spatial
        return mod.evaluate_rows(self, xi, setup, plan, on_rows)


@dataclass(frozen=True)
class FamilyChannel(_FamilyChannelBase):
    """3D :class:`Kernel` adapted as a route-planner channel."""

    member: Kernel
    dim: int = 3
    scale: float = 1.0

    @property
    def prefers_closed_faces(self) -> bool:
        """Whether near-face recurrences differentiate."""
        return any(p < -1 for (_b, p, _m), _ in self.member.terms)

    @property
    def has_parity(self) -> bool:
        """Whether mirrored targets produce mirrored rows up to sign."""
        return self.member.has_parity

    def displacement_kernel(
        self, d0: np.ndarray, d1: np.ndarray, d2: np.ndarray, r2: np.ndarray
    ) -> np.ndarray:
        """Kernel values at offsets ``u - xi`` of squared length *r2*."""
        return self.member((d0, d1, d2), r2)

    def face_channel(self, normal_axis: int) -> Any:
        """Face-moment helper for faces normal to *normal_axis*."""
        return family_spatial._CompiledFaceChannel(self.member, normal_axis)

    def volume_moments(
        self, xi: np.ndarray, faces: Any, face_values: Any, n: int
    ) -> np.ndarray:
        """Volume moments ``(n^3, T)`` from the faces."""
        rows = family_spatial.euler_rows(
            self.member, xi, np.stack(face_values).reshape(3, 2, n, n, -1))
        return np.moveaxis(rows.reshape(xi.shape[0], n**3), 0, 1)


@dataclass(frozen=True)
class PlanarFamilyChannel(_FamilyChannelBase):
    """2D :class:`Kernel` adapted as a 2D route-planner channel."""

    member: Kernel
    dim: int = 2
    scale: float = 1.0
    target_derivative: None = None

    @property
    def has_log_term(self) -> bool:
        """Whether length rescaling adds a logarithm term."""
        return self.member.log_part is not None

    @property
    def log_term_is_constant(self) -> bool:
        """Whether the log term is target-independent."""
        lp = self.member.log_part
        return lp is not None and lp.degree == 0 and lp.is_radial

    def kernel(self, d0: np.ndarray, d1: np.ndarray) -> np.ndarray:
        """Kernel values at 2D offsets ``u - xi``."""
        return self.member((d0, d1), d0 * d0 + d1 * d1)

    def edge_moments(
        self, height: np.ndarray, axial: np.ndarray, n: int, normal_axis: int
    ) -> np.ndarray:
        """Line moments ``(n, N)`` normal to *normal_axis*."""
        return family_planar.line_moments(
            self.member, normal_axis, height, axial, n)

    def volume_moments(
        self, xi: np.ndarray, faces: Sequence[PlanarFace],
        edge_values: Sequence[np.ndarray], n: int,
    ) -> np.ndarray:
        """Volume moments ``(n^2, T)`` from the edges."""
        edges = np.empty((2, 2, n, xi.shape[0]))
        for f, v in zip(faces, edge_values, strict=True):
            edges[f.normal_axis, int(f.side < 0)] = v
        return np.moveaxis(family_planar.euler_rows(
            self.member, xi, edges).reshape(xi.shape[0], n * n), 0, 1)

    def log_term(self, xi: np.ndarray, change_of_basis: np.ndarray) -> np.ndarray:
        """Cardinal moments ``(q, q, T)`` multiplying ``log(lam)``."""
        lp, n = self.member.log_part, change_of_basis.shape[0]
        if lp is None:
            return np.zeros((n, n, xi.shape[0]))
        nodes, w = weighted_legendre(n, n // 2 + 1 + lp.degree)
        return family_planar.polynomial_rows(lp, xi, nodes, change_of_basis @ w)


def family_channel(kernel: Kernel) -> Any:
    """Return the 2D or 3D family channel wrapping *kernel*."""
    return (PlanarFamilyChannel if kernel.dim == 2 else FamilyChannel)(kernel)


def family_rows(
    kernel: Kernel, targets: np.ndarray, q_order: int, *,
    config: IdentityBuildConfig | None = None,
) -> np.ndarray:
    """Cardinal source-mode integrals ``(T, q_order**d)`` on ``[-1, 1]^d``."""
    xi, dim = np.asarray(targets, dtype=np.float64), kernel.dim
    region, channel = AxisAlignedBox(2.0, dim=dim), family_channel(kernel)
    setup = _routes._make_route_setup_nd(
        dim, q_order, channel, region, FAMILY_CONFIG if config is None else config,
        np.polynomial.legendre.leggauss(q_order)[0])
    plan = _routes._plan_routes_nd(dim, xi, setup, None if dim == 2 else region)
    out = np.empty((xi.shape[0], q_order**dim))
    _eval_rows(xi, setup, plan, channel, region, out.__setitem__)
    return out


def build_family_table(
    kernel: Kernel, sumpy_kernel: Any, q_order: int, *,
    source_box_extent: float = 1.0, config: IdentityBuildConfig | None = None,
) -> tuple[Any, dict[str, float | int]]:
    """Return the near-field interaction table of *kernel* and return stats."""
    from volumential.tables.table import (
        EXTERNAL_TABLE_BUILD_METHOD,
        NearFieldInteractionTable,
    )

    table = NearFieldInteractionTable(
        quad_order=q_order, dim=kernel.dim, sumpy_kernel=sumpy_kernel,
        source_box_extent=source_box_extent, dtype=np.float64, progress_bar=False)
    filled = _fill_table(
        table, family_channel(kernel), AxisAlignedBox(source_box_extent, kernel.dim),
        FAMILY_CONFIG if config is None else config)
    table.build_method, table.is_built = EXTERNAL_TABLE_BUILD_METHOD, True
    return table, {**filled.stats, "table_scale": filled.setup.table_scale}
