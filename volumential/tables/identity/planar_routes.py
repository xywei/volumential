# SPDX-License-Identifier: MIT
"""2D route planning and row evaluation facade for the identity builder."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import numpy as np

from volumential.tables.identity import routes as _r
from volumential.tables.identity.log_channel import PlanarChannel
from volumential.tables.identity.region import SourceRegion
from volumential.tables.identity.routes import (
    _S0,
    _S1,
    _T,
    _V,
    IdentityBuildConfig,
    RoutePlan,
    RouteSetup,
    _rows_identity_2d as _rows_identity,
    _rows_strip_2d as _rows_strip,
    _rows_tensor_nd as _rows_tensor,
)


__all__ = [
    "evaluate_planar_rows", "make_planar_route_setup",
    "mode_integrals", "plan_planar_routes",
]


def mode_integrals(change_of_basis: np.ndarray) -> np.ndarray:
    """Integrals ``M[i0, i1]`` of the 2D cardinal modes over ``[-1, 1]^2``."""
    w = 2.0 * np.asarray(change_of_basis)[:, 0]
    return np.multiply.outer(w, w)


def make_planar_route_setup(
    q_order: int, channel: PlanarChannel, region: SourceRegion,
    config: IdentityBuildConfig, nodes: np.ndarray | None = None,
) -> RouteSetup:
    """Per-order setup of the 2D routes: change of basis, scale, threshold."""
    return _r._make_route_setup_nd(2, q_order, channel, region, config, nodes)


def plan_planar_routes(xi: np.ndarray, setup: RouteSetup) -> RoutePlan:
    """Choose a route for every 2D target of *xi* (shape ``(T, 2)``)."""
    return _r._plan_routes_nd(2, xi, setup, None)


def evaluate_planar_rows(
    xi: np.ndarray, setup: RouteSetup, plan: RoutePlan, channel: PlanarChannel,
    region: SourceRegion, on_rows: Callable[[np.ndarray, np.ndarray], None], *,
    identity_chunk: int = 1024,
) -> dict[str, Any]:
    """Evaluate every 2D row of *xi* by its planned route."""
    return _r._evaluate_rows_nd(
        2, xi, setup, plan, channel, region, on_rows, identity_chunk)


_ = (_V, _S0, _S1, _T, _rows_identity, _rows_strip, _rows_tensor)
