# SPDX-License-Identifier: MIT
"""Data models and point-validation helpers for singular volume lifting."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

import numpy as np


@dataclass(frozen=True)
class BoxField:
    """Smooth volume-box component :math:`u_{\\mathrm{box}}` of a composite field."""

    ndim: int
    eval_fn: Callable[[np.ndarray], np.ndarray]
    n_boxes: int = 0
    order: int = 0
    description: str = ""
    metadata: dict[str, Any] = field(default_factory=dict)

    def evaluate(self, targets: np.ndarray) -> np.ndarray:
        """Evaluate the smooth volume component at *targets*."""
        return np.asarray(self.eval_fn(_as_points(targets, self.ndim)))


@dataclass(frozen=True)
class SingularField:
    """Singular lifted or collapsed component :math:`u_{\\mathrm{sing}}`."""

    ndim: int
    kind: str
    eval_fn: Callable[[np.ndarray], np.ndarray]
    n_boundary_nodes: int = 0
    description: str = ""
    metadata: dict[str, Any] = field(default_factory=dict)

    def evaluate(self, targets: np.ndarray) -> np.ndarray:
        """Evaluate the singular component at *targets*."""
        return np.asarray(self.eval_fn(_as_points(targets, self.ndim)))


@dataclass(frozen=True)
class CompositeField:
    """Direct-sum field :math:`u = u_{\\mathrm{box}} \\oplus u_{\\mathrm{sing}}`."""

    box_field: BoxField | Callable[[np.ndarray], np.ndarray] | np.ndarray | None
    singular_field: (
        SingularField | Callable[[np.ndarray], np.ndarray] | np.ndarray | None
    )

    @staticmethod
    def _eval_part(
        part: BoxField
        | SingularField
        | Callable[[np.ndarray], np.ndarray]
        | np.ndarray
        | None,
        targets: np.ndarray,
    ) -> np.ndarray | None:
        """Evaluate one component of a composite field."""
        if part is None:
            return None
        if isinstance(part, (BoxField, SingularField)):
            return part.evaluate(targets)
        return np.asarray(part(targets) if callable(part) else part)

    def evaluate_components(
        self, targets: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray]:
        """Evaluate ``(u_box, u_sing)`` separately at *targets*."""
        pts = np.asarray(targets, dtype=np.float64)
        n_tgt = pts.shape[0] if pts.ndim >= 2 else 1
        u_box, u_sing = (
            self._eval_part(self.box_field, pts),
            self._eval_part(self.singular_field, pts),
        )
        if u_box is None and u_sing is None:
            z = np.zeros(n_tgt, dtype=np.float64)
            return z, z.copy()
        if u_box is None:
            assert u_sing is not None
            return np.zeros_like(u_sing), u_sing
        if u_sing is None:
            return u_box, np.zeros_like(u_box)
        return u_box, u_sing

    def evaluate(self, targets: np.ndarray) -> np.ndarray:
        """Evaluate :math:`u_{\\mathrm{box}} + u_{\\mathrm{sing}}` at *targets*."""
        u_box, u_sing = self.evaluate_components(targets)
        return u_box + u_sing

    def summary(self) -> dict[str, Any]:
        """Return a structured summary of box and singular field metadata."""
        is_bf = isinstance(self.box_field, BoxField)
        is_sf = isinstance(self.singular_field, SingularField)
        return {
            "has_box_field": self.box_field is not None,
            "has_singular_field": self.singular_field is not None,
            "n_boxes": self.box_field.n_boxes if is_bf else 0,
            "box_order": self.box_field.order if is_bf else 0,
            "n_boundary_nodes": self.singular_field.n_boundary_nodes if is_sf else 0,
            "singular_kind": self.singular_field.kind if is_sf else None,
            "zero_volume_grading": True,
        }


@dataclass(frozen=True)
class BoundaryMesh2D:
    """Quadrature discretization of a 2D closed curve :math:`\\partial\\Omega`."""

    points: np.ndarray
    normals: np.ndarray
    weights: np.ndarray
    curvatures: np.ndarray | None = None


@dataclass(frozen=True)
class BoundaryMesh3D:
    """Quadrature discretization of a 3D closed surface :math:`\\partial\\Omega`."""

    points: np.ndarray
    normals: np.ndarray
    weights: np.ndarray
    mean_curvature: np.ndarray | None = None
    gauss_curvature: np.ndarray | None = None


def _as_points(arr: np.ndarray, ndim: int) -> np.ndarray:
    """Normalize point coordinates to a float64 array of shape ``(n, ndim)``."""
    pts = np.asarray(arr, dtype=np.float64)
    if pts.ndim == 1:
        if pts.shape[0] != ndim:
            raise ValueError(
                f"Expected point with {ndim} coordinates, got shape {pts.shape}."
            )
        return pts.reshape(1, ndim)
    if pts.ndim != 2 or pts.shape[1] != ndim:
        raise ValueError(
            f"Expected points of shape (n, {ndim}), got shape {pts.shape}."
        )
    return pts


def _safe_log_s(s: np.ndarray) -> np.ndarray:
    """Compute ``log(s)`` safely with 0 where ``s == 0``."""
    out = np.zeros_like(s, dtype=np.float64)
    mask = s > 0.0
    out[mask] = np.log(s[mask])
    return out
