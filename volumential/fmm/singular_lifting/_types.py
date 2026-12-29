# SPDX-License-Identifier: MIT
"""Data models and point-validation helpers for singular volume lifting."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

import numpy as np


# ---------------------------------------------------------------------------
# CompositeField data model: u = u_box (+) u_sing
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class BoxField:
    """Smooth volume-box component :math:`u_{\\mathrm{box}}` of a composite field.

    Parameters
    ----------
    ndim : int
        Spatial dimension (2 or 3).
    eval_fn : collections.abc.Callable
        Function mapping an array of targets with shape ``(n_targets, ndim)``
        to an array of field values with shape ``(n_targets,)``.
    n_boxes : int
        Number of uniform (ungraded) volume boxes.
    order : int
        Tensor-product polynomial order per box.
    description : str
        Human-readable summary of the volume component.
    metadata : dict
        Extra diagnostics (such as box mesh spacing or remainder norms).
    """

    ndim: int
    eval_fn: Callable[[np.ndarray], np.ndarray]
    n_boxes: int = 0
    order: int = 0
    description: str = ""
    metadata: dict[str, Any] = field(default_factory=dict)

    def evaluate(self, targets: np.ndarray) -> np.ndarray:
        """Evaluate the smooth volume component at *targets*."""
        pts = _as_points(targets, self.ndim)
        return np.asarray(self.eval_fn(pts))


@dataclass(frozen=True)
class SingularField:
    """Singular lifted or collapsed component :math:`u_{\\mathrm{sing}}`.

    Parameters
    ----------
    ndim : int
        Spatial dimension (2 or 3).
    kind : str
        Mechanism identifier (e.g. ``"iterated_green_lift"``,
        ``"variable_coeff_peel"``, ``"normal_collar_collapse"``).
    eval_fn : collections.abc.Callable
        Function mapping an array of targets with shape ``(n_targets, ndim)``
        to an array of field values with shape ``(n_targets,)``.
    n_boundary_nodes : int
        Number of boundary quadrature nodes used by the singular lift.
    description : str
        Human-readable summary of the singular representation.
    metadata : dict
        Extra diagnostics (peel order, cusp exponent, etc.).
    """

    ndim: int
    kind: str
    eval_fn: Callable[[np.ndarray], np.ndarray]
    n_boundary_nodes: int = 0
    description: str = ""
    metadata: dict[str, Any] = field(default_factory=dict)

    def evaluate(self, targets: np.ndarray) -> np.ndarray:
        """Evaluate the singular component at *targets*."""
        pts = _as_points(targets, self.ndim)
        return np.asarray(self.eval_fn(pts))


@dataclass(frozen=True)
class CompositeField:
    """Direct-sum field :math:`u = u_{\\mathrm{box}} \\oplus u_{\\mathrm{sing}}`.

    Combines an ungraded smooth volume representation :attr:`box_field` with
    a boundary-lifted or scale-collapsed singular representation
    :attr:`singular_field`. Either component may be ``None`` (for example,
    pure harmonic lifting has ``box_field=None``) or may also be provided as a
    plain array or callable for lightweight prototyping.

    Parameters
    ----------
    box_field : BoxField or numpy.ndarray or None
        Smooth volume component :math:`u_{\\mathrm{box}}` (may also be a
        callable).
    singular_field : SingularField or numpy.ndarray or None
        Singular component :math:`u_{\\mathrm{sing}}` (may also be a
        callable).
    """

    box_field: BoxField | Callable[[np.ndarray], np.ndarray] | np.ndarray | None
    singular_field: (
        SingularField | Callable[[np.ndarray], np.ndarray] | np.ndarray | None
    )

    def _eval_part(
        self,
        part: BoxField | SingularField | Callable[[np.ndarray], np.ndarray]
        | np.ndarray | None,
        targets: np.ndarray,
    ) -> np.ndarray | None:
        if part is None:
            return None
        if isinstance(part, (BoxField, SingularField)):
            return part.evaluate(targets)
        if callable(part):
            return np.asarray(part(targets))
        return np.asarray(part)

    def evaluate_components(
        self, targets: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray]:
        """Evaluate ``(u_box, u_sing)`` separately at *targets*."""
        pts = np.asarray(targets, dtype=np.float64)
        n_tgt = pts.shape[0] if pts.ndim >= 2 else 1
        u_box = self._eval_part(self.box_field, pts)
        u_sing = self._eval_part(self.singular_field, pts)
        if u_box is None and u_sing is None:
            zeros = np.zeros(n_tgt, dtype=np.float64)
            return zeros, zeros.copy()
        if u_box is None:
            assert u_sing is not None
            u_box = np.zeros_like(u_sing)
        if u_sing is None:
            u_sing = np.zeros_like(u_box)
        return u_box, u_sing

    def evaluate(self, targets: np.ndarray) -> np.ndarray:
        """Evaluate :math:`u_{\\mathrm{box}} + u_{\\mathrm{sing}}` at *targets*."""
        u_box, u_sing = self.evaluate_components(targets)
        return u_box + u_sing

    def summary(self) -> dict[str, Any]:
        """Return a structured summary of box and singular field metadata."""
        return {
            "has_box_field": self.box_field is not None,
            "has_singular_field": self.singular_field is not None,
            "n_boxes": (
                self.box_field.n_boxes
                if isinstance(self.box_field, BoxField)
                else 0
            ),
            "box_order": (
                self.box_field.order
                if isinstance(self.box_field, BoxField)
                else 0
            ),
            "n_boundary_nodes": (
                self.singular_field.n_boundary_nodes
                if isinstance(self.singular_field, SingularField)
                else 0
            ),
            "singular_kind": (
                self.singular_field.kind
                if isinstance(self.singular_field, SingularField)
                else None
            ),
            "zero_volume_grading": True,
        }


@dataclass(frozen=True)
class BoundaryMesh2D:
    """Quadrature discretization of a 2D closed curve :math:`\\partial\\Omega`.

    Parameters
    ----------
    points : numpy.ndarray
        Boundary quadrature nodes of shape ``(n_nodes, 2)``.
    normals : numpy.ndarray
        Outward unit normal vectors of shape ``(n_nodes, 2)``.
    weights : numpy.ndarray
        Arc-length quadrature weights of shape ``(n_nodes,)``.
    curvatures : numpy.ndarray or None
        Signed inward curvature :math:`\\kappa` (``1 / R`` for a disk of
        radius ``R``) of shape ``(n_nodes,)``, used for normal-collar Jacobian
        factors :math:`J(d) = 1 - \\kappa d`.
    """

    points: np.ndarray
    normals: np.ndarray
    weights: np.ndarray
    curvatures: np.ndarray | None = None


@dataclass(frozen=True)
class BoundaryMesh3D:
    """Quadrature discretization of a 3D closed surface :math:`\\partial\\Omega`.

    Parameters
    ----------
    points : numpy.ndarray
        Boundary quadrature nodes of shape ``(n_nodes, 3)``.
    normals : numpy.ndarray
        Outward unit normal vectors of shape ``(n_nodes, 3)``.
    weights : numpy.ndarray
        Surface-area quadrature weights of shape ``(n_nodes,)``.
    mean_curvature : numpy.ndarray or None
        Mean curvature :math:`H_{\\mathrm{mean}} = (\\kappa_1 + \\kappa_2)/2`
        (``1 / R`` for a sphere of radius ``R``) of shape ``(n_nodes,)``.
    gauss_curvature : numpy.ndarray or None
        Gaussian curvature :math:`K_{\\mathrm{gauss}} = \\kappa_1 \\kappa_2`
        (``1 / R**2`` for a sphere of radius ``R``) of shape ``(n_nodes,)``.
    """

    points: np.ndarray
    normals: np.ndarray
    weights: np.ndarray
    mean_curvature: np.ndarray | None = None
    gauss_curvature: np.ndarray | None = None


# ---------------------------------------------------------------------------
# Internal geometry & validation helpers
# ---------------------------------------------------------------------------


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
