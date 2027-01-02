# SPDX-License-Identifier: MIT
"""Gaussian source fixtures for free-space volume-potential demos."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

import numpy as np
from scipy.special import erf


@dataclass(frozen=True)
class GaussianComponent:
    """One isotropic Gaussian component ``amplitude * exp(-alpha * |x-c|^2)``."""

    amplitude: float
    center: tuple[float, ...]
    alpha: float

    def __post_init__(self) -> None:
        ctr = tuple(float(v) for v in self.center)
        if not ctr or not np.all(np.isfinite(ctr)):
            raise ValueError("center must be non-empty with finite coordinates")
        amp, alp = float(self.amplitude), float(self.alpha)
        if not math.isfinite(amp) or not math.isfinite(alp) or alp <= 0:
            raise ValueError("amplitude must be finite and alpha finite positive")
        for k, v in (("amplitude", amp), ("center", ctr), ("alpha", alp)):
            object.__setattr__(self, k, v)

    @property
    def dim(self) -> int:
        """Spatial dimension of this component."""
        return len(self.center)

    def as_metadata(self) -> dict[str, Any]:
        """Return a JSON-friendly description of this component."""
        return {"amplitude": self.amplitude, "center": list(self.center),
                "alpha": self.alpha}

@dataclass(frozen=True)
class GaussianMixture:
    """A named collection of compatible :class:`GaussianComponent` objects."""

    name: str
    components: tuple[GaussianComponent, ...]

    def __post_init__(self) -> None:
        comps = tuple(self.components)
        if not comps or any(c.dim != comps[0].dim for c in comps):
            raise ValueError("components must be non-empty with matching dimensions")
        object.__setattr__(self, "components", comps)

    @property
    def dim(self) -> int:
        """Common spatial dimension of the mixture's components."""
        return self.components[0].dim

    def as_metadata(self) -> dict[str, Any]:
        """Return a JSON-friendly description of this mixture."""
        return {"name": self.name, "dim": self.dim,
                "components": [c.as_metadata() for c in self.components]}

def default_overlapping_gaussian_mixture(dim: int = 3) -> GaussianMixture:
    """Return a deterministic positive overlapping mixture for smoke demos."""
    if not 1 <= dim <= 3:
        raise ValueError("default mixture is available for dimensions 1, 2, or 3")
    return GaussianMixture(f"overlapping-gaussian-mixture-{dim}d", (
        GaussianComponent(1.0, (-0.10, 0.04, -0.05)[:dim], 75.0),
        GaussianComponent(0.70, (0.08, -0.07, 0.06)[:dim], 55.0),
    ))

def _as_points(points: np.ndarray, dim: int | None = None) -> np.ndarray:
    pts = np.asarray(points, dtype=np.float64)
    if pts.ndim != 2:
        raise ValueError("points must have shape (npoints, dim) or (dim, npoints)")
    ok = (lambda n: 1 <= n <= 3) if dim is None else (lambda n: n == dim)
    if ok(pts.shape[1]) or ok(pts.shape[0]):
        return np.ascontiguousarray(pts if ok(pts.shape[1]) else pts.T)
    raise ValueError(
        "could not infer point dimension" if dim is None
        else f"points do not match dimension {dim}"
    )

def _as_bbox(bbox: np.ndarray, dim: int | None = None) -> np.ndarray:
    box = np.asarray(bbox, dtype=np.float64)
    bad = box.ndim != 2 or box.shape[1] != 2 or (dim is not None and len(box) != dim)
    if bad:
        raise ValueError(f"bbox must have shape ({dim or 'dim'}, 2)")
    if not np.all(np.isfinite(box)) or np.any(box[:, 1] <= box[:, 0]):
        raise ValueError("bbox entries must be finite with upper > lower bounds")
    return np.ascontiguousarray(box)

def evaluate_gaussian_laplacian_power(
    mixture: GaussianMixture, points: np.ndarray, *, order: int
) -> np.ndarray:
    """Evaluate ``Delta**order`` (``order`` in ``0..3``) of a Gaussian mixture."""
    if not isinstance(order, int):
        raise TypeError("order must be an integer")
    if order < 0 or order > 3:
        raise ValueError(
            "order must be non-negative" if order < 0
            else "order must be 0, 1, 2, or 3"
        )
    pts = _as_points(points, mixture.dim)
    res = np.zeros(pts.shape[0], dtype=np.float64)
    for c in mixture.components:
        r2 = np.sum((pts - np.asarray(c.center, dtype=np.float64)) ** 2, axis=1)
        a, d, d2, d4 = c.alpha, c.dim, c.dim + 2.0, c.dim + 4.0
        if order == 0:
            poly: np.ndarray | float = 1.0
        elif order == 1:
            poly = (4 * a**2) * r2 - 2 * a * d
        elif order == 2:
            poly = (16 * a**4 * r2 - 16 * a**3 * d2) * r2 + 4 * a**2 * d * d2
        else:
            poly = (((64 * a**6 * r2 - 96 * a**5 * d4) * r2
                     + 48 * a**4 * d2 * d4) * r2 - 8 * a**3 * d * d2 * d4)
        res += c.amplitude * np.exp(-a * r2) * poly
    return res

def evaluate_gaussian_mixture(
    mixture: GaussianMixture, points: np.ndarray
) -> np.ndarray:
    """Evaluate the source density at ``points``."""
    return evaluate_gaussian_laplacian_power(mixture, points, order=0)

def dmk_gaussian_split_sigma(box_side_length: float, epsilon: float) -> float:
    """Return the DMK-style Gaussian split scale ``r_l / sqrt(log(1/epsilon))``."""
    side, eps = float(box_side_length), float(epsilon)
    if not math.isfinite(side) or side <= 0.0:
        raise ValueError("box_side_length must be finite and positive")
    if not math.isfinite(eps) or not (0.0 < eps < 1.0):
        raise ValueError("epsilon must be finite and between 0 and 1")
    return side / math.sqrt(math.log(1.0 / eps))

def gaussian_filter_mixture(
    mixture: GaussianMixture, sigma: float
) -> GaussianMixture:
    """Convolve ``mixture`` with a normalized isotropic Gaussian filter."""
    sig = float(sigma)
    if not math.isfinite(sig) or sig <= 0.0:
        raise ValueError("sigma must be finite and positive")
    def _conv(c: GaussianComponent) -> GaussianComponent:
        s = 1.0 + 2.0 * c.alpha * sig**2
        return GaussianComponent(c.amplitude * s ** (-c.dim / 2.0),
                                 c.center, c.alpha / s)
    return GaussianMixture(
        f"{mixture.name}-gaussian-filter-sigma-{sig:.6g}",
        tuple(_conv(c) for c in mixture.components),
    )

def laplace3d_gaussian_potential(
    mixture: GaussianMixture, points: np.ndarray, *, kernel_scale: float = 1.0
) -> np.ndarray:
    """Evaluate the full-space 3D Laplace potential of ``mixture``."""
    if mixture.dim != 3:
        raise ValueError("the analytic Laplace Gaussian reference is 3D-only")
    pts = _as_points(points, 3)
    res = np.zeros(pts.shape[0], dtype=np.float64)
    for c in mixture.components:
        r = np.linalg.norm(pts - np.asarray(c.center, dtype=np.float64), axis=1)
        sa, mass = math.sqrt(c.alpha), c.amplitude * (math.pi / c.alpha) ** 1.5
        sm = sa * r < 1.0e-8
        rs = np.where(sm, 1.0, r)
        res += np.where(
            sm,
            (2.0 * math.pi * c.amplitude / c.alpha) * (1.0 - c.alpha * r**2 / 3.0),
            mass * erf(sa * rs) / rs,
        )
    return float(kernel_scale) * res

def gaussian_mixture_tail_report(
    mixture: GaussianMixture, bbox: np.ndarray
) -> dict[str, Any]:
    """Report signed and absolute Gaussian mass omitted outside ``bbox``."""
    box, reports = _as_bbox(bbox, mixture.dim), []
    tot_s = tot_a = in_s = in_a = 0.0
    for c in mixture.components:
        sa, fsh = math.sqrt(c.alpha), (math.pi / c.alpha) ** (c.dim / 2.0)
        fac = math.sqrt(math.pi) / (2.0 * sa)
        bsh = math.prod(
            fac * (math.erf(sa * (box[a, 1] - ct)) - math.erf(sa * (box[a, 0] - ct)))
            for a, ct in enumerate(c.center)
        )
        fs, bs = c.amplitude * fsh, c.amplitude * bsh
        fa, ba = abs(c.amplitude) * fsh, abs(c.amplitude) * bsh
        oa = max(fa - ba, 0.0)
        tot_s, tot_a, in_s, in_a = tot_s + fs, tot_a + fa, in_s + bs, in_a + ba
        reports.append({
            **c.as_metadata(), "full_signed_mass": fs, "in_box_signed_mass": bs,
            "omitted_signed_mass": fs - bs, "full_abs_mass": fa,
            "in_box_abs_mass": ba, "omitted_abs_mass": oa,
            "omitted_abs_fraction": oa / fa if fa else 0.0,
        })
    oa = max(tot_a - in_a, 0.0)
    return {
        "mixture": mixture.as_metadata(), "bbox": box.tolist(),
        "total_signed_mass": tot_s, "in_box_signed_mass": in_s,
        "omitted_signed_mass": tot_s - in_s, "total_abs_component_mass": tot_a,
        "in_box_abs_component_mass": in_a, "omitted_abs_component_mass": oa,
        "omitted_abs_fraction": oa / tot_a if tot_a else 0.0,
        "components": reports,
    }
