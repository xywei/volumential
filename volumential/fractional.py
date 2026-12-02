"""Exterior mass for the integral fractional Laplacian on a box."""

from dataclasses import dataclass
from itertools import product
from math import atan2, cos, expm1, gamma, isfinite, log1p, pi

import numpy as np
from scipy.integrate import quad


@dataclass(frozen=True)
class FractionalLaplacianExterior:
    r"""Exterior part of the standard operator with Fourier symbol `|xi|^(2s)`.

    For each target inside the box, compute the integral of
    `C(d,s) |x-y|^(-d-2s)` over its complement. This is the multiplier of
    the target value in the zero-extension correction.
    """

    s: float

    def __post_init__(self):
        if not isfinite(self.s) or not 0 < self.s < 1:
            raise ValueError("fractional order s must lie strictly between 0 and 1")

    def on_box(self, targets, extent):
        """Return one positive exterior multiplier for each row of *targets*."""
        targets = np.asarray(targets, dtype=np.float64)
        if targets.ndim != 2 or targets.shape[1] not in (1, 2, 3):
            raise ValueError("targets must have shape (n, d) with d = 1, 2 or 3")
        if not isfinite(extent) or extent <= 0:
            raise ValueError("the box extent must be positive and finite")
        if not np.all((targets > 0) & (targets < extent)):
            raise ValueError("all targets must be strictly inside the source box")

        dim = targets.shape[1]
        s = self.s
        constant = 4**s * gamma(dim / 2 + s) / (2 * pi**(dim / 2) * gamma(1-s))
        result = []
        for point in targets:
            # Divergence theorem with F(r) = r / |r|^(d+2s). On a face
            # r.n = h, the perpendicular target-to-face distance.
            total = 0.
            for axis in range(dim):
                sides = [(v, extent-v) for i, v in enumerate(point) if i != axis]
                for h in (point[axis], extent-point[axis]):
                    if dim == 1:
                        total += h**(-2*s)
                    elif dim == 2:
                        for side in sides[0]:
                            total += h**(-2*s) * quad(
                                lambda theta: cos(theta)**(2*s),
                                0, atan2(side, h), epsabs=1e-13, epsrel=1e-12,
                            )[0]
                    else:
                        # Split each quadrant of the rectangular face at
                        # its corner ray. The radial integral is analytic.
                        for a, b in product(*sides):
                            for width, length in ((a, b), (b, a)):
                                def radial(theta, width=width, height=h):
                                    ratio = width / (height * cos(theta))
                                    return -expm1(-(s+0.5) * log1p(ratio**2))

                                total += h**(-2*s)/(1+2*s) * quad(
                                    radial, 0, atan2(length, width),
                                    epsabs=1e-13, epsrel=1e-12,
                                )[0]
            result.append(constant * total)
        return np.asarray(result)
