"""Exterior mass for the integral fractional Laplacian on a box."""

from dataclasses import dataclass
from itertools import product
from math import atan2, cos, expm1, gamma, isfinite, log1p, pi

import numpy as np
from scipy.integrate import quad
from sumpy.kernel import ExpressionKernel


class _FractionalOffDiagonalKernel(ExpressionKernel):
    @property
    def is_complex_valued(self):
        return False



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


def fractional_cell_constant_table(dim, s, source_box_extent, *, integration_order=24):
    """Build the integral fractional-Laplacian table for cell-center constants.

    In the target cell the integrand u(x)-u(y) is identically zero.
    For each other source cell integrate the negative off-diagonal kernel;
    the positive term proportional to u(x) comes from its target-cell exterior.
    """
    from pymbolic.primitives import make_sym_vector
    from volumential.nearfield_potential_table import NearFieldInteractionTable
    from volumential.table_manager import EXTERNAL_TABLE_BUILD_METHOD

    config = FractionalLaplacianExterior(s)
    if dim not in (1, 2, 3):
        raise ValueError("fractional cell tables require dimension 1, 2, or 3")
    if not np.isfinite(source_box_extent) or source_box_extent <= 0:
        raise ValueError("source box extent must be positive and finite")
    if not isinstance(integration_order, int) or integration_order < 2:
        raise ValueError("integration_order must be an integer of at least 2")
    constant = 4**s * s * gamma(dim/2+s) / (pi**(dim/2)*gamma(1-s))
    d = make_sym_vector("d", dim)
    power = -(dim+2*s)/2
    kernel = _FractionalOffDiagonalKernel(dim, sum(x*x for x in d)**power, -constant)
    center = np.full((1, dim), source_box_extent/2.)
    table = NearFieldInteractionTable(
        1, dim=dim, sumpy_kernel=kernel, source_box_extent=source_box_extent,
        precomputed_q_points=center, progress_bar=False)
    nodes, weights = np.polynomial.legendre.leggauss(integration_order)
    coords = np.stack(np.meshgrid(*[(nodes+1)/2]*dim, indexing="ij"), axis=-1).reshape(-1, dim)
    quad_weights = np.prod(np.meshgrid(*[weights/2]*dim, indexing="ij"), axis=0).ravel()
    data = np.zeros(table.n_cases)
    for case, vec in enumerate(table.interaction_case_vecs):
        if any(vec):
            target = .5 + np.asarray(vec)/4.
            distance2 = np.sum((target - coords)**2, axis=1)
            data[case] = -constant * source_box_extent**(-2*s) * (quad_weights @ distance2**power)
    table.data = data
    table.mode_normalizers[:] = source_box_extent**dim
    table.build_kernel_exterior_normalizer_table(config=config)
    table.build_method = EXTERNAL_TABLE_BUILD_METHOD
    table.is_built = True
    return table
