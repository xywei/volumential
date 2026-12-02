from itertools import product
from math import gamma, pi

import numpy as np
import pytest

from volumential.fractional import FractionalLaplacianExterior
from volumential.nearfield_potential_table import NearFieldInteractionTable


@pytest.mark.parametrize("dim", [1, 2, 3])
@pytest.mark.parametrize("s", [0.25, 0.5, 0.85])
def test_exterior_against_face_quadrature(dim, s):
    """Independently integrate the flux in Cartesian coordinates on each face."""
    x = np.array([0.31, 0.44, 0.58][:dim])
    nodes, weights = np.polynomial.legendre.leggauss(32)
    expected = 0.
    for axis in range(dim):
        for side in (0., 1.):
            height = abs(x[axis]-side)
            for indices in product(range(len(nodes)), repeat=dim-1):
                face_point = np.insert((nodes[list(indices)] + 1) / 2, axis, side)
                weight = np.prod(weights[list(indices)] / 2)
                expected += weight * height / np.linalg.norm(face_point-x)**(dim+2*s)
    expected *= 4**s * gamma(s+dim/2) / (2*pi**(dim/2)*gamma(1-s))

    table = NearFieldInteractionTable(1, dim=dim, precomputed_q_points=x[None, :])
    config = FractionalLaplacianExterior(s)
    table.build_kernel_exterior_normalizer_table(config=config)
    assert table.kernel_exterior_normalizers[0] == pytest.approx(expected, rel=1e-11)
    assert config.on_box([3*x], 3)[0] == pytest.approx(expected*3**(-2*s), rel=1e-11)


def test_legacy_inverse_request_and_invalid_order():
    with pytest.raises(ValueError, match="inverse_droste"):
        NearFieldInteractionTable(1, inverse_droste=True)
    for s in (0., 1., np.nan):
        with pytest.raises(ValueError, match="fractional order"):
            FractionalLaplacianExterior(s)

    with pytest.raises(ValueError, match="strictly inside"):
        FractionalLaplacianExterior(.5).on_box([[0., .4]], 1.)
