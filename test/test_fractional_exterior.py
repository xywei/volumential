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


def test_list1_adds_expected_exterior_to_constant_density():
    """Isolate the exterior term with zero interior entries for a constant field."""
    from _opencl_test_utils import create_table_build_queue_or_skip
    from pyopencl.array import to_device, zeros
    from sumpy.kernel import LaplaceKernel

    from volumential.list1 import NearFieldFromCSR

    queue = create_table_build_queue_or_skip()
    evaluator = NearFieldFromCSR(
        LaplaceKernel(2),
        dict(n_tables=1, n_q_points=1, n_cases=1, n_table_entries=1),
        potential_kind=2)
    exterior = FractionalLaplacianExterior(0.5).on_box([[0.5, 0.5]], 1)

    def device(data, dtype=np.int32):
        return to_device(queue, np.array(data, dtype=dtype))

    zero = device([0])
    one = device([1])
    coefficient = 3.25
    result, _ = evaluator(
        queue, result=zeros(queue, 1, np.float64),
        box_centers=device([[0.5], [0.5]], np.float64), box_levels=device([0], np.uint8),
        box_source_counts_nonchild=one, box_target_counts_nonchild=one,
        box_source_starts=zero, box_target_starts=zero, case_indices=zero,
        encoding_base=np.int32(1), encoding_shift=np.int32(0), mode_nmlz_combined=device([[0.]], np.float64),
        exterior_mode_nmlz_combined=device([exterior], np.float64),
        mode_qpoint_map=device([[0]]), mode_case_map=device([[0]]),
        mode_case_scale=device([[1.]], np.float64), table_entry_ids=zero,
        table_entry_scales=device([1.], np.float64), root_extent=np.float64(1), table_root_extent=np.float64(1),
        table_starting_level=0, neighbor_source_boxes_starts=device([0, 1]),
        neighbor_source_boxes_lists=zero, mode_coefs=device([coefficient], np.float64),
        table_data_combined=device([[0.]], np.float64), target_boxes=zero,
        source_mode_ids=zero, target_point_ids=zero)
    # The normalized exterior integral at the square center, s=1/2, is 4 sqrt(2)/pi.
    assert result.get()[0] == pytest.approx(coefficient * 4*np.sqrt(2)/pi, rel=1e-12)
