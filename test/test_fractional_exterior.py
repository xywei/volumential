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


def test_invalid_order_and_boundary_point():
    for s in (0., 1., np.nan):
        with pytest.raises(ValueError, match="fractional order"):
            FractionalLaplacianExterior(s)

    with pytest.raises(ValueError, match="strictly inside"):
        FractionalLaplacianExterior(.5).on_box([[0., .4]], 1.)


def test_list1_adds_expected_exterior_to_constant_density():
    """Isolate the exterior term with zero interior entries for a constant field."""
    from types import SimpleNamespace

    from _opencl_test_utils import create_table_build_queue_or_skip
    from pyopencl.array import to_device, zeros

    from volumential.wranglers.list1_gemm import (
        GroupedOrbitMatrices,
        build_list1_loopy_plan,
        execute_list1_loopy,
        upload_grouped_orbit_matrices,
    )

    queue = create_table_build_queue_or_skip()
    exterior = FractionalLaplacianExterior(0.5).on_box([[0.5, 0.5]], 1)
    orbit_data = GroupedOrbitMatrices(
        canonical_matrices=np.zeros((1, 1, 1, 1), dtype=np.float64),
        case_to_orbit=np.zeros(1, dtype=np.int32),
        case_fwd_perm=np.zeros((1, 1), dtype=np.int32),
        case_inv_perm=np.zeros((1, 1), dtype=np.int32),
        case_sign=np.ones(1, dtype=np.int8),
        mode_nmlz=np.zeros((1, 1), dtype=np.float64),
        exterior_mode_nmlz=np.array([exterior], dtype=np.float64),
        case_indices=np.zeros(1, dtype=np.int32),
        encoding_base=1,
        encoding_shift=0,
        n_q_points=1,
        n_tables=1,
        dim=2,
    )
    orbit_dev = upload_grouped_orbit_matrices(queue, orbit_data)
    plan = build_list1_loopy_plan(
        queue=queue,
        orbit_data=orbit_data,
        box_centers=np.array([[0.5], [0.5]], dtype=np.float64),
        box_levels=np.array([0], dtype=np.int32),
        box_target_starts=np.array([0], dtype=np.int32),
        box_target_counts=np.array([1], dtype=np.int32),
        particle_local_ids=np.array([0], dtype=np.int32),
        target_boxes=np.array([0], dtype=np.int32),
        neighbor_source_boxes_starts=np.array([0, 1], dtype=np.int32),
        neighbor_source_boxes_lists=np.array([0], dtype=np.int32),
        root_extent=1.0,
        table_root_extent=1.0,
        table_starting_level=0,
        case_encoding_bias=1.0e-10,
        scaling_power=0,
        has_log_disp=False,
        per_level_tables=False,
        potential_kind=2,
    )
    assert plan is not None
    coefficient = 3.25
    result, evt = execute_list1_loopy(
        wrangler=SimpleNamespace(queue=queue),
        queue=queue,
        orbit_data=orbit_data,
        orbit_dev=orbit_dev,
        plan=plan,
        mode_coefs=to_device(queue, np.array([coefficient], dtype=np.float64)),
        out_pot=zeros(queue, 1, np.float64),
    )
    evt.wait()
    # The normalized exterior integral at the square center, s=1/2, is 4 sqrt(2)/pi.
    assert result.get(queue)[0] == pytest.approx(coefficient * 4 * np.sqrt(2) / pi, rel=1e-12)
