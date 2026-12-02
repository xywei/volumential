from itertools import product
from math import pi

import numpy as np
import pytest

from volumential.fractional import fractional_cell_constant_table


@pytest.mark.parametrize("dim", [1, 2, 3])
def test_cell_constant_self_and_far_entries(dim):
    """Check cell cancellation and scaling against independent 1D face flux."""
    h = 0.7
    table = fractional_cell_constant_table(dim, 0.5, h)
    self_case = table.case_indices[table.case_encode([0]*dim)]
    assert table.get_entry_data(self_case) == 0
    assert table.kernel_exterior_normalizers[0] > 0
    # The kernel is negative in disjoint cells and homogeneous of degree -1
    # after integration; check every tabulated displacement.
    unit = fractional_cell_constant_table(dim, 0.5, 1., integration_order=32)
    np.testing.assert_allclose(table.data*h, unit.data, rtol=1e-10, atol=1e-13)
    assert np.all(np.delete(table.data, self_case) < 0)
    if dim == 1:
        vector = [4]
        case = table.case_indices[table.case_encode(vector)]
        target = table.find_target_point(0, case)[0]
        exact = (1/target - 1/(target-h))/pi
        assert table.get_entry_data(case) == pytest.approx(exact, rel=1e-12)
    elif dim == 2:
        for vector in product((-4, 4), repeat=2):
            case = table.case_indices[table.case_encode(vector)]
            target = table.find_target_point(0, case)
            signed_flux = 0.
            for axis in (0, 1):
                a, b = -target[1-axis], h-target[1-axis]
                for t in (target[axis], h-target[axis]):
                    signed_flux += (b/np.hypot(t, b)-a/np.hypot(t, a))/t
            assert table.get_entry_data(case) == pytest.approx(signed_flux/(2*pi), rel=1e-12)


def test_fractional_fmm_graded_refinement(record_property):
    """Keep point-expansion error separate from midpoint cell quadrature error."""
    import json
    import runpy
    from pathlib import Path
    from _opencl_test_utils import create_table_build_queue_or_skip

    queue = create_table_build_queue_or_skip()
    benchmark = runpy.run_path(str(Path(__file__).resolve().parents[1] / "scripts"
                                   / "fractional_extent_refinement.py"))
    series = [benchmark["run_level"](queue, level) for level in (2, 3)]
    record_property("fractional_extent_series", json.dumps(series))
    for baseline, extent in series:
        assert baseline["probes"] == extent["probes"] > 0
        assert extent["list3_close"] > 0 and extent["list4_close"] > 0
        assert extent["relative_l2_direct"] < baseline["relative_l2_direct"]
        assert extent["relative_l2_cell"] < 0.05
    assert series[1][1]["cells"] > series[0][1]["cells"]
