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
        assert baseline["cells"] == extent["cells"] > 0
        assert extent["list3_close"] > 0 and extent["list4_close"] > 0
        assert extent["relative_l2_direct"] < baseline["relative_l2_direct"]
        assert extent["relative_l2_cell"] < 0.05
    assert series[1][1]["cells"] > series[0][1]["cells"]


def test_device_payload_tracks_changed_fractional_exterior():
    from collections import OrderedDict
    from _opencl_test_utils import create_table_build_queue_or_skip
    from volumential.wranglers.nearfield_cache import NearFieldPayloadCacheMixin

    queue = create_table_build_queue_or_skip()
    table = fractional_cell_constant_table(2, .5, 1.)
    cache = NearFieldPayloadCacheMixin()
    cache.potential_kind = 2
    cache._nearfield_device_payload_cache = OrderedDict()
    cache._nearfield_device_payload_cache_max = 3
    args = ("unchanged table entries", queue, table, [table], np.dtype(np.float64))
    original = cache._get_cached_nearfield_payload(*args)
    old_values = original["exterior_mode_nmlz_dev"].get(queue)
    assert cache._get_cached_nearfield_payload(*args) is original
    table.kernel_exterior_normalizers *= 2
    updated = cache._get_cached_nearfield_payload(*args)
    np.testing.assert_allclose(updated["exterior_mode_nmlz_dev"].get(queue), 2*old_values)
    table.kernel_exterior_normalizers[:] = np.nan
    with pytest.raises(ValueError, match="positive exterior normalizer"):
        cache._get_cached_nearfield_payload(*args)


@pytest.mark.parametrize("point_sum", [True, False])
def test_fractional_evaluation_rejects_missing_diagonal_or_target_density(point_sum):
    from types import SimpleNamespace
    from volumential.expansion_wrangler_interface import ExpansionWranglerInterface
    from volumential.volume_fmm import drive_volume_fmm

    class Wrangler(ExpansionWranglerInterface):
        dtype = np.float64
        potential_kind = 2

    tree = SimpleNamespace(nsources=1, ntargets=2, sources_are_targets=False)
    message = "omits the fractional self" if point_sum else "target density on source nodes"
    with pytest.raises(ValueError, match=message):
        drive_volume_fmm(SimpleNamespace(tree=tree), Wrangler(), np.ones(1), np.ones(1),
                         direct_evaluation=point_sum, auto_interpolate_targets=False)


def test_close_quadrature_refinement_study(record_property):
    """Compare fixed-traversal rules on all targets, keeping absolute FMM error fixed."""
    import json
    import runpy
    from pathlib import Path
    from _opencl_test_utils import create_table_build_queue_or_skip

    queue = create_table_build_queue_or_skip()
    study = runpy.run_path(str(Path(__file__).resolve().parents[1] / "scripts"
                               / "fractional_extent_refinement.py"))
    series = [study["run_level"](queue, level, close_orders=(1, 2, 4, 8))
              for level in (2, 3, 4)]
    record_property("fractional_close_quadrature", json.dumps(series))
    for baseline, *fixed in series:
        np.testing.assert_allclose([r["absolute_l2_expansion"] for r in fixed],
                                   fixed[0]["absolute_l2_expansion"], rtol=1e-10, atol=1e-13)
        assert all(np.isfinite(r["relative_l2_cell"]) for r in [baseline, *fixed])
        assert all(r["list3_close"] and r["list4_close"] for r in fixed)


def test_close_quadrature_changes_only_listed_source_target_pairs():
    import runpy
    from pathlib import Path
    from scipy.integrate import dblquad

    study = runpy.run_path(str(Path(__file__).resolve().parents[1] / "scripts"
                               / "fractional_extent_refinement.py"))
    centers = np.array([[0.2, -0.1], [1.1, 0.65], [-0.65, 0.8]])
    areas = np.array([0.25, 0.4**2, 0.3**2])
    density = np.array([1.7, -0.8, 0.4])
    pairs = np.array([[0, 0, 1], [2, 1, 0]])
    expected = np.zeros(3)
    for target, source in pairs.T:
        dx, dy = centers[target] - centers[source]
        h = np.sqrt(areas[source])/2
        def integrand(y, x):
            return ((dx-x)**2 + (dy-y)**2)**(-1.5)
        exact = dblquad(integrand, -h, h, -h, h)[0]
        midpoint = areas[source]*(dx*dx+dy*dy)**(-1.5)
        expected[target] -= density[source]*(exact-midpoint)/(2*np.pi)
    actual = study["_close_correction"](centers, areas, density, pairs, 8)
    np.testing.assert_allclose(actual, expected, atol=2e-14)
