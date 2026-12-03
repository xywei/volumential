import numpy as np
import pytest
from sumpy.kernel import AxisTargetDerivative, LaplaceKernel

from volumential.mixed_laplace import mixed_laplace_table
from volumential.nearfield_potential_table import DuffyBuildConfig
from volumential.table_manager import NearFieldInteractionTableManager


def gradient(manager, queue, q, axis):
    first = AxisTargetDerivative(axis, LaplaceKernel(2))
    return manager.get_table(2, repr(first), q, sumpy_knl=first, queue=queue,
                             build_config=DuffyBuildConfig(regular_quad_order=24, radial_quad_order=49))[0]


@pytest.mark.parametrize("q", [1, 2])
def test_contact_trace_and_reciprocity(tmp_path, q):
    from _opencl_test_utils import create_table_build_queue_or_skip
    queue = create_table_build_queue_or_skip()
    with NearFieldInteractionTableManager(str(tmp_path/"tables.sqlite"), 1) as manager:
        first = [gradient(manager, queue, q, axis) for axis in range(2)]
        tables = [[mixed_laplace_table(f, j) for j in range(2)] for f in first]
        full = np.array([[table.reconstruct_full_table_from_symmetry() for table in row]
                         for row in tables]).reshape(2, 2, -1, q*q, q*q)
        center = first[0].case_indices[first[0].case_encode([0, 0])]
        expected = np.zeros_like(full[0, 0])
        expected[center] = np.eye(q*q)
        np.testing.assert_allclose(full[0, 0]+full[1, 1], expected, atol=2.e-9)
        np.testing.assert_allclose(full[0, 1], full[1, 0], atol=2.e-9)
        if q == 1:
            np.testing.assert_allclose(full[:, :, center, 0, 0], .5*np.eye(2), atol=2e-12)
        v = np.array([.6, -.8])
        mixed = mixed_laplace_table(first[0], source_direction=v)
        np.testing.assert_allclose(mixed.reconstruct_full_table_from_symmetry(),
                                   (v[0]*full[0,0]+v[1]*full[0,1]).ravel(), atol=2e-12)
        manager.register_external_table(2, repr(mixed.integral_knl), q, mixed,
                                        sumpy_knl=mixed.integral_knl,
                                        symmetry_source_direction=v)
        cached, rebuilt = manager.get_table(2, repr(mixed.integral_knl), q,
                                             sumpy_knl=mixed.integral_knl,
                                             symmetry_source_direction=v)
        assert not rebuilt
        np.testing.assert_allclose(cached.data, mixed.data)


@pytest.mark.parametrize("backend", ["fmmlib", "sumpy"])
def test_mixed_overlapping_volume_refinement(record_property, backend):
    import json
    import runpy
    from pathlib import Path
    from _opencl_test_utils import create_table_build_queue_or_skip
    if backend == "fmmlib":
        pytest.importorskip("pyfmmlib")
    script = runpy.run_path(str(Path(__file__).resolve().parents[1] / "scripts" / "mixed_laplace_refinement.py"))
    results = script["run"](create_table_build_queue_or_skip(), backend=backend)
    record_property("mixed_overlapping_volume_" + backend, json.dumps(results))
    errors = [row["relative_l2"] for row in results]
    assert errors[2] < errors[1] < errors[0]
