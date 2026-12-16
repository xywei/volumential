import json
import runpy
from pathlib import Path

import numpy as np
import pytest
from scipy.special import hankel1, k0
from sumpy.kernel import HelmholtzKernel, YukawaKernel

from volumential.extensions.mixed_laplace import build_mixed_screened_table


def scalar_box_integral(target, extent, parameter, helmholtz):
    """Independent polar fan quadrature for the constant-density scalar reference."""
    z, w = np.polynomial.legendre.leggauss(96)
    z, w = (z+1)/2, w/2
    corners = extent*np.array([[0, 0], [1, 0], [1, 1], [0, 1]])
    apex = np.clip(target, 0, extent)
    value = 0
    for a, b in zip(corners-apex, np.roll(corners, -1, axis=0)-apex, strict=True):
        determinant = abs(a[0]*b[1]-a[1]*b[0])
        if determinant == 0:
            continue
        ray = a[None, :]*(1-z[:, None])+b[None, :]*z[:, None]
        # Square the radial variable to smooth the logarithmic endpoint.
        r = np.linalg.norm(apex-target+z[:, None, None]**2*ray, axis=2)
        g = .25j*hankel1(0, parameter*r) if helmholtz else k0(parameter*r)/(2*np.pi)
        value += determinant*((2*w*z**3) @ g @ w)
    return value


@pytest.mark.parametrize("helmholtz", [False, True])
@pytest.mark.parametrize(("extent", "parameter"), [(.5, 1.3), (.25, 2.1)])
def test_screened_trace_contact_and_split(helmholtz, extent, parameter):
    from _opencl_test_utils import create_table_build_queue_or_skip
    queue = create_table_build_queue_or_skip()
    kernel = HelmholtzKernel(2) if helmholtz else YukawaKernel(2)
    diagonals = []
    for split in (False, True):
        parts = [build_mixed_screened_table(queue, kernel, i, 1, extent, parameter,
                                            source_axis=i, split=split) for i in (0, 1)]
        diagonals.append(np.array([t.reconstruct_full_table_from_symmetry() for t in parts]))
    np.testing.assert_allclose(diagonals[1], diagonals[0], atol=2e-12)
    table = parts[0]
    trace = diagonals[0].sum(axis=0)
    for case in range(table.n_cases):
        target = table.find_target_point(0, case)
        self_cell = np.all((target > 0) & (target < extent))
        scalar = scalar_box_integral(target, extent, parameter, helmholtz)
        expected = int(self_cell) + (1 if helmholtz else -1)*parameter**2*scalar
        np.testing.assert_allclose(trace[case], expected, atol=5e-11)


@pytest.mark.parametrize(("backend", "equation", "split"), [
    ("fmmlib", "helmholtz", False),
    ("sumpy", "helmholtz", False),
    ("sumpy", "helmholtz", True),
    ("sumpy", "yukawa", False),
    ("sumpy", "yukawa", True),
])
def test_screened_overlapping_manufactured_volume(record_property, backend, equation, split):
    from _opencl_test_utils import create_table_build_queue_or_skip
    if backend == "fmmlib":
        pytest.importorskip("pyfmmlib")
    run = runpy.run_path(str(Path(__file__).resolve().parents[1]/"scripts"/"mixed_laplace_refinement.py"))["run"]
    results = run(create_table_build_queue_or_skip(), backend=backend, equation=equation, split=split)
    record_property(f"screened_mixed_{backend}_{equation}_{split}", json.dumps(results))
    errors = [row["relative_l2"] for row in results]
    assert errors[2] < errors[1] < errors[0]
    assert errors[2] < .01


def test_screened_input_guards():
    from types import SimpleNamespace
    from sumpy.kernel import AxisTargetDerivative, DirectionalSourceDerivative
    from volumential.extensions.mixed_laplace import validate_screened_mixed_tables

    base = YukawaKernel(2)
    kernel = AxisTargetDerivative(0, DirectionalSourceDerivative(base, "direction"))
    table = SimpleNamespace(integral_knl=kernel, source_box_extent=.5,
                            symmetry_source_direction=[1., 0.])
    setattr(table, base.yukawa_lambda_name, 1.3)
    # Two source boxes at level one; no OpenCL runtime is needed for these checks.
    tree = SimpleNamespace(root_extent=1., box_levels=SimpleNamespace(get=lambda _: np.array([0, 1, 1])))
    traversal = SimpleNamespace(source_boxes=SimpleNamespace(get=lambda _: np.array([1, 2])))
    def check(parameter=1.3, direction=(1., 0.)):
        validate_screened_mixed_tables({repr(kernel): [table]}, {base.yukawa_lambda_name: parameter},
                                       tree, traversal, None, {"direction": direction})
    check()
    with pytest.raises(ValueError, match="parameter"):
        check(parameter=2.1)
    with pytest.raises(ValueError, match="direction"):
        check(direction=(0., 1.))
    table.source_box_extent = 1.
    with pytest.raises(ValueError, match="physical source box width"):
        check()
