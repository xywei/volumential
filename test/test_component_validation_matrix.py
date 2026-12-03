"""Free-space scalar components at particle targets and over a separated source box."""

from math import pi

import numpy as np
import pytest
from scipy.special import hankel1, k0
from sumpy.kernel import BiharmonicKernel, HelmholtzKernel, LaplaceKernel, YukawaKernel

from volumential import free_space_kernels as op
from volumential.nearfield_potential_table import sumpy_kernel_to_lambda


def kernel_and_reference(family, dim):
    """Return the symbolic implementation, a closed form, and inversion parity."""
    if family == "laplace":
        return LaplaceKernel(dim), (
            lambda x, r: -np.log(r)/(2*pi) if dim == 2 else 1/(4*pi*r)), 1
    if family == "biharmonic":
        return BiharmonicKernel(dim), (
            lambda x, r: r**2*np.log(r)/(8*pi) if dim == 2 else -r/(8*pi)), 1
    if family == "helmholtz":
        return HelmholtzKernel(dim), (
            lambda x, r: .25j*hankel1(0, .8*r) if dim == 2
            else np.exp(.8j*r)/(4*pi*r)), 1
    if family == "yukawa":
        return YukawaKernel(dim), (
            lambda x, r: k0(.8*r)/(2*pi) if dim == 2
            else np.exp(-.8*r)/(4*pi*r)), 1
    if family == "stokes":
        # Off-diagonal Stokeslet, unit viscosity.
        return op.stokes_velocity(dim, 0, 1), (
            lambda x, r: -x[0]*x[1]/((4 if dim == 2 else 8)*pi*r**dim)), 1
    if family == "kelvin":
        # nu = 1/4 when lambda = mu = 1, using the delta-source sign.
        return op.kelvin_displacement(dim, 0, 1), (
            lambda x, r: -x[0]*x[1]/((6 if dim == 2 else 12)*pi*r**dim)), 1
    if family == "radial":
        return op.radial_basis(dim, "gaussian"), lambda x, r: np.exp(-r*r), 1
    if family == "stokes-pressure":
        return op.stokes_pressure(dim, 0), (
            lambda x, r: -x[0]/((2 if dim == 2 else 4)*pi*r**dim)), -1
    if family == "stokes-stress":
        constant = 1/pi if dim == 2 else 3/(4*pi)
        return op.stokes_stress(dim, 0, 0, 1), (
            lambda x, r: constant*x[0]**2*x[1]/r**(dim+2)), -1
    if family == "kelvin-stress":
        constant = 1/((4 if dim == 2 else 8)*pi*.75)
        return op.kelvin_stress(dim, 0, 0, 1), (
            lambda x, r: constant*(-.5*x[1]/r**dim + dim*x[0]**2*x[1]/r**(dim+2))), -1
    if family == "signed-gaussians":
        return op.sum_of_gaussians(dim, [1., -.25], [.5, 2.]), (
            lambda x, r: np.exp(-.5*r*r) - .25*np.exp(-2*r*r)), 1
    if family in ("multiquadric", "inverse-multiquadric", "thin-plate-spline"):
        formulas = {
            "multiquadric": lambda x, r: np.sqrt(1+r*r),
            "inverse-multiquadric": lambda x, r: 1/np.sqrt(1+r*r),
            "thin-plate-spline": lambda x, r: r*r*np.log(r),
        }
        return op.radial_basis(dim, family), formulas[family], 1
    if family == "maxwell-curl":
        ik = .8j-.1
        return op.maxwell_curl(0, 1, wave_number=.8+.1j), (
            lambda x, r: np.exp(ik*r)*(1-ik*r)*x[2]/(4*pi*r**3)), -1
    if family == "biot-savart":
        return op.biot_savart(0, 1), lambda x, r: x[2]/(4*pi*r**3), -1
    if family == "maxwell":
        return op.maxwell_vector_potential(0, 0, wave_number=0.8+0.1j), (
            lambda x, r: np.exp((0.8j-0.1)*r)/(4*pi*r)), 1
    raise ValueError(family)


def cube_rule(nodes, weights, dim):
    axes = np.meshgrid(*([nodes]*dim), indexing="ij")
    points = np.stack([axis.ravel() for axis in axes])
    weights_nd = np.prod(np.stack(np.meshgrid(*([weights]*dim), indexing="ij")), axis=0)
    return points, weights_nd.ravel()


CASES = [(family, dim) for dim in (2, 3)
         for family in ("laplace", "biharmonic", "helmholtz", "yukawa", "stokes", "kelvin", "radial")]
CASES += [(f, d) for d in (2, 3) for f in (
    "stokes-pressure", "stokes-stress", "kelvin-stress", "signed-gaussians",
    "multiquadric", "inverse-multiquadric", "thin-plate-spline")]
CASES += [("maxwell-curl", 3)]
CASES += [("biot-savart", 3), ("maxwell", 3)]


@pytest.mark.parametrize(("family", "dim"), CASES, ids=[f"{f}-{d}d" for f, d in CASES])
def test_point_reference_inversion_and_separated_box_refinement(family, dim):
    kernel, closed, parity = kernel_and_reference(family, dim)
    parameters = {"helmholtz": {"k": .8}, "yukawa": {"lam": .8}}
    evaluate = sumpy_kernel_to_lambda(kernel, parameter_values=parameters.get(family))
    target = np.array([1.2, .8, .65][:dim])[:, None]
    points, weights = cube_rule(*np.polynomial.legendre.leggauss(12), dim)
    displacement = target - points/2
    direct = closed(displacement, np.linalg.norm(displacement, axis=0))
    np.testing.assert_allclose(evaluate(*displacement), direct, rtol=1e-12)
    np.testing.assert_allclose(evaluate(*(-displacement)), parity*direct, rtol=1e-12)
    # A nonconstant affine density prevents a harmonic mean-value cancellation.
    reference = np.dot(weights/2**dim, direct*(1+points[0]/4))
    errors = []
    for n in (2, 4, 8):
        mids = (np.arange(n)+.5)/n-.5
        points, weights = cube_rule(mids, np.full(n, 1/n), dim)
        approximation = np.dot(weights, evaluate(*(target-points))*(1+points[0]/2))
        errors.append(abs(approximation-reference))
    assert errors[1] < 0.4*errors[0]
    assert errors[2] < 0.4*errors[1]


@pytest.mark.parametrize("family", ["kelvin", "biharmonic"])
def test_separated_table_entry_matches_independent_box_integral(tmp_path, family):
    from _opencl_test_utils import create_table_build_queue_or_skip

    from volumential.table_manager import NearFieldInteractionTableManager

    queue = create_table_build_queue_or_skip()
    kernel, reference, _ = kernel_and_reference(family, 2)
    points, weights = cube_rule(*np.polynomial.legendre.leggauss(20), 2)
    source_nodes = (points+1)/2
    with NearFieldInteractionTableManager(str(tmp_path/"table.sqlite"), 1) as manager:
        table, _ = manager.get_table(
            2, repr(kernel), 1, sumpy_knl=kernel, queue=queue)
        for vector in ([4, 4], [-4, 4]):
            case = table.case_indices[table.case_encode(vector)]
            target = np.asarray(table.find_target_point(0, case))[:, None]
            d = target-source_nodes
            expected = np.dot(weights/4, reference(d, np.linalg.norm(d, axis=0)))
            # Keep the physical case id so get_entry_data applies its reflection sign.
            entry = case * table.n_pairs
            assert table.get_entry_data(entry) == pytest.approx(expected, rel=1.e-9)
