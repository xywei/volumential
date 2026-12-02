"""Independent identities for the scalar kernel blocks available to Duffy and Sumpy."""

from itertools import product
from math import pi

import numpy as np
import pytest

from volumential import free_space_kernels as op
from volumential.nearfield_potential_table import (
    _kernel_symmetry_meta,
    sumpy_kernel_to_lambda,
)


def evaluate(kernel, d):
    return sumpy_kernel_to_lambda(kernel)(*d)


@pytest.mark.parametrize("dim", [2, 3])
@pytest.mark.parametrize("family", ["stokes", "elasticity"])
def test_stress_is_the_constitutive_derivative(dim, family):
    """Check target traction and force index against differentiated displacement."""
    lam, mu = 1.3, 0.9
    args = {"mu": mu}
    if family == "elasticity":
        args["lame_lambda"] = lam
    velocity = op.kelvin_displacement if family == "elasticity" else op.stokes_velocity
    x = np.array([0.42, -0.76, 1.12][:dim])
    eps = 2e-5
    for k in range(dim):
        grad = np.zeros((dim, dim))
        for i in range(dim):
            value = sumpy_kernel_to_lambda(velocity(dim, i, k, **args))
            for j, delta in enumerate(eps*np.eye(dim)):
                grad[i, j] = (value(*(x+delta)) - value(*(x-delta))) / (2*eps)
        if family == "elasticity":
            hydro = lam*np.trace(grad)
        else:
            assert abs(np.trace(grad)) < 1.e-9
            hydro = -evaluate(op.stokes_pressure(dim, k), x)
        stress = hydro*np.eye(dim) + mu*(grad+grad.T)
        for i, j in product(range(dim), repeat=2):
            kernel = (op.kelvin_stress(dim, i, j, k, **args)
                      if family == "elasticity" else op.stokes_stress(dim, i, j, k))
            assert evaluate(kernel, x) == pytest.approx(stress[i, j], abs=2.e-9)


def test_biot_savart_reference_for_random_current_elements():
    rng = np.random.default_rng(81490)
    d = rng.normal(size=(3, 19))
    currents = rng.normal(size=d.shape)
    actual = np.array([
        sum(np.sum(evaluate(op.biot_savart(i, j), d)*currents[j]) for j in range(3))
        for i in range(3)
    ])
    reference = np.sum(np.cross(currents.T, d.T).T / np.linalg.norm(d, axis=0)**3,
                       axis=1)/(4*pi)
    np.testing.assert_allclose(actual, reference, atol=1.e-14)


def test_maxwell_curl_matches_curl_of_vector_potential():
    x = np.array([.41, -.72, 1.03])
    k = 1.2+0.3j
    eps = 1.e-5
    for i, j in product(range(3), repeat=2):
        axis1, axis2 = (i+1) % 3, (i+2) % 3
        curl = 0.j
        for a, b, sign in [(axis1, axis2, 1), (axis2, axis1, -1)]:
            value = sumpy_kernel_to_lambda(op.maxwell_vector_potential(b, j, wave_number=k))
            delta = eps*np.eye(3)[a]
            curl += sign*(value(*(x+delta)) - value(*(x-delta))) / (2*eps)
        np.testing.assert_allclose(evaluate(op.maxwell_curl(i, j, wave_number=k), x),
                                   curl, atol=1.e-10)


def test_radial_bases_and_gaussian_mixture():
    d = np.array([[0., 0.65, -0.23], [0., -.42, 1.72]])
    t = 0.7*np.linalg.norm(d, axis=0)
    tps = np.zeros_like(t)
    tps[1:] = t[1:]**2*np.log(t[1:])
    for name, ref in [("gaussian",np.exp(-t**2)), ("multiquadric",np.sqrt(1+t*t)),
                      ("inverse-multiquadric",1/np.sqrt(1+t*t)), ("thin-plate-spline",tps)]:
        np.testing.assert_allclose(evaluate(op.radial_basis(2, name, epsilon=0.7),d),ref)
    r2 = np.sum(d*d, axis=0)
    kernel = op.sum_of_gaussians(2, [1.3, -0.4], [2., .5])
    np.testing.assert_allclose(evaluate(kernel, d), 1.3*np.exp(-2*r2)-.4*np.exp(-.5*r2))


def test_symmetry_of_fixed_component_rejects_axis_exchange():
    kernel = op.stokes_velocity(3, 0, 1)
    allowed, sign = _kernel_symmetry_meta(kernel)
    assert not allowed((1, 1, 1), (2, 1, 0))
    x = np.array([.4, .6, .8])
    for reflection in product((-1, 1), repeat=3):
        assert allowed(reflection, (0, 1, 2))
        assert evaluate(kernel, x*reflection) == pytest.approx(
            sign(reflection, (0, 1, 2))*evaluate(kernel,x))


def test_biharmonic_alias_and_invalid_inputs(tmp_path):
    from volumential.table_manager import NearFieldInteractionTableManager
    with NearFieldInteractionTableManager(str(tmp_path/"tables.sqlite"), 1) as mgr:
        assert mgr.get_kernel_function(3,"Biharmonic")(.0,.0,2.) == pytest.approx(-2/(8*pi))
        assert mgr.get_kernel_function(2,"Biharmonic")(2.,0.) == pytest.approx(4*np.log(2)/(8*pi))
    with pytest.raises(ValueError, match="indices"):
        op.stokes_velocity(2, -1, 0)
    with pytest.raises(ValueError, match="bulk modulus"):
        op.kelvin_displacement(3, 0, 1, lame_lambda=-2)
    with pytest.raises(ValueError):
        op.sum_of_gaussians(2, [1., 2.], [.5])


def test_gaussian_table_center_entry(tmp_path):
    from math import erf, sqrt
    from _opencl_test_utils import create_table_build_queue_or_skip
    from volumential.table_manager import NearFieldInteractionTableManager

    queue = create_table_build_queue_or_skip()
    kernel = op.radial_basis(2, "gaussian", epsilon=0.8)
    with NearFieldInteractionTableManager(str(tmp_path / "tables.sqlite"), 1) as mgr:
        table, _ = mgr.get_table(dim=2, kernel_type=repr(kernel), q_order=1,
                                 sumpy_knl=kernel, queue=queue)
        case = table.case_indices[table.case_encode([0, 0])]
        entry = table.get_entry_index(0, 0, case)
        expected = (sqrt(pi) * erf(0.4) / 0.8)**2
        assert table.get_entry_data(entry) == pytest.approx(expected, rel=1.e-11)


def test_manufactured_kelvin_displacement_from_boundary_displacement_and_traction():
    """Recover an affine homogeneous Navier solution by Betti's identity."""
    angle = 2*pi*np.arange(80)/80
    normals = np.stack([np.cos(angle), np.sin(angle)])
    gradient = np.array([[2., 1.], [3., -4.]])
    offset = np.array([0.31, -0.2])
    lam, mu = 1.3, 0.9
    stress = lam*np.trace(gradient)*np.eye(2) + mu*(gradient+gradient.T)
    displacement = offset[:, None] + gradient @ normals
    traction = stress @ normals
    x = np.array([0.23, -0.16])
    d = normals - x[:, None]
    material = dict(lame_lambda=lam, mu=mu)
    field = np.zeros(2)
    for i, j in product(range(2), repeat=2):
        integrand = -evaluate(op.kelvin_displacement(2, j, i, **material), d)*traction[j]
        for k in range(2):
            integrand += (evaluate(op.kelvin_stress(2, j, k, i, **material), d)
                          * normals[k]*displacement[j])
        field[i] += 2*pi*np.mean(integrand)
    np.testing.assert_allclose(field, offset + gradient@x, atol=1e-12)


def test_manufactured_biharmonic_polynomial_from_boundary_data(tmp_path):
    """Recover u=x²+y³ from the disk boundary by biharmonic Green identity."""
    from sumpy.kernel import AxisTargetDerivative
    from volumential.table_manager import NearFieldInteractionTableManager

    with NearFieldInteractionTableManager(str(tmp_path/"biharmonic.sqlite"), 1) as mgr:
        kernel = mgr.get_sumpy_kernel(2, "Biharmonic")
    angle = 2*pi*np.arange(80)/80
    normal = np.stack([np.cos(angle), np.sin(angle)])
    x, y = normal
    target = np.array([0.23, -0.16])
    d = normal - target[:, None]
    lap_terms = [AxisTargetDerivative(i, AxisTargetDerivative(i, kernel)) for i in range(2)]

    def normal_derivative(base):
        return sum(normal[i]*evaluate(AxisTargetDerivative(i, base), d) for i in range(2))

    integrand = ((x*x + y**3)*sum(normal_derivative(term) for term in lap_terms)
                 - (2*x*x + 3*y**3)*sum(evaluate(term, d) for term in lap_terms)
                 + (2+6*y)*normal_derivative(kernel)
                 - 6*y*evaluate(kernel, d))
    assert 2*pi*np.mean(integrand) == pytest.approx(target[0]**2 + target[1]**3, abs=1e-12)


def test_biot_savart_on_axis_of_circular_current():
    radius, height = 1.3, 0.47
    angle = 2*pi*np.arange(32)/32
    source = radius*np.stack([np.cos(angle), np.sin(angle), np.zeros(32)])
    current = radius*(2*pi/32)*np.stack([-np.sin(angle), np.cos(angle), np.zeros(32)])
    d = np.array([0., 0., height])[:, None] - source
    field = [sum(np.sum(evaluate(op.biot_savart(i, j), d)*current[j])
                 for j in range(3)) for i in range(3)]
    expected_z = radius**2/(2*(radius**2+height**2)**1.5)
    np.testing.assert_allclose(field, [0, 0, expected_z], atol=1e-14)


def test_stokes_random_point_cloud_direct_sum():
    rng = np.random.default_rng(8184)
    sources = rng.normal(size=(3, 17))
    targets = rng.normal(size=(3, 5))
    forces = rng.normal(size=sources.shape)
    mu = 1.2
    for target in targets.T:
        d = target[:, None] - sources
        r = np.linalg.norm(d, axis=0)
        projection = np.sum(d*forces, axis=0)
        velocity = [sum(np.sum(evaluate(op.stokes_velocity(3, i, j, mu=mu), d)*forces[j])
                        for j in range(3)) for i in range(3)]
        pressure = sum(np.sum(evaluate(op.stokes_pressure(3, j), d)*forces[j]) for j in range(3))
        expected = -np.sum(forces/r + d*projection/r**3, axis=1)/(8*pi*mu)
        np.testing.assert_allclose(velocity, expected, atol=1e-14)
        assert pressure == pytest.approx(-np.sum(projection/r**3)/(4*pi), abs=1e-14)


def test_stokes_off_diagonal_table_and_reflected_sign(tmp_path):
    from _opencl_test_utils import create_table_build_queue_or_skip
    from volumential.table_manager import NearFieldInteractionTableManager

    queue = create_table_build_queue_or_skip()
    mu = 1.4
    kernel = op.stokes_velocity(2, 0, 1, mu=mu)
    with NearFieldInteractionTableManager(str(tmp_path/"tensor.sqlite"), 1) as mgr:
        table, _ = mgr.get_table(2, repr(kernel), 1, sumpy_knl=kernel, queue=queue)
        nodes, weights = np.polynomial.legendre.leggauss(24)
        x, y = np.meshgrid((1+nodes)/2, (1+nodes)/2)
        for vector in ([4, 4], [-4, 4]):
            case = table.case_indices[table.case_encode(vector)]
            target = table.find_target_point(0, case)
            dx, dy = target[0]-x, target[1]-y
            expected = -np.sum(np.outer(weights, weights)*dx*dy/(dx*dx+dy*dy))/(16*pi*mu)
            assert table.get_entry_data(case * table.n_pairs) == pytest.approx(expected, rel=1e-11)
