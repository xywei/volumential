"""Free-space scalar components for Sumpy evaluation and Duffy tables.

Indices use Cartesian order and displacements are target minus source.
Materials and shapes are fixed at construction so they enter the symbolic
kernel, its cache identity and every derivative consistently.
"""

from dataclasses import dataclass
from math import isfinite, pi

from pymbolic import var
from pymbolic.mapper.substitutor import substitute
from pymbolic.primitives import make_sym_vector
from sumpy.kernel import ExpressionKernel
from sumpy.symbolic import pymbolic_real_norm_2


@dataclass(frozen=True, repr=False)
class _Component(ExpressionKernel):
    """A scalar expression with its Cartesian component labels."""

    tensor_axes: tuple
    complex_valued: bool = False

    @property
    def is_complex_valued(self):
        return self.complex_valued


def _axes(dim, axes):
    if dim not in (2, 3):
        raise ValueError("free-space kernels require dimension 2 or 3")
    if any(type(i) is not int or not 0 <= i < dim for i in axes):
        raise ValueError(f"component indices must lie in [0, {dim})")
    return tuple(axes)


def _positive(value, name):
    value = float(value)
    if not isfinite(value) or value <= 0:
        raise ValueError(f"{name} must be finite and positive")
    return value


def _fixed(kernel, axes, **parameters):
    return _Component(kernel.dim, substitute(kernel.expression, **parameters),
                      substitute(kernel.global_scaling_const, **parameters), axes)


def kelvin_displacement(dim, i, j, *, lame_lambda=1., mu=1.):
    """Displacement component i for unit force j in full space (plane strain in 2D)."""
    from sumpy.kernel import ElasticityComponentKernel

    axes = _axes(dim, (i, j))
    nu = _poisson_ratio(lame_lambda, mu)
    return _fixed(ElasticityComponentKernel(dim, i, j), axes, mu=float(mu), nu=nu)


def _poisson_ratio(lame_lambda, mu):
    mu = _positive(mu, "mu")
    lam = float(lame_lambda)
    if not isfinite(lam) or lam <= -2*mu/3:
        raise ValueError("Lamé parameters must give positive bulk modulus")
    return lam / (2*(lam+mu))


def kelvin_stress(dim, i, j, k, *, lame_lambda=1., mu=1.):
    """Cauchy stress (i,j) of displacement from force k. Contract j with a normal."""
    axes = _axes(dim, (i, j, k))
    nu = _poisson_ratio(lame_lambda, mu)
    d = make_sym_vector("d", dim)
    r = pymbolic_real_norm_2(d)
    linear = (int(j == k)*d[i] + int(i == k)*d[j] - int(i == j)*d[k])
    expr = (1-2*nu)*linear/r**dim + dim*d[i]*d[j]*d[k]/r**(dim+2)
    return _Component(dim, expr, 1/((4 if dim == 2 else 8)*pi*(1-nu)), axes)


def stokes_velocity(dim, i, j, *, mu=1.):
    """Stokeslet velocity i for force j, with Sumpy's delta-source sign."""
    from sumpy.kernel import StokesletComponentKernel

    axes = _axes(dim, (i, j))
    return _fixed(StokesletComponentKernel(dim, i, j), axes, mu=_positive(mu, "mu"))


def stokes_pressure(dim, j):
    """Stokeslet pressure for force j."""
    from sumpy.kernel import AxisTargetDerivative, LaplaceKernel

    _axes(dim, (j,))
    return AxisTargetDerivative(j, LaplaceKernel(dim))


def stokes_stress(dim, i, j, k):
    """Cauchy stress (i,j) for unit force k. Contract j with a target normal."""
    from sumpy.kernel import StressletComponentKernel

    axes = _axes(dim, (i, j, k))
    return _fixed(StressletComponentKernel(dim, i, j, k), axes)


def _cross_axis(i, j):
    """Return axis k and coefficient for (e_j cross d)_i."""
    _axes(3, (i, j))
    if i == j:
        return 0, 0
    k = 3-i-j
    sign = 1 if (i, j) in ((0, 1), (1, 2), (2, 0)) else -1
    return k, sign


def biot_savart(i, j):
    """3D velocity i from vorticity/current j, for unit coupling."""
    axis, sign = _cross_axis(i, j)
    d = make_sym_vector("d", 3)
    expr = sign*d[axis]/pymbolic_real_norm_2(d)**3 if sign else 0
    return _Component(3, expr, 1/(4*pi), (axis,) if sign else ())


def _r_power_log_r(r, power):
    """Return ``r**power * log(r)``, branch-free and zero at ``r == 0``."""
    return (r**power) * var("log")(r + 1.0e-300)


def radial_basis(dim, family, *, epsilon=1.):
    """Real Gaussian, multiquadric, inverse multiquadric or thin-plate spline."""
    _axes(dim, ())
    er = _positive(epsilon, "epsilon")*pymbolic_real_norm_2(make_sym_vector("d", dim))
    if family == "gaussian":
        expr = var("exp")(-er**2)
    elif family == "multiquadric":
        expr = var("sqrt")(1 + er**2)
    elif family == "inverse-multiquadric":
        expr = 1 / var("sqrt")(1 + er**2)
    elif family == "thin-plate-spline":
        expr = _r_power_log_r(er, 2)
    else:
        raise ValueError(f"unknown radial basis {family!r}")
    return _Component(dim, expr, 1, ())


def sum_of_gaussians(dim, weights, exponents):
    """Real sum of weight * exp(-exponent * r**2), with positive exponents."""
    _axes(dim, ())
    r2 = sum(x*x for x in make_sym_vector("d", dim))
    terms = []
    for weight, exponent in zip(weights, exponents, strict=True):
        if not isfinite(weight):
            raise ValueError("Gaussian weights must be finite")
        terms.append(float(weight)*var("exp")(-_positive(exponent, "exponent")*r2))
    if not terms:
        raise ValueError("at least one Gaussian term is required")
    return _Component(dim, sum(terms), 1, ())


def maxwell_vector_potential(i, j, *, wave_number):
    """3D outgoing Helmholtz single-layer block G_k times the identity."""
    _axes(3, (i, j))
    k = complex(wave_number)
    if not (isfinite(k.real) and isfinite(k.imag) and k.imag >= 0):
        raise ValueError("wave number must be finite with nonnegative imaginary part")
    r = pymbolic_real_norm_2(make_sym_vector("d", 3))
    expr = var("exp")(1j*k*r)/r if i == j else 0
    return _Component(3, expr, 1/(4*pi), (), True)


def maxwell_curl(i, j, *, wave_number):
    """3D component of curl_x (G_k e_j) away from the point source."""
    axis, sign = _cross_axis(i, j)
    scalar = maxwell_vector_potential(j, j, wave_number=wave_number)
    k = complex(wave_number)
    d = make_sym_vector("d", 3)
    r = pymbolic_real_norm_2(d)
    expr = -sign*scalar.expression*(1j*k*r-1)*d[axis]/r**2 if sign else 0
    return _Component(3, expr, 1/(4*pi), (axis,) if sign else (), True)
