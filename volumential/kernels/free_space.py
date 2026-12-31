# SPDX-License-Identifier: MIT
"""Free-space scalar components, helper kernels, and fractional exterior weights.

Indices use Cartesian order and displacements are target minus source.
Materials and shapes are fixed at construction so they enter the symbolic
kernel, its cache identity and every derivative consistently.
"""

from dataclasses import dataclass
from itertools import permutations, product
from math import atan2, cos, exp, expm1, isfinite, lgamma, log, log1p, pi

import numpy as np
from scipy.integrate import quad

try:
    from pymbolic import var
    from pymbolic.mapper import WalkMapper
    from pymbolic.mapper.substitutor import substitute
    from pymbolic.primitives import make_sym_vector
    from sumpy.kernel import ExpressionKernel
    from sumpy.symbolic import pymbolic_real_norm_2
except ImportError as exc:
    raise ImportError(
        "volumential.kernels.free_space requires optional symbolic kernel "
        "dependencies ('pymbolic' and 'sumpy'). "
        "Install volumential[bie] or volumential[inducer]."
    ) from exc


@dataclass(frozen=True, repr=False)
class _Component(ExpressionKernel):
    """A scalar expression with its Cartesian component labels."""

    tensor_axes: tuple
    complex_valued: bool = False

    @property
    def is_complex_valued(self):
        """Return whether this component kernel is complex-valued."""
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
    return _Component(
        kernel.dim,
        substitute(kernel.expression, **parameters),
        substitute(kernel.global_scaling_const, **parameters),
        axes,
    )


def kelvin_displacement(dim, i, j, *, lame_lambda=1.0, mu=1.0):
    """Displacement component i for unit force j in full space (plane strain in 2D)."""
    from sumpy.kernel import ElasticityComponentKernel

    axes = _axes(dim, (i, j))
    nu = _poisson_ratio(lame_lambda, mu)
    return _fixed(ElasticityComponentKernel(dim, i, j), axes, mu=float(mu), nu=nu)


def _poisson_ratio(lame_lambda, mu):
    mu = _positive(mu, "mu")
    lam = float(lame_lambda)
    if not isfinite(lam) or lam <= -2 * mu / 3:
        raise ValueError("Lamé parameters must give positive bulk modulus")
    return lam / (2 * (lam + mu))


def kelvin_stress(dim, i, j, k, *, lame_lambda=1.0, mu=1.0):
    """Cauchy stress (i,j) of displacement from force k. Contract j with a normal."""
    axes = _axes(dim, (i, j, k))
    nu = _poisson_ratio(lame_lambda, mu)
    return _kelvin_stress_component(
        axes, dim, 1 - 2 * nu, 1 / ((4 if dim == 2 else 8) * pi * (1 - nu)))


def _kelvin_stress_component(axes, dim, linear_factor, scale):
    """:func:`kelvin_stress` from the two constants it depends on."""
    i, j, k = axes
    d = make_sym_vector("d", dim)
    r = pymbolic_real_norm_2(d)
    linear = int(j == k) * d[i] + int(i == k) * d[j] - int(i == j) * d[k]
    expr = linear_factor * linear / r**dim + dim * d[i] * d[j] * d[k] / r ** (dim + 2)
    return _Component(dim, expr, scale, axes)


def _is_component(kernel, n_axes):
    return (type(kernel) is _Component and kernel.dim in (2, 3)
            and len(kernel.tensor_axes) == n_axes
            and all(type(i) is int and 0 <= i < kernel.dim
                    for i in kernel.tensor_axes))


def kelvin_stress_constants(kernel):
    """``(linear_factor, scale)`` of a :func:`kelvin_stress` component, else *None*.

    ``1 - 2 nu`` and the scaling constant, for Poisson's ratio ``nu``.  Read
    off *kernel* and confirmed by comparing it with the component built from
    them, and with each other: a component with no term in ``1 - 2 nu`` gives it
    through the scaling constant.
    """
    scale = getattr(kernel, "global_scaling_const", None)
    if not _is_component(kernel, 3) or type(scale) is not float or not scale > 0:
        return None
    dim = kernel.dim
    from_scale = 2 / ((4 if dim == 2 else 8) * pi * scale) - 1
    collect = _FloatCollector()
    collect(kernel.expression)
    for factor in (*collect.found, from_scale):
        if (abs(factor - from_scale) < 1e-13 * (1 + abs(from_scale))
                and kernel == _kelvin_stress_component(
                    kernel.tensor_axes, dim, factor, scale)):
            return factor, scale
    return None


def swap_stress_axes(kernel, axes):
    """*kernel*, a :func:`kelvin_stress` component, with the axes *axes* instead."""
    constants = kelvin_stress_constants(kernel)
    if constants is None:
        raise ValueError(f"{kernel} is not a component of the Kelvin stress")
    return _kelvin_stress_component(_axes(kernel.dim, axes), kernel.dim, *constants)


def stokes_velocity(dim, i, j, *, mu=1.0):
    """Stokeslet velocity i for force j, with Sumpy's delta-source sign."""
    from sumpy.kernel import StokesletComponentKernel

    axes = _axes(dim, (i, j))
    return _fixed(StokesletComponentKernel(dim, i, j), axes, mu=_positive(mu, "mu"))


class _FloatCollector(WalkMapper):
    """Collects the floating-point constants of an expression, in order."""

    def __init__(self):
        super().__init__()
        self.found = []

    def post_visit(self, expr):
        if isinstance(expr, float):
            self.found.append(expr)


def displacement_component(dim, i, j, mu, nu=None):
    """Component (i, j) of the Stokeslet, or of the Kelvin displacement if *nu* is given.

    As :func:`stokes_velocity` and :func:`kelvin_displacement` give it, for
    shear modulus *mu* and Poisson's ratio *nu*.
    """
    from sumpy.kernel import ElasticityComponentKernel, StokesletComponentKernel

    if nu is None:
        return _fixed(StokesletComponentKernel(dim, i, j), (i, j), mu=mu)
    return _fixed(ElasticityComponentKernel(dim, i, j), (i, j), mu=mu, nu=nu)


def displacement_component_constants(kernel):
    """The constants of a :func:`stokes_velocity` or :func:`kelvin_displacement` component.

    ``(mu,)`` for the first, ``(mu, nu)`` with Poisson's ratio *nu* for the
    second, and *None* for any other kernel.  Read off the scaling constant and
    confirmed by comparing *kernel* with the component built from them.
    """
    if not _is_component(kernel, 2):
        return None
    collect = _FloatCollector()
    collect(kernel.global_scaling_const)
    if len(collect.found) not in (1, 2):
        return None
    for constants in permutations(collect.found):
        if kernel == displacement_component(
                kernel.dim, *kernel.tensor_axes, *constants):
            return constants
    return None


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
    k = 3 - i - j
    sign = 1 if (i, j) in ((0, 1), (1, 2), (2, 0)) else -1
    return k, sign


def biot_savart(i, j):
    """3D velocity i from vorticity/current j, for unit coupling."""
    axis, sign = _cross_axis(i, j)
    d = make_sym_vector("d", 3)
    expr = sign * d[axis] / pymbolic_real_norm_2(d) ** 3 if sign else 0
    return _Component(3, expr, 1 / (4 * pi), (axis,) if sign else ())


def _r_power_log_r(r, power):
    """Return ``r**power * log(r)``, branch-free and zero at ``r == 0``."""
    return (r**power) * var("log")(r + 1.0e-300)


def distance_power(dim, power, *, logarithm=False):
    """``r**power``, or ``r**power * log(r)``, without a scaling constant.

    :arg power: an integer above ``-dim``, so that the kernel is integrable.
    """
    _axes(dim, ())
    if type(power) is not int or power <= -dim:
        raise ValueError(f"power must be an integer above {-dim}, got {power!r}")
    d = make_sym_vector("d", dim)
    if logarithm:
        expr = _r_power_log_r(pymbolic_real_norm_2(d), power)
    elif power % 2:
        expr = pymbolic_real_norm_2(d) ** power
    else:
        expr = sum(x * x for x in d) ** (power // 2) if power else 1
    return _Component(dim, expr, 1, ())


def radial_basis(dim, family, *, epsilon=1.0):
    """Real Gaussian, multiquadric, inverse multiquadric or thin-plate spline."""
    _axes(dim, ())
    er = _positive(epsilon, "epsilon") * pymbolic_real_norm_2(make_sym_vector("d", dim))
    if family == "gaussian":
        expr = var("exp")(-(er**2))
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
    r2 = sum(x * x for x in make_sym_vector("d", dim))
    terms = []
    for weight, exponent in zip(weights, exponents, strict=True):
        if not isfinite(weight):
            raise ValueError("Gaussian weights must be finite")
        terms.append(float(weight) * var("exp")(-_positive(exponent, "exponent") * r2))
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
    expr = var("exp")(1j * k * r) / r if i == j else 0
    return _Component(3, expr, 1 / (4 * pi), (), True)


def maxwell_wave_number(kernel):
    """The wave number of a diagonal :func:`maxwell_vector_potential`, or *None* for another kernel.

    Read off the exponent and confirmed by comparing *kernel* with the
    component built from it.
    """
    if type(kernel) is not _Component or kernel.dim != 3 or kernel.tensor_axes:
        return None
    try:
        # exp(1j k r) / r, where the product 1j * k is exact
        (exponent,) = kernel.expression.numerator.parameters
        rate = complex(exponent.children[0])
        wave_number = complex(rate.imag, -rate.real)
        if kernel == maxwell_vector_potential(0, 0, wave_number=wave_number):
            return wave_number
    except (AttributeError, TypeError, ValueError, IndexError):
        pass
    return None


def maxwell_curl(i, j, *, wave_number):
    """3D component of curl_x (G_k e_j) away from the point source."""
    axis, sign = _cross_axis(i, j)
    scalar = maxwell_vector_potential(j, j, wave_number=wave_number)
    k = complex(wave_number)
    d = make_sym_vector("d", 3)
    r = pymbolic_real_norm_2(d)
    expr = -sign * scalar.expression * (1j * k * r - 1) * d[axis] / r**2 if sign else 0
    return _Component(3, expr, 1 / (4 * pi), (axis,) if sign else (), True)


# {{{ built-in helper kernels


class ConstantKernel(ExpressionKernel):
    """Constant unit kernel ``G(x, y) = 1`` for testing and integration checks."""

    init_arg_names = ("dim",)
    has_efficient_scale_adjustment = True
    mapper_method = "map_expression_kernel"

    def __init__(self, dim=None):
        super().__init__(dim, expression=1, global_scaling_const=1)

    @property
    def is_complex_valued(self):
        """Return ``False`` (the constant kernel is real-valued)."""
        return False

    def adjust_for_kernel_scaling(self, expr, rscale, nderivatives):
        """Divide *expr* by *rscale*."""
        del nderivatives
        return expr / rscale

    def __getinitargs__(self):
        return (self.dim,)

    def __repr__(self):
        return f"CstKnl{self.dim}D"


def _extract_cahn_hilliard_coefficients(ch_kwargs, where):
    if not ch_kwargs:
        return None
    has_b = "b" in ch_kwargs
    has_c = "c" in ch_kwargs
    if has_b != has_c or (not has_b and "approx_at_origin" in ch_kwargs):
        raise TypeError(
            f"Cahn-Hilliard kernel requires both b and c together ({where})"
        )
    if ch_kwargs.get("approx_at_origin", False):
        raise TypeError(
            f"approx_at_origin is unsupported for sumpy Cahn-Hilliard kernels ({where})"
        )
    b = complex(ch_kwargs["b"])
    c = complex(ch_kwargs["c"])
    if not (np.isfinite(b) and np.isfinite(c)):
        raise ValueError("Cahn-Hilliard coefficients b and c must be finite")
    return b, c


def _compute_cahn_hilliard_lambdas(b, c):
    roots = np.roots(np.array([1.0, -b, c], dtype=np.complex128))
    lambdas = sorted((np.lib.scimath.sqrt(r) for r in roots), key=abs, reverse=True)
    lam1, lam2 = lambdas
    if abs(lam1**2 - lam2**2) < 1e-15:
        raise ValueError("degenerate Cahn-Hilliard coefficients: expected distinct roots")
    return lam1, lam2


class CahnHilliardKernel(ExpressionKernel):
    r"""2D factorized Cahn-Hilliard kernel in Hankel form."""

    init_arg_names = ("dim", "b", "c")
    _apply_laplacian = False
    mapper_method = "map_expression_kernel"

    def __init__(self, dim: int | None = None, b: complex = 0j, c: complex = 0j):
        if dim != 2:
            raise NotImplementedError("CahnHilliardKernel is only implemented in 2D")
        lam1, lam2 = _compute_cahn_hilliard_lambdas(b, c)
        denom = lam1**2 - lam2**2
        r = pymbolic_real_norm_2(make_sym_vector("d", dim))
        t1 = var("hankel_1")(0, var("I") * lam1 * r)
        t2 = var("hankel_1")(0, var("I") * lam2 * r)
        expr = lam1**2 * t1 - lam2**2 * t2 if self._apply_laplacian else t1 - t2
        expr = (-var("I") / (4 * denom)) * expr
        super().__init__(dim, expression=expr, global_scaling_const=1)
        object.__setattr__(self, "b", b)
        object.__setattr__(self, "c", c)

    @property
    def is_complex_valued(self):
        """Return ``True`` (Hankel form uses complex arithmetic)."""
        return True

    def prepare_loopy_kernel(self, loopy_knl):
        """Register sumpy's Bessel callables on *loopy_knl*."""
        from sumpy.codegen import register_bessel_callables

        return register_bessel_callables(loopy_knl)

    def __getinitargs__(self):
        return (self.dim, self.b, self.c)

    def __repr__(self):
        return f"CahnHilliardKnl{self.dim}D(b={self.b}, c={self.c})"


class _CahnHilliardLaplacianKernel(CahnHilliardKernel):
    _apply_laplacian = True

    def __repr__(self):
        return f"CahnHilliardLaplacianKnl{self.dim}D(b={self.b}, c={self.c})"


def _uses_screened_derivative_table(sumpy_knl):
    """Return True for 2D derivative tables of Helmholtz/Yukawa/Cahn-Hilliard kernels."""
    from sumpy.kernel import HelmholtzKernel, YukawaKernel

    if (
        sumpy_knl is None
        or getattr(sumpy_knl, "dim", None) != 2
        or not hasattr(sumpy_knl, "inner_kernel")
    ):
        return False
    base = sumpy_knl.get_base_kernel()
    return isinstance(base, (HelmholtzKernel, YukawaKernel, CahnHilliardKernel))


def _uses_tensor_component_symmetry(sumpy_knl):
    """Return True for Sumpy Cartesian tensor component kernels (icomp/jcomp)."""
    cur = sumpy_knl
    while cur is not None and hasattr(cur, "inner_kernel"):
        cur = cur.inner_kernel
    return cur is not None and hasattr(cur, "icomp") and hasattr(cur, "jcomp")


# }}}


# {{{ integral fractional Laplacian, Riesz potential, and exterior weight


def _validate_fractional_dim(dim: int, operator_name: str) -> int:
    """Validate that *dim* is 1, 2, or 3 for fractional/Riesz operators."""
    if isinstance(dim, bool) or not isinstance(dim, int) or dim not in (1, 2, 3):
        raise ValueError(f"{operator_name} requires dimension 1, 2, or 3")
    return dim


def fractional_laplacian_constant(dim: int, s: float) -> float:
    r"""Return the normalization constant :math:`C_{d, s}` of :math:`(-\Delta)^s`.

    Evaluates

    .. math::

        C_{d, s} = \frac{2^{2s} \Gamma(d/2 + s)}{\pi^{d/2} |\Gamma(-s)|}
                 = \frac{2^{2s} s \, \Gamma(d/2 + s)}{\pi^{d/2} \Gamma(1 - s)}

    for :math:`d \in \{1, 2, 3\}` and :math:`0 < s < 1` via log-gamma arithmetic
    so both the :math:`s \to 0^+` and :math:`s \to 1^-` limits remain finite and
    accurate without touching the poles of :math:`\Gamma(-s)`.
    """
    dim = _validate_fractional_dim(dim, "fractional Laplacian")
    s_val = float(s)
    if not isfinite(s_val) or not 0.0 < s_val < 1.0:
        raise ValueError("fractional order s must lie strictly between 0 and 1")
    return exp(
        2.0 * s_val * log(2.0)
        + log(s_val)
        + lgamma(0.5 * dim + s_val)
        - 0.5 * dim * log(pi)
        - lgamma(1.0 - s_val)
    )


def riesz_potential_constant(dim: int, s: float) -> float:
    r"""Return the Riesz potential normalization constant :math:`\gamma_{d, 2s}`.

    Evaluates

    .. math::

        \gamma_{d, 2s} = \frac{\Gamma(d/2 - s)}{2^{2s} \pi^{d/2} \Gamma(s)}

    for :math:`d \in \{1, 2, 3\}` and :math:`0 < s < d/2`, corresponding to the
    inverse fractional Laplacian :math:`(-\Delta)^{-s}` with free-space kernel
    :math:`\gamma_{d, 2s} |x - y|^{-(d - 2s)}` and Fourier symbol
    :math:`|\xi|^{-2s}`. Guards the :math:`s \to 0^+` and :math:`s \to d/2^-`
    limits (including the 2D logarithmic pole at :math:`s = 1`).
    """
    dim = _validate_fractional_dim(dim, "Riesz potential")
    s_val = float(s)
    half_dim = 0.5 * dim
    if not isfinite(s_val) or not 0.0 < s_val < half_dim:
        raise ValueError(
            f"Riesz potential order s must satisfy 0 < s < {half_dim:g} "
            f"in {dim}D (got {s!r})"
        )
    return exp(
        lgamma(half_dim - s_val)
        - 2.0 * s_val * log(2.0)
        - half_dim * log(pi)
        - lgamma(s_val)
    )


class _FractionalOffDiagonalKernel(ExpressionKernel):
    """Off-diagonal kernel ``-C(d, s) |x - y|^{-(d + 2s)}`` for the fractional Laplacian."""

    @property
    def is_complex_valued(self):
        """Return ``False`` (the fractional Laplacian kernel is real-valued)."""
        return False


class FractionalLaplacianKernel(_FractionalOffDiagonalKernel):
    r"""Off-diagonal kernel of the integral fractional Laplacian :math:`(-\Delta)^s`.

    Represents :math:`G_{d, s}(x, y) = -C_{d, s} |x - y|^{-(d + 2s)}` for
    :math:`d \in \{1, 2, 3\}` and :math:`0 < s < 1`. Because the diagonal is
    hypersingular, near-field List 1 tables must come from a regularized
    builder such as :func:`~volumential.tables.table.fractional_cell_constant_table`
    with ``potential_kind=2`` and exterior normalizers from
    :class:`FractionalLaplacianExterior`.
    """

    init_arg_names = ("dim", "s")
    mapper_method = "map_expression_kernel"

    def __init__(self, dim: int, s: float):
        dim = _validate_fractional_dim(dim, "FractionalLaplacianKernel")
        s_val = float(s)
        constant = fractional_laplacian_constant(dim, s_val)
        d = make_sym_vector("d", dim)
        power = -(dim + 2.0 * s_val) / 2.0
        super().__init__(
            dim,
            expression=sum(x * x for x in d) ** power,
            global_scaling_const=-constant,
        )
        object.__setattr__(self, "s", s_val)

    def __getinitargs__(self):
        return (self.dim, self.s)

    def __repr__(self):
        return f"FractionalLaplacianKnl{self.dim}D(s={self.s!r})"


class RieszPotentialKernel(ExpressionKernel):
    r"""Weakly singular Riesz potential kernel for :math:`(-\Delta)^{-s}`.

    Represents :math:`I_{2s}(x, y) = \gamma_{d, 2s} |x - y|^{-(d - 2s)}` for
    :math:`d \in \{1, 2, 3\}` and :math:`0 < s < d/2`. Because :math:`d - 2s < d`,
    the self-interaction is weakly singular and integrable via Duffy radial
    quadrature in :class:`~volumential.tables.table.NearFieldInteractionTable`
    (for very small orders :math:`s \ll 0.1` where :math:`\rho^{2s - 1}`
    concentrates mass near :math:`\rho = 0`, build tables with
    ``radial_rule="adaptive"`` rather than the default fixed float64
    ``tanh-sinh-fast`` rule).
    """

    init_arg_names = ("dim", "s")
    mapper_method = "map_expression_kernel"

    def __init__(self, dim: int, s: float):
        dim = _validate_fractional_dim(dim, "RieszPotentialKernel")
        s_val = float(s)
        constant = riesz_potential_constant(dim, s_val)
        d = make_sym_vector("d", dim)
        power = -(dim - 2.0 * s_val) / 2.0
        super().__init__(
            dim,
            expression=sum(x * x for x in d) ** power,
            global_scaling_const=constant,
        )
        object.__setattr__(self, "s", s_val)

    @property
    def is_complex_valued(self):
        """Return ``False`` (the Riesz potential kernel is real-valued)."""
        return False

    def __getinitargs__(self):
        return (self.dim, self.s)

    def __repr__(self):
        return f"RieszPotentialKnl{self.dim}D(s={self.s!r})"


@dataclass(frozen=True)
class FractionalLaplacianExterior:
    r"""Exterior part of the standard operator with Fourier symbol `|xi|^(2s)`.

    For each target inside the box, compute the integral of
    `C(d,s) |x-y|^(-d-2s)` over its complement. This is the multiplier of
    the target value in the zero-extension correction.
    """

    s: float

    def __post_init__(self):
        if not isfinite(self.s) or not 0 < self.s < 1:
            raise ValueError("fractional order s must lie strictly between 0 and 1")

    def constant(self, dim: int) -> float:
        """Return the fractional Laplacian constant :math:`C_{d, s}` in *dim* dimensions."""
        return fractional_laplacian_constant(dim, self.s)

    def on_box(self, targets, extent):
        """Return one positive exterior multiplier for each row of *targets*."""
        targets = np.asarray(targets, dtype=np.float64)
        if targets.ndim != 2 or targets.shape[1] not in (1, 2, 3):
            raise ValueError("targets must have shape (n, d) with d = 1, 2 or 3")
        if not isfinite(extent) or extent <= 0:
            raise ValueError("the box extent must be positive and finite")
        if not np.all((targets > 0) & (targets < extent)):
            raise ValueError("all targets must be strictly inside the source box")

        dim = targets.shape[1]
        s = float(self.s)
        # Divergence theorem prefactor C(d, s) / (2s), evaluated stably via lgamma.
        constant = exp(
            (2.0 * s - 1.0) * log(2.0)
            + lgamma(0.5 * dim + s)
            - 0.5 * dim * log(pi)
            - lgamma(1.0 - s)
        )
        result = []
        for point in targets:
            # Divergence theorem with F(r) = r / |r|^(d+2s). On a face
            # r.n = h, the perpendicular target-to-face distance.
            total = 0.0
            for axis in range(dim):
                sides = [(v, extent - v) for i, v in enumerate(point) if i != axis]
                for h in (point[axis], extent - point[axis]):
                    if dim == 1:
                        total += h ** (-2 * s)
                    elif dim == 2:
                        for side in sides[0]:
                            total += h ** (-2 * s) * quad(
                                lambda theta: cos(theta) ** (2 * s),
                                0,
                                atan2(side, h),
                                epsabs=1e-13,
                                epsrel=1e-12,
                            )[0]
                    else:
                        # Split each quadrant of the rectangular face at
                        # its corner ray. The radial integral is analytic.
                        for a, b in product(*sides):
                            for width, length in ((a, b), (b, a)):

                                def radial(theta, width=width, height=h):
                                    ratio = width / (height * cos(theta))
                                    return -expm1(-(s + 0.5) * log1p(ratio**2))

                                total += (
                                    h ** (-2 * s)
                                    / (1 + 2 * s)
                                    * quad(
                                        radial,
                                        0,
                                        atan2(length, width),
                                        epsabs=1e-13,
                                        epsrel=1e-12,
                                    )[0]
                                )
            result.append(constant * total)
        return np.asarray(result)


# }}}
