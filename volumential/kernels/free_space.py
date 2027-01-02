# SPDX-License-Identifier: MIT
"""Free-space scalar components, helper kernels, and fractional exterior weights."""

from dataclasses import dataclass
from itertools import permutations, product
from math import atan2, cos, exp, expm1, isfinite, lgamma, log, log1p, pi
from typing import Any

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
        "volumential.kernels.free_space requires 'pymbolic' and 'sumpy'. "
        "Install volumential[bie] or volumential[inducer]."
    ) from exc


@dataclass(frozen=True, repr=False)
class _Component(ExpressionKernel):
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
    v = float(value)
    if not isfinite(v) or v <= 0:
        raise ValueError(f"{name} must be finite and positive")
    return v

def _r(dim):
    return pymbolic_real_norm_2(make_sym_vector("d", dim))

def _fixed(kernel, axes, **parameters):
    return _Component(
        kernel.dim, substitute(kernel.expression, **parameters),
        substitute(kernel.global_scaling_const, **parameters), axes,
    )

def _poisson_ratio(lame_lambda, mu):
    mu, lam = _positive(mu, "mu"), float(lame_lambda)
    if not isfinite(lam) or lam <= -2 * mu / 3:
        raise ValueError("Lamé parameters must give positive bulk modulus")
    return lam / (2 * (lam + mu))

def displacement_component(dim, i, j, mu, nu=None):
    """Stokeslet (*nu* is ``None``) or Kelvin displacement component ``(i, j)``."""
    from sumpy.kernel import ElasticityComponentKernel, StokesletComponentKernel

    k = (StokesletComponentKernel(dim, i, j) if nu is None
         else ElasticityComponentKernel(dim, i, j))
    return _fixed(k, (i, j), mu=mu, **({} if nu is None else {"nu": nu}))

def kelvin_displacement(dim, i, j, *, lame_lambda=1.0, mu=1.0):
    """Displacement component i for unit force j in full space (plane strain 2D)."""
    _axes(dim, (i, j))
    return displacement_component(dim, i, j, float(mu),
                                  _poisson_ratio(lame_lambda, mu))

def stokes_velocity(dim, i, j, *, mu=1.0):
    """Stokeslet velocity i for force j, with Sumpy's delta-source sign."""
    _axes(dim, (i, j))
    return displacement_component(dim, i, j, _positive(mu, "mu"))

def kelvin_stress(dim, i, j, k, *, lame_lambda=1.0, mu=1.0):
    """Cauchy stress (i,j) of displacement from force k."""
    nu = _poisson_ratio(lame_lambda, mu)
    sc = 1 / ((4 if dim == 2 else 8) * pi * (1 - nu))
    return _kelvin_stress_component(_axes(dim, (i, j, k)), dim, 1 - 2 * nu, sc)

def _kelvin_stress_component(axes, dim, lf, scale):
    i, j, k = axes
    d = make_sym_vector("d", dim)
    r = pymbolic_real_norm_2(d)
    lin = int(j == k) * d[i] + int(i == k) * d[j] - int(i == j) * d[k]
    ex = lf * lin / r**dim + dim * d[i] * d[j] * d[k] / r ** (dim + 2)
    return _Component(dim, ex, scale, axes)

def _is_component(kernel, n_axes):
    return (
        type(kernel) is _Component and kernel.dim in (2, 3)
        and len(kernel.tensor_axes) == n_axes
        and all(type(i) is int and 0 <= i < kernel.dim for i in kernel.tensor_axes)
    )

class _FloatCollector(WalkMapper):
    found: list[float]

    def post_visit(self, expr):
        if isinstance(expr, float):
            self.found.append(expr)

def _floats(expr):
    c = _FloatCollector()
    c.found = []
    c(expr)
    return c.found

def kelvin_stress_constants(kernel):
    """Return ``(1 - 2*nu, scale)`` of :func:`kelvin_stress`, else *None*."""
    sc = getattr(kernel, "global_scaling_const", None)
    if not _is_component(kernel, 3) or type(sc) is not float or not sc > 0:
        return None
    dim, fs = kernel.dim, 2 / ((4 if kernel.dim == 2 else 8) * pi * sc) - 1
    for f in (*_floats(kernel.expression), fs):
        if abs(f - fs) < 1e-13 * (1 + abs(fs)) and (
            kernel == _kelvin_stress_component(kernel.tensor_axes, dim, f, sc)
        ):
            return f, sc
    return None

def swap_stress_axes(kernel, axes):
    """Return :func:`kelvin_stress` *kernel* rebuilt with *axes*."""
    if (cs := kelvin_stress_constants(kernel)) is None:
        raise ValueError(f"{kernel} is not a component of the Kelvin stress")
    return _kelvin_stress_component(_axes(kernel.dim, axes), kernel.dim, *cs)

def displacement_component_constants(kernel):
    """Return ``(mu,)`` or ``(mu, nu)`` for Stokes/Kelvin, else *None*."""
    if not _is_component(kernel, 2):
        return None
    found = _floats(kernel.global_scaling_const)
    for cs in permutations(found) if len(found) in (1, 2) else ():
        if kernel == displacement_component(kernel.dim, *kernel.tensor_axes, *cs):
            return cs
    return None

def stokes_pressure(dim, j):
    """Stokeslet pressure for force j."""
    from sumpy.kernel import AxisTargetDerivative, LaplaceKernel

    return AxisTargetDerivative(_axes(dim, (j,))[0], LaplaceKernel(dim))

def stokes_stress(dim, i, j, k):
    """Cauchy stress (i,j) for unit force k."""
    from sumpy.kernel import StressletComponentKernel

    return _fixed(StressletComponentKernel(dim, i, j, k), _axes(dim, (i, j, k)))

def _cross_axis(i, j):
    _axes(3, (i, j))
    return (0, 0) if i == j else (3 - i - j,
                                  1 if (i, j) in ((0, 1), (1, 2), (2, 0)) else -1)

def biot_savart(i, j):
    """3D velocity i from vorticity/current j, for unit coupling."""
    ax, sgn = _cross_axis(i, j)
    d = make_sym_vector("d", 3)
    ex = sgn * d[ax] / pymbolic_real_norm_2(d) ** 3 if sgn else 0
    return _Component(3, ex, 1 / (4 * pi), (ax,) if sgn else ())

def _r_power_log_r(r, power):
    return (r**power) * var("log")(r + 1.0e-300)

def distance_power(dim, power, *, logarithm=False):
    """Return ``r**power`` or ``r**power * log(r)`` for integer ``power > -dim``."""
    _axes(dim, ())
    if type(power) is not int or power <= -dim:
        raise ValueError(f"power must be an integer above {-dim}, got {power!r}")
    d = make_sym_vector("d", dim)
    ex = (
        _r_power_log_r(pymbolic_real_norm_2(d), power) if logarithm
        else pymbolic_real_norm_2(d) ** power if power % 2
        else (sum(x * x for x in d) ** (power // 2) if power else 1)
    )
    return _Component(dim, ex, 1, ())

def radial_basis(dim, family, *, epsilon=1.0):
    """Real Gaussian, multiquadric, inverse multiquadric or thin-plate spline."""
    _axes(dim, ())
    er = _positive(epsilon, "epsilon") * _r(dim)
    er2 = er * er
    exprs = {
        "gaussian": var("exp")(-er2), "multiquadric": var("sqrt")(1 + er2),
        "inverse-multiquadric": 1 / var("sqrt")(1 + er2),
        "thin-plate-spline": _r_power_log_r(er, 2),
    }
    if family not in exprs:
        raise ValueError(f"unknown radial basis {family!r}")
    return _Component(dim, exprs[family], 1, ())

def sum_of_gaussians(dim, weights, exponents):
    """Real sum of weight * exp(-exponent * r**2), with positive exponents."""
    _axes(dim, ())
    r2 = sum(x * x for x in make_sym_vector("d", dim))
    pairs = list(zip(weights, exponents, strict=True))
    if not pairs or any(not isfinite(w) for w, _ in pairs):
        raise ValueError("need at least one Gaussian term with finite weights")
    ex = sum(float(w) * var("exp")(-_positive(e, "exponent") * r2) for w, e in pairs)
    return _Component(dim, ex, 1, ())

def maxwell_vector_potential(i, j, *, wave_number):
    """3D outgoing Helmholtz single-layer block G_k times the identity."""
    _axes(3, (i, j))
    k = complex(wave_number)
    if not (isfinite(k.real) and isfinite(k.imag) and k.imag >= 0):
        raise ValueError("wave number must be finite with nonnegative imag part")
    r = _r(3)
    return _Component(3, var("exp")(1j * k * r) / r if i == j else 0,
                      1 / (4 * pi), (), True)

def maxwell_wave_number(kernel):
    """Return wave number of diagonal :func:`maxwell_vector_potential`, else None."""
    if type(kernel) is not _Component or kernel.dim != 3 or kernel.tensor_axes:
        return None
    try:
        params: Any = getattr(getattr(kernel.expression, "numerator", None),
                              "parameters", None)
        (ea,) = params
        rt = complex(ea.children[0])
        k = complex(rt.imag, -rt.real)
        if kernel == maxwell_vector_potential(0, 0, wave_number=k):
            return k
    except (AttributeError, TypeError, ValueError, IndexError):
        pass
    return None

def maxwell_curl(i, j, *, wave_number):
    """3D component of curl_x (G_k e_j) away from the point source."""
    ax, sgn = _cross_axis(i, j)
    sc_ex: Any = maxwell_vector_potential(j, j, wave_number=wave_number).expression
    k, d = complex(wave_number), make_sym_vector("d", 3)
    r = pymbolic_real_norm_2(d)
    ex = -sgn * sc_ex * (1j * k * r - 1) * d[ax] / r**2 if sgn else 0
    return _Component(3, ex, 1 / (4 * pi), (ax,) if sgn else (), True)

class _ExprKernel(ExpressionKernel):
    init_arg_names: tuple[str, ...] = ()
    mapper_method, _complex = "map_expression_kernel", False

    @property
    def is_complex_valued(self):
        """Return whether this kernel is complex-valued."""
        return self._complex

    def __getinitargs__(self):
        return tuple(getattr(self, a) for a in self.init_arg_names)

class ConstantKernel(_ExprKernel):
    """Constant unit kernel ``G(x, y) = 1`` for testing and integration checks."""

    init_arg_names, has_efficient_scale_adjustment = ("dim",), True

    def __init__(self, dim: Any = None):
        super().__init__(dim, expression=1, global_scaling_const=1)

    def adjust_for_kernel_scaling(self, expr, rscale, nderivatives):
        """Divide *expr* by *rscale*."""
        del nderivatives
        return expr / rscale

    def __repr__(self):
        return f"CstKnl{self.dim}D"

def _extract_cahn_hilliard_coefficients(ch_kwargs, where):
    if not ch_kwargs:
        return None
    hb, hc = "b" in ch_kwargs, "c" in ch_kwargs
    if hb != hc or (not hb and "approx_at_origin" in ch_kwargs):
        raise TypeError(f"Cahn-Hilliard requires both b and c together ({where})")
    if ch_kwargs.get("approx_at_origin", False):
        raise TypeError(f"approx_at_origin unsupported for Cahn-Hilliard ({where})")
    b, c = complex(ch_kwargs["b"]), complex(ch_kwargs["c"])
    if not (np.isfinite(b) and np.isfinite(c)):
        raise ValueError("Cahn-Hilliard b and c must be finite")
    return b, c

class CahnHilliardKernel(_ExprKernel):
    r"""2D factorized Cahn-Hilliard kernel in Hankel form."""

    init_arg_names, _apply_laplacian, _complex = ("dim", "b", "c"), False, True
    b: complex
    c: complex

    def __init__(self, dim: int | None = None, b: complex = 0j, c: complex = 0j):
        if dim != 2:
            raise NotImplementedError("CahnHilliardKernel is 2D-only")
        rts = np.roots(np.array([1.0, -b, c], dtype=np.complex128))
        l1, l2 = sorted((np.lib.scimath.sqrt(r) for r in rts), key=abs, reverse=True)
        if abs(l1**2 - l2**2) < 1e-15:
            raise ValueError("degenerate Cahn-Hilliard coefficients")
        r, h1 = pymbolic_real_norm_2(make_sym_vector("d", dim)), var("hankel_1")
        t1, t2 = h1(0, var("I") * l1 * r), h1(0, var("I") * l2 * r)
        ex = (l1**2 * t1 - l2**2 * t2) if self._apply_laplacian else (t1 - t2)
        super().__init__(dim, expression=(-var("I") / (4 * (l1**2 - l2**2))) * ex,
                         global_scaling_const=1)
        object.__setattr__(self, "b", b)
        object.__setattr__(self, "c", c)

    def prepare_loopy_kernel(self, loopy_knl):
        """Register sumpy's Bessel callables on *loopy_knl*."""
        from sumpy.codegen import register_bessel_callables

        return register_bessel_callables(loopy_knl)

    def __repr__(self):
        mid = "Laplacian" if self._apply_laplacian else ""
        return f"CahnHilliard{mid}Knl{self.dim}D(b={self.b}, c={self.c})"

class _CahnHilliardLaplacianKernel(CahnHilliardKernel):
    _apply_laplacian = True

def _uses_screened_derivative_table(sumpy_knl):
    from sumpy.kernel import HelmholtzKernel, YukawaKernel

    return (
        getattr(sumpy_knl, "dim", None) == 2 and hasattr(sumpy_knl, "inner_kernel")
        and isinstance(sumpy_knl.get_base_kernel(),
                       (HelmholtzKernel, YukawaKernel, CahnHilliardKernel))
    )

def _uses_tensor_component_symmetry(sumpy_knl):
    cur = sumpy_knl
    while cur is not None and hasattr(cur, "inner_kernel"):
        cur = cur.inner_kernel
    return cur is not None and hasattr(cur, "icomp") and hasattr(cur, "jcomp")

def _val_fdim(dim: int, op: str) -> int:
    if isinstance(dim, bool) or not isinstance(dim, int) or dim not in (1, 2, 3):
        raise ValueError(f"{op} requires dimension 1, 2, or 3")
    return dim

def fractional_laplacian_constant(dim: int, s: float) -> float:
    r"""Return normalization :math:`C_{d, s}` of :math:`(-\Delta)^s`."""
    dim, sv = _val_fdim(dim, "fractional Laplacian"), float(s)
    if not isfinite(sv) or not 0.0 < sv < 1.0:
        raise ValueError("fractional order s must lie strictly between 0 and 1")
    return exp(2.0 * sv * log(2.0) + log(sv) + lgamma(0.5 * dim + sv)
               - 0.5 * dim * log(pi) - lgamma(1.0 - sv))

def riesz_potential_constant(dim: int, s: float) -> float:
    r"""Return Riesz potential normalization :math:`\gamma_{d, 2s}` via log-gamma."""
    dim, sv, hd = _val_fdim(dim, "Riesz potential"), float(s), 0.5 * dim
    if not isfinite(sv) or not 0.0 < sv < hd:
        raise ValueError(f"Riesz potential order s must be in (0, {hd:g})")
    return exp(lgamma(hd - sv) - 2.0 * sv * log(2.0) - hd * log(pi) - lgamma(sv))

class _PowerKernel(_ExprKernel):
    init_arg_names, _repr_prefix, _sign = ("dim", "s"), "", 1
    s: float

    def __init__(self, dim: int, s: float):
        dim, sv = _val_fdim(dim, type(self).__name__), float(s)
        c = (riesz_potential_constant(dim, sv) if self._sign > 0
             else fractional_laplacian_constant(dim, sv))
        d = make_sym_vector("d", dim)
        pw = -(dim - 2.0 * self._sign * sv) / 2.0
        super().__init__(dim, expression=sum(x * x for x in d) ** pw,
                         global_scaling_const=self._sign * c)
        object.__setattr__(self, "s", sv)

    def __repr__(self):
        return f"{self._repr_prefix}{self.dim}D(s={self.s!r})"

class _FractionalOffDiagonalKernel(_PowerKernel):
    _sign = -1

class FractionalLaplacianKernel(_FractionalOffDiagonalKernel):
    r"""Off-diagonal kernel :math:`-C_{d, s}|x - y|^{-(d + 2s)}`."""

    _repr_prefix = "FractionalLaplacianKnl"

class RieszPotentialKernel(_PowerKernel):
    r"""Weakly singular Riesz potential :math:`\gamma_{d, 2s}|x - y|^{-(d - 2s)}`."""

    _repr_prefix = "RieszPotentialKnl"

@dataclass(frozen=True)
class FractionalLaplacianExterior:
    r"""Exterior part of :math:`(-\Delta)^s` with symbol :math:`|\xi|^{2s}`."""

    s: float

    def __post_init__(self):
        if not isfinite(self.s) or not 0 < self.s < 1:
            raise ValueError("fractional order s must lie strictly between 0 and 1")

    def constant(self, dim: int) -> float:
        """Return the fractional Laplacian constant :math:`C_{d, s}`."""
        return fractional_laplacian_constant(dim, self.s)

    def on_box(self, targets, extent):
        """Return one positive exterior multiplier for each row of *targets*."""
        t = np.asarray(targets, dtype=np.float64)
        if t.ndim != 2 or t.shape[1] not in (1, 2, 3):
            raise ValueError("targets must have shape (n, d) with d = 1, 2 or 3")
        if not isfinite(extent) or extent <= 0:
            raise ValueError("the box extent must be positive and finite")
        if not np.all((t > 0) & (t < extent)):
            raise ValueError("all targets must be strictly inside the source box")
        dim, s = t.shape[1], float(self.s)
        c = self.constant(dim) / (2.0 * s)
        def _q(fn, hi):
            return quad(fn, 0, hi, epsabs=1e-13, epsrel=1e-12)[0]
        def _face(h, sides):
            hp = h ** (-2 * s)
            if dim == 1:
                return hp
            if dim == 2:
                return hp * sum(_q(lambda a: cos(a) ** (2 * s), atan2(sd, h))
                                for sd in sides[0])
            return (hp / (1 + 2 * s)) * sum(
                _q(lambda a, w=w: -expm1(-(s + 0.5) * log1p((w / (h * cos(a)))**2)),
                   atan2(ln, w))
                for u, v in product(*sides) for w, ln in ((u, v), (v, u))
            )
        return np.asarray([c * sum(
            _face(h, [(v, extent - v) for i, v in enumerate(pt) if i != ax])
            for ax in range(dim) for h in (pt[ax], extent - pt[ax])
        ) for pt in t])
