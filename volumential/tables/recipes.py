# SPDX-License-Identifier: MIT
"""Near-field tables assembled from tables of other kernels.

A *recipe* writes a kernel as a linear combination of kernels whose tables an
accurate builder already makes: a list of ``(coefficient, base)`` terms.  The
composite table is that combination of the base tables' entries, evaluated at
the composite kernel's own symmetry representatives.  Nothing is integrated.

Recipes in this module, with ``d`` the target minus the source and ``T[Da]``
the table of the target derivative along axis ``a``:

* Laplace or biharmonic source derivative along axis ``a`` (2D and 3D):
  ``-T[Da]``;
* Laplace or biharmonic directional source derivative along a constant vector
  ``n`` (2D and 3D): ``-sum_a n[a] T[Da]``, *n* used as given, not
  normalized;
* Biot-Savart component ``(i, j)`` (3D): with ``(e_j x d)_i = s d[k]``, the
  kernel is ``s d[k] / (4 pi r^3)`` and the table ``-s T[Dk]`` with ``T`` the
  Laplace tables; the diagonal components are zero;
* Stokeslet component ``(i, j)`` (2D and 3D), with ``T[Dij]`` the table of the
  biharmonic's second derivative, ``T`` the Laplace table and ``M`` the mode
  integrals:
  ``-(delta_ij T + T[Dij]) / mu``, plus ``delta_ij M / (8 pi mu)`` in 2D;
* Kelvin displacement component ``(i, j)`` (2D plane strain and 3D): with
  ``a = 1 / (2 (1 - nu))``, ``-(delta_ij T + a T[Dij]) / mu``, plus
  ``a delta_ij M / (8 pi mu)`` in 2D; at ``nu = 1/2`` the Stokeslet;
* their first derivatives (2D and 3D): the target derivative along axis ``k``
  is ``-(delta_ij T[Dk] + a T[Dijk]) / mu`` with ``T[Dijk]`` the table of the
  biharmonic's third derivative, and the source derivative is minus that;
* stresslet component ``(i, j, k)`` (2D and 3D):
  ``-2 T[Dijk] - delta_ij T[Dk] - delta_ik T[Dj] - delta_jk T[Di]``;
* Kelvin stress component ``(i, j)`` for the force ``k`` (2D plane strain and
  3D): ``-2 a T[Dijk] - 2 a nu delta_ij T[Dk] - delta_ik T[Dj] - delta_jk
  T[Di]``; at ``nu = 1/2`` the stresslet;
* second and third derivatives of the biharmonic kernel along axes, each in the
  target or the source (2D and 3D): plus or minus the table of the target
  derivative along the same axes in increasing order;
* the constant kernel (1D, 2D and 3D): the integrals of the source modes.

A base is named by its ``kernel_type`` in the table manager.  The base
``"Constant"`` (:data:`MOMENT_BASE`) needs no table: its entries are the
integrals of the source modes, which are products of Gauss weights.  It may
appear in any recipe, beside the others.

The table manager's automatic builder uses a recipe when it builds every base
by the identity builder at the requested order
(:meth:`~volumential.tables.cache.NearFieldInteractionTableManager.get_table`).
To add a recipe, write a function from a kernel to a :class:`KernelRecipe` and
list it in ``_RECIPE_FINDERS``.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from functools import lru_cache, reduce
from itertools import permutations, product
from typing import TYPE_CHECKING, Any

import numpy as np


if TYPE_CHECKING:
    from volumential.tables.identity.routes import IdentityBuildConfig
    from volumential.tables.table import NearFieldInteractionTable


__all__ = [
    "MOMENT_BASE",
    "RECIPE_REVISION",
    "KernelRecipe",
    "RecipeTerm",
    "assemble_recipe_table",
    "build_recipe_table",
    "find_recipe",
    "kernel_arguments_from_options",
    "ordered_tensor_component",
    "recipe_argument_names",
    "source_direction_argument_names",
    "source_direction_from_options",
]

#: Revision of the recipes; recorded in the provenance of every table.
RECIPE_REVISION = 1

#: The base whose entries are the integrals of the source modes.
MOMENT_BASE = "Constant"

_TARGET_DERIVATIVE_SUFFIXES = ("Dx", "Dy", "Dz")

#: Entries combined at a time where a base table has other representatives.
_CHUNK_ENTRIES = 1 << 20

#: Largest difference, relative to the direction's largest component, between
#: a direction and its image under a transform the table symmetry test accepts.
_DIRECTION_SYMMETRY_TOL = 1.0e-14


@dataclass(frozen=True)
class RecipeTerm:
    """One term of a recipe: *coefficient* times the table of *base*."""

    coefficient: float
    base: str


@dataclass(frozen=True)
class KernelRecipe:
    """A kernel's table as a linear combination of base tables.

    :attr name: the recipe's name, recorded in the provenance.
    :attr dim: the spatial dimension.
    :attr terms: the terms; an empty tuple is the zero kernel.
    :attr source_direction: the constant source direction the table is for,
        or *None* for a kernel without one.
    :attr parameters: names and values of the kernel's material constants.
    """

    name: str
    dim: int
    terms: tuple[RecipeTerm, ...]
    source_direction: tuple[float, ...] | None = None
    parameters: tuple[tuple[str, float], ...] = ()

    @property
    def base_tables(self) -> tuple[str, ...]:
        """Names of the bases that need a table, all but :data:`MOMENT_BASE`."""
        return tuple(dict.fromkeys(
            term.base for term in self.terms if term.base != MOMENT_BASE))

    @property
    def expression(self) -> str:
        """The combination as text, such as ``"-1.0*Laplace-Dx"``.

        Recorded in the provenance, where it tells the tables of two kernels
        apart.
        """
        return " + ".join(
            f"{term.coefficient!r}*{term.base}" for term in self.terms) or "0"


# {{{ source directions


def _derivative_family(kernel: Any, wrapper: type) -> str | None:
    """``"Laplace"`` or ``"Biharmonic"`` for *wrapper* around it, else *None*."""
    from sumpy.kernel import BiharmonicKernel, LaplaceKernel

    if type(kernel) is not wrapper or kernel.dim not in (2, 3):
        return None
    inner = type(kernel.inner_kernel)
    return {LaplaceKernel: "Laplace", BiharmonicKernel: "Biharmonic"}.get(inner)


def _directional_family(kernel: Any) -> str | None:
    from sumpy.kernel import DirectionalSourceDerivative

    return _derivative_family(kernel, DirectionalSourceDerivative)


def source_direction_argument_names(kernel: Any) -> tuple[str, ...]:
    """The kernel arguments that give *kernel*'s source direction.

    The vector's name, then one name per component, the two spellings a
    Duffy build accepts.  Empty for a kernel whose recipe has no direction.
    """
    if _directional_family(kernel) is None:
        return ()
    name = str(kernel.dir_vec_name)
    return (name, *(f"{name}{axis}" for axis in range(kernel.dim)))


def _as_direction(value: Any, dim: int) -> tuple[float, ...] | None:
    try:
        vec = np.asarray(value)
        if vec.size != dim:
            return None
        if np.iscomplexobj(vec):
            if np.any(np.imag(vec)):
                return None
            vec = np.real(vec)
        vec = vec.astype(np.float64).ravel()
    except (TypeError, ValueError):
        return None
    return tuple(vec.tolist()) if np.all(np.isfinite(vec)) else None


def _scalar_component(value: Any) -> Any:
    """*value*, or the entry of a one-entry array, as a Duffy build takes it."""
    if isinstance(value, np.ndarray) and value.size == 1:
        return value.item()
    return value


def _table_symmetry_is_exact(direction: tuple[float, ...]) -> bool:
    """Whether the symmetries a table assumes for *direction* are its own.

    The table class compares a direction with its images by
    :func:`numpy.allclose`, whose tolerances also accept a direction that is
    only nearly symmetric, or tiny.  Such a table would store too few entries.
    """
    vec = np.asarray(direction)
    tol = _DIRECTION_SYMMETRY_TOL * float(np.max(np.abs(vec)))
    for signs in product((-1.0, 1.0), repeat=vec.size):
        for perm in permutations(range(vec.size)):
            image = (vec * np.asarray(signs))[list(perm)]
            for target in (vec, -vec):
                gap = float(np.max(np.abs(image - target)))
                if gap > tol and np.allclose(image, target):
                    return False
    return True


def source_direction_from_options(
    kernel: Any, options: Mapping[str, Any]
) -> tuple[float, ...] | None:
    """The constant source direction a table request gives for *kernel*.

    :arg options: the request's options: ``symmetry_source_direction``, and
        the kernel arguments :func:`source_direction_argument_names` lists,
        given directly or in ``kernel_extra_kwargs``.
    :returns: the direction, or *None* if the request gives none, gives one
        that is not a real vector of *kernel*'s dimension, or gives several
        that differ.
    """
    names = source_direction_argument_names(kernel)
    if not names:
        return None
    extra = options.get("kernel_extra_kwargs") or {}
    given: list[Any] = []
    if options.get("symmetry_source_direction") is not None:
        given.append(options["symmetry_source_direction"])
    for source in (options, extra):
        if source.get(names[0]) is not None:
            given.append(source[names[0]])
        components = [source.get(name) for name in names[1:]]
        if any(value is not None for value in components):
            if any(value is None for value in components):
                return None
            given.append([_scalar_component(value) for value in components])
    directions = {_as_direction(value, kernel.dim) for value in given}
    return directions.pop() if len(directions) == 1 else None


# }}}


# {{{ Stokeslet, Kelvin and stress components


@dataclass(frozen=True)
class _TensorComponent:
    """A component of the Stokeslet, or of the Kelvin displacement.

    The names are those of the kernel's arguments for its viscosity (shear
    modulus) and Poisson's ratio, *None* where the family has no such constant
    or *values* gives it.
    """

    family: str
    dim: int
    axes: tuple[int, int]
    argument_names: tuple[str, ...] = ()
    values: tuple[float, ...] | None = None


def _sumpy_component_class(name: str) -> type | None:
    """Sumpy's class of the scalar components of the tensor kernel *name*.

    Newer versions call it ``<name>ComponentKernel`` and keep
    ``<name>Kernel`` as a deprecated alias; older ones only have the latter.
    Looked up in the module's namespace, which holds no alias.
    """
    import sumpy.kernel as sk

    found = vars(sk).get(f"{name}ComponentKernel") or vars(sk).get(f"{name}Kernel")
    return found if isinstance(found, type) else None


def _tensor_component(kernel: Any) -> _TensorComponent | None:
    """What component *kernel* is, or *None* if it is of neither tensor."""
    from volumential.kernels.free_space import displacement_component_constants

    for sumpy_name, family in (("Stokeslet", "stokeslet"),
                               ("Elasticity", "kelvin-displacement")):
        if type(kernel) is not _sumpy_component_class(sumpy_name):
            continue
        dim, i, j = kernel.dim, kernel.icomp, kernel.jcomp
        names = [kernel.viscosity_mu_name]
        if family != "stokeslet":
            names.append(kernel.poisson_ratio_name)
        if (dim not in (2, 3) or i not in range(dim) or j not in range(dim)
                or len(set(names)) < len(names)
                or kernel != type(kernel)(dim, i, j, *names)):
            return None
        return _TensorComponent(
            family, int(dim), (int(i), int(j)), tuple(map(str, names)))
    constants = displacement_component_constants(kernel)
    if constants is None:
        return None
    return _TensorComponent(
        "stokeslet" if len(constants) == 1 else "kelvin-displacement",
        int(kernel.dim), kernel.tensor_axes, values=constants)


def _differentiated_component(
    kernel: Any
) -> tuple[int, int, _TensorComponent] | None:
    """``(sign, axis, component)`` of a first derivative of a tensor component.

    The kernel is *sign* times the target derivative along *axis* of the
    Stokeslet or Kelvin displacement component.
    """
    from sumpy.kernel import AxisSourceDerivative, AxisTargetDerivative

    sign = {AxisTargetDerivative: 1, AxisSourceDerivative: -1}.get(type(kernel))
    if sign is None:
        return None
    component = _tensor_component(kernel.inner_kernel)
    if component is None or kernel.axis not in range(component.dim):
        return None
    return sign, int(kernel.axis), component


@dataclass(frozen=True)
class _StressComponent:
    """A component of the stresslet, or of the Kelvin stress.

    It is ``sign / (4 (dim - 1) pi (1 - nu))`` times ``(1 - 2 nu) (delta_jk d_i +
    delta_ik d_j - delta_ij d_k) / r^dim + cubic d_i d_j d_k / r^(dim + 2)``,
    with ``nu = 1/2`` for the stresslet and *cubic* equal to *dim* but in a sumpy
    version noted in :func:`_sumpy_stress_constants`.
    """

    family: str
    dim: int
    axes: tuple[int, int, int]
    #: the viscosity's (shear modulus') and Poisson's ratio's argument names; the
    #: first is an argument of sumpy's kernels that their value does not depend on
    argument_names: tuple[str, ...] = ()
    #: Poisson's ratio where the kernel has it built in
    value: float | None = None
    sign: int = 1
    cubic: int = 0


@lru_cache(maxsize=64)
def _sumpy_stress_constants(
    kernel_class: type, dim: int, axes: tuple[int, int, int]
) -> tuple[int, int] | None:
    """*sign* and *cubic* of :class:`_StressComponent` for sumpy's elastic stress.

    Read off the kernel's values: sumpy has changed the overall sign, and some
    versions have 3 for *cubic* in 2D, where the stress of the displacement has
    2.  *None* where neither fits.
    """
    from volumential.tables.table import sumpy_kernel_to_lambda

    kernel = kernel_class(dim, *axes)
    points = np.array([[0.7, -0.4, 0.55], [-0.35, -0.8, 0.6], [0.5, 0.9, 0.25]])
    points = points[:, :dim]
    r = np.sqrt(np.sum(points**2, axis=1))
    i, j, k = axes
    linear = ((j == k) * points[:, i] + (i == k) * points[:, j]
              - (i == j) * points[:, k]) / r**dim
    cube = np.prod(points[:, list(axes)], axis=1) / r**(dim + 2)
    fits = set(product((1, -1), {dim, 3}))
    for nu in (0.3, 0.125):
        got = np.array([
            float(sumpy_kernel_to_lambda(kernel, parameter_values={
                kernel.viscosity_mu_name: 1.75, kernel.poisson_ratio_name: nu})(*x))
            for x in points])
        scale = 1.0 / (4.0 * (dim - 1) * math.pi * (1.0 - nu))
        fits = {(sign, cubic) for sign, cubic in fits if np.allclose(
            got, sign * scale * ((1.0 - 2.0 * nu) * linear + cubic * cube),
            rtol=1e-12, atol=0.0)}
    return fits.pop() if len(fits) == 1 else None


def _stress_component(kernel: Any) -> _StressComponent | None:
    """What stress component *kernel* is, or *None* if it is of neither tensor."""
    from volumential.kernels.free_space import (
        _is_component,
        kelvin_stress_constants,
        stokes_stress,
    )

    for sumpy_name, family in (("Stresslet", "stresslet"),
                               ("ElasticityStress", "kelvin-stress")):
        kernel_class = _sumpy_component_class(sumpy_name)
        if kernel_class is None or type(kernel) is not kernel_class:
            continue
        dim, axes = kernel.dim, (kernel.icomp, kernel.jcomp, kernel.kcomp)
        names = [kernel.viscosity_mu_name]
        if family != "stresslet":
            names.append(kernel.poisson_ratio_name)
        if (dim not in (2, 3) or any(a not in range(dim) for a in axes)
                or len(set(names)) < len(names)
                or kernel != kernel_class(dim, *axes, *names)):
            return None
        axes = (int(axes[0]), int(axes[1]), int(axes[2]))
        argument_names = tuple(map(str, names))
        if family == "stresslet":
            return _StressComponent(
                family, int(dim), axes, argument_names, value=0.5, cubic=int(dim))
        constants = _sumpy_stress_constants(kernel_class, int(dim), axes)
        if constants is None:
            return None
        return _StressComponent(family, int(dim), axes, argument_names,
                                sign=constants[0], cubic=constants[1])
    if not _is_component(kernel, 3):
        return None
    dim, axes = int(kernel.dim), kernel.tensor_axes
    if kernel == stokes_stress(dim, *axes):
        return _StressComponent("stresslet", dim, axes, value=0.5, cubic=dim)
    constants = kelvin_stress_constants(kernel)
    if constants is None:
        return None
    return _StressComponent(
        "kelvin-stress", dim, axes, value=(1.0 - constants[0]) / 2.0, cubic=dim)


def _biharmonic_derivative(kernel: Any) -> tuple[int, int, tuple[int, ...]] | None:
    """``(dim, sign, axes)`` of a second or third derivative of the biharmonic.

    The kernel is *sign* times the target derivative along *axes*, outermost
    first.
    """
    from sumpy.kernel import (
        AxisSourceDerivative,
        AxisTargetDerivative,
        BiharmonicKernel,
    )

    signs = {AxisTargetDerivative: 1, AxisSourceDerivative: -1}
    sign, axes, inner = 1, [], kernel
    while type(inner) in signs:
        sign *= signs[type(inner)]
        axes.append(inner.axis)
        inner = inner.inner_kernel
    if (type(inner) is not BiharmonicKernel or inner.dim not in (2, 3)
            or len(axes) not in (2, 3)
            or any(axis not in range(inner.dim) for axis in axes)):
        return None
    return int(inner.dim), sign, tuple(map(int, axes))


def _ordered_stress_component(kernel: Any, component: _StressComponent) -> Any:
    from volumential.kernels.free_space import stokes_stress, swap_stress_axes

    i, j, k = component.axes
    # the stresslet is symmetric in all three, the Kelvin stress in the first two
    axes = (tuple(sorted(component.axes)) if component.family == "stresslet"
            else (min(i, j), max(i, j), k))
    if axes == component.axes:
        return kernel
    if component.argument_names:
        return type(kernel)(component.dim, *axes, *component.argument_names)
    if component.family == "stresslet":
        return stokes_stress(component.dim, *axes)
    return swap_stress_axes(kernel, axes)


def ordered_tensor_component(kernel: Any) -> Any:
    """The component equal to *kernel* whose axes are in increasing order.

    The Stokeslet and the Kelvin displacement are symmetric, so component ``(j,
    i)`` is the same function as ``(i, j)`` and has the same table, and so are
    their derivatives.  The stresslet is symmetric in its three axes, and the
    Kelvin stress in the first two.  The target derivatives of the biharmonic
    kernel along two or three axes do not depend on their order.  Any other
    kernel is returned as it is.
    """
    component = _tensor_component(kernel)
    if component is not None:
        if component.axes[0] <= component.axes[1]:
            return kernel
        j, i = component.axes
        if component.values is None:
            return type(kernel)(component.dim, i, j, *component.argument_names)
        from volumential.kernels.free_space import displacement_component

        return displacement_component(component.dim, i, j, *component.values)
    if _differentiated_component(kernel) is not None:
        inner = ordered_tensor_component(kernel.inner_kernel)
        return (kernel if inner is kernel.inner_kernel
                else type(kernel)(kernel.axis, inner))
    stress = _stress_component(kernel)
    if stress is not None:
        return _ordered_stress_component(kernel, stress)
    derivative = _biharmonic_derivative(kernel)
    if derivative is not None:
        dim, _, axes = derivative
        if kernel == _biharmonic_target_derivative(dim, axes):
            return _biharmonic_target_derivative(dim, sorted(axes))
    return kernel


def _biharmonic_target_derivative(dim: int, axes: Sequence[int]) -> Any:
    from sumpy.kernel import AxisTargetDerivative, BiharmonicKernel

    kernel = BiharmonicKernel(dim)
    for axis in reversed(axes):
        kernel = AxisTargetDerivative(axis, kernel)
    return kernel


def _material_argument_names(kernel: Any) -> tuple[str, ...]:
    """The argument names of a tensor or stress component, or of a derivative."""
    component: _TensorComponent | _StressComponent | None = _tensor_component(kernel)
    if component is None:
        differentiated = _differentiated_component(kernel)
        component = (_stress_component(kernel) if differentiated is None
                     else differentiated[2])
    return () if component is None else component.argument_names


def recipe_argument_names(kernel: Any) -> tuple[str, ...]:
    """The kernel arguments that a recipe for *kernel* accounts for.

    Those of :func:`source_direction_argument_names`, or the viscosity and
    Poisson's ratio of a sumpy component of the Stokeslet, the elastic
    displacement, one of their first derivatives, or a stress.  The stresses
    have a viscosity argument on which they do not depend.  Empty for any other
    kernel.
    """
    return (_material_argument_names(kernel)
            or source_direction_argument_names(kernel))


def kernel_arguments_from_options(
    kernel: Any, options: Mapping[str, Any]
) -> dict[str, float]:
    """The material constants a table request gives for *kernel*.

    :arg options: the request's options; a constant is given directly or in
        ``kernel_extra_kwargs``.
    :returns: the constants that are real numbers, by argument name.  One
        that is complex, symbolic or an array, or given twice with different
        values, is left out, and :func:`find_recipe` then has no recipe.
    """
    from volumential.tables.windowed_rke import scalar_kernel_parameter

    extra = options.get("kernel_extra_kwargs") or {}
    if not isinstance(extra, Mapping):
        return {}
    out = {}
    for name in _material_argument_names(kernel):
        given = {scalar_kernel_parameter(source[name]) for source in (options, extra)
                 if source.get(name) is not None}
        value = given.pop() if len(given) == 1 else None
        if isinstance(value, float):
            out[name] = value
    return out


# }}}


# {{{ recipes


def _target_derivative(family: str, axis: int) -> str:
    return f"{family}-{_TARGET_DERIVATIVE_SUFFIXES[axis]}"


def _source_derivative(
    kernel: Any, direction: Any, arguments: Mapping[str, float]
) -> KernelRecipe | None:
    from sumpy.kernel import AxisSourceDerivative

    family = _derivative_family(kernel, AxisSourceDerivative)
    if direction is not None or family is None or not 0 <= kernel.axis < kernel.dim:
        return None
    # d/dy_a G(x - y) = -(d_a G)(x - y)
    return KernelRecipe(
        f"{family.lower()}-source-derivative", int(kernel.dim),
        (RecipeTerm(-1.0, _target_derivative(family, kernel.axis)),),
    )


def _directional_source_derivative(
    kernel: Any, direction: Any, arguments: Mapping[str, float]
) -> KernelRecipe | None:
    family = _directional_family(kernel)
    if direction is None or family is None:
        return None
    vec = _as_direction(direction, kernel.dim)
    if vec is None or not any(vec) or not _table_symmetry_is_exact(vec):
        return None
    return KernelRecipe(
        f"{family.lower()}-directional-source-derivative", int(kernel.dim),
        tuple(RecipeTerm(-n, _target_derivative(family, axis))
              for axis, n in enumerate(vec) if n != 0.0),
        source_direction=vec,
    )


@lru_cache(maxsize=1)
def _biot_savart_components() -> tuple[tuple[Any, tuple[RecipeTerm, ...]], ...]:
    from volumential.kernels.free_space import _cross_axis, biot_savart

    out = []
    for i, j in product(range(3), repeat=2):
        axis, sign = _cross_axis(i, j)
        # d_k (1 / r) = -d[k] / r^3
        term = RecipeTerm(-float(sign), _target_derivative("Laplace", axis))
        out.append((biot_savart(i, j), (term,) if sign else ()))
    return tuple(out)


def _biot_savart(
    kernel: Any, direction: Any, arguments: Mapping[str, float]
) -> KernelRecipe | None:
    from volumential.kernels.free_space import _Component

    if direction is not None or type(kernel) is not _Component or kernel.dim != 3:
        return None
    for component, terms in _biot_savart_components():
        if kernel == component:
            return KernelRecipe("biot-savart", 3, terms)
    return None


def _displacement_constants(
    component: _TensorComponent, arguments: Mapping[str, float]
) -> tuple[tuple[float, ...], float, float] | None:
    """*component*'s constants, ``mu`` and ``a = 1 / (2 (1 - nu))``.

    *None* where one is not given or the kernel is singular.
    """
    if component.values is not None:
        values = component.values
    elif all(name in arguments for name in component.argument_names):
        values = tuple(float(arguments[name]) for name in component.argument_names)
    else:
        return None
    mu, nu = values if len(values) == 2 else (values[0], 0.5)
    if not (math.isfinite(mu) and math.isfinite(nu)) or mu == 0.0 or nu == 1.0:
        return None
    return values, mu, 1.0 / (2.0 * (1.0 - nu))


def _biharmonic_name(axes: tuple[int, ...]) -> str:
    return "Biharmonic-D" + "".join("xyz"[axis] for axis in sorted(axes))


def _recipe_of_terms(
    name: str, dim: int, terms: list[RecipeTerm],
    parameters: tuple[tuple[str, float], ...],
) -> KernelRecipe | None:
    """The recipe, or *None* if a coefficient overflows or underflows."""
    if not all(math.isfinite(t.coefficient) and t.coefficient for t in terms):
        return None
    return KernelRecipe(name, dim, tuple(terms), parameters=parameters)


def _stokeslet_or_kelvin(
    kernel: Any, direction: Any, arguments: Mapping[str, float]
) -> KernelRecipe | None:
    component = _tensor_component(kernel)
    if direction is not None or component is None:
        return None
    constants = _displacement_constants(component, arguments)
    if constants is None:
        return None
    values, mu, a = constants

    # With G the biharmonic and L the Laplace kernel, in 3D
    #   d_i d_j G = -(delta_ij / r - d_i d_j / r^3) / (8 pi),  L = 1 / (4 pi r),
    # and in 2D
    #   d_i d_j G = (delta_ij (2 log r + 1) + 2 d_i d_j / r^2) / (8 pi),
    #   L = -log r / (2 pi).
    # Solving for d_i d_j / r^dim gives the coefficients, the constant from the
    # 1 in 2D.  Pointwise, the terms are at most 3 times the 3D kernel.  Taking
    # delta_ij L from the Laplace table, not from the trace of the d_i d_i G,
    # needs one table with full symmetry instead of all diagonal ones.
    i, j = component.axes
    terms = [RecipeTerm(-a / mu, _biharmonic_name((i, j)))]
    if i == j:
        terms.append(RecipeTerm(-1.0 / mu, "Laplace"))
        if component.dim == 2:
            terms.append(RecipeTerm(a / (8.0 * math.pi * mu), MOMENT_BASE))
    return _recipe_of_terms(component.family, component.dim, terms,
                            tuple(zip(("mu", "nu"), values, strict=False)))


def _displacement_derivative(
    kernel: Any, direction: Any, arguments: Mapping[str, float]
) -> KernelRecipe | None:
    found = _differentiated_component(kernel)
    if direction is not None or found is None:
        return None
    sign, axis, component = found
    constants = _displacement_constants(component, arguments)
    if constants is None:
        return None
    values, mu, a = constants
    # the derivative of the terms above, where the constant drops out
    i, j = component.axes
    terms = [RecipeTerm(-sign * a / mu, _biharmonic_name((i, j, axis)))]
    if i == j:
        terms.append(RecipeTerm(-sign / mu, _target_derivative("Laplace", axis)))
    which = "target" if sign > 0 else "source"
    return _recipe_of_terms(
        f"{component.family}-{which}-derivative", component.dim, terms,
        tuple(zip(("mu", "nu"), values, strict=False)))


def _stress(
    kernel: Any, direction: Any, arguments: Mapping[str, float]
) -> KernelRecipe | None:
    component = _stress_component(kernel)
    if direction is not None or component is None:
        return None
    nu = component.value
    if nu is None:
        nu = arguments.get(component.argument_names[1])
    if nu is None or not math.isfinite(nu) or nu == 1.0:
        return None

    # With d the target minus the source, G the biharmonic and L the Laplace
    # kernel, in 3D
    #   d_i d_j d_k G = ((delta d)_ijk / r^3 - 3 d_i d_j d_k / r^5) / (8 pi),
    #   d_k L = -d_k / (4 pi r^3),
    # and in 2D
    #   d_i d_j d_k G = ((delta d)_ijk / r^2 - 2 d_i d_j d_k / r^4) / (4 pi),
    #   d_k L = -d_k / (2 pi r^2),
    # with (delta d)_ijk = delta_ij d_k + delta_ik d_j + delta_jk d_i.  So the
    # stresslet S_ijk = dim d_i d_j d_k / (2 (dim - 1) pi r^(dim + 2)) is -2 d_i
    # d_j d_k G - (delta_ij d_k + delta_ik d_j + delta_jk d_i) L, and the Kelvin
    # stress is a (cubic / dim) S_ijk minus a (1 - 2 nu) times
    # (delta_jk d_i + delta_ik d_j - delta_ij d_k) L.
    a = 1.0 / (2.0 * (1.0 - nu))
    dim, sign = component.dim, component.sign
    if component.cubic == dim:
        t, mixed, pressure = a, 1.0, 2.0 * a * nu
    else:
        t = a * component.cubic / dim
        mixed, pressure = t + a * (1.0 - 2.0 * nu), t - a * (1.0 - 2.0 * nu)
    i, j, k = component.axes
    gradient = dict.fromkeys(range(dim), 0.0)
    for one, two, axis, weight in ((i, j, k, pressure), (i, k, j, mixed),
                                   (j, k, i, mixed)):
        if one == two:
            gradient[axis] -= sign * weight
    terms = [RecipeTerm(-2.0 * sign * t, _biharmonic_name(component.axes))]
    # the pairs of equal axes leave the same axis, so there is at most one
    terms += [RecipeTerm(weight, _target_derivative("Laplace", axis))
              for axis, weight in gradient.items() if weight]
    return _recipe_of_terms(
        component.family, dim, terms,
        () if component.family == "stresslet" else (("nu", float(nu)),))


def _biharmonic_axis_derivatives(
    kernel: Any, direction: Any, arguments: Mapping[str, float]
) -> KernelRecipe | None:
    found = _biharmonic_derivative(kernel)
    if direction is not None or found is None:
        return None
    dim, sign, axes = found
    return KernelRecipe("biharmonic-derivative", dim,
                        (RecipeTerm(float(sign), _biharmonic_name(axes)),))


def _constant(
    kernel: Any, direction: Any, arguments: Mapping[str, float]
) -> KernelRecipe | None:
    from volumential.kernels.free_space import ConstantKernel

    if (direction is not None or type(kernel) is not ConstantKernel
            or kernel.dim not in (1, 2, 3)):
        return None
    return KernelRecipe("constant", int(kernel.dim), (RecipeTerm(1.0, MOMENT_BASE),))


_RECIPE_FINDERS: tuple[
    Callable[[Any, Any, Mapping[str, float]], KernelRecipe | None], ...
] = (
    _source_derivative,
    _directional_source_derivative,
    _biot_savart,
    _stokeslet_or_kelvin,
    _displacement_derivative,
    _stress,
    _biharmonic_axis_derivatives,
    _constant,
)


def find_recipe(
    kernel: Any,
    *,
    source_direction: Any = None,
    kernel_arguments: Mapping[str, float] | None = None,
) -> KernelRecipe | None:
    """The recipe for the :mod:`sumpy` *kernel*, or *None* if there is none.

    A kernel matches only as the exact kernel the recipe is for: a subclass,
    another scaling or a further wrapper does not.

    :arg source_direction: the constant source direction of a directional
        source derivative; such a kernel has no recipe without one, nor for
        the zero vector, nor for a direction that the table's symmetry test
        takes for a more symmetric one (components that differ from each
        other, or from zero, by a relative 1e-14 to about 1e-5).
    :arg kernel_arguments: the viscosity and Poisson's ratio of a sumpy
        Stokeslet or elasticity component, of its derivative or of a stress, by
        the kernel's argument names; such a kernel has no recipe without those
        it depends on, nor for zero viscosity or a Poisson's ratio of 1, where
        it is singular.
    """
    for finder in _RECIPE_FINDERS:
        recipe = finder(kernel, source_direction, kernel_arguments or {})
        if recipe is not None:
            return recipe
    return None


# }}}


# {{{ assembly


def _mode_integrals(q_order: int, dim: int, extent: float) -> np.ndarray:
    """Integrals over ``[0, extent]^dim`` of the source modes, in mode order.

    The modes are Lagrange cardinal functions at the Gauss nodes, for which
    the Gauss rule is exact, so each integral is a product of its weights.
    """
    _, weights = np.polynomial.legendre.leggauss(q_order)
    return reduce(np.multiply.outer, [0.5 * extent * weights] * dim).ravel()


def _table_reader(
    table: NearFieldInteractionTable, ids: np.ndarray
) -> Callable[[slice], np.ndarray]:
    """A function giving *table*'s entries at a slice of the entry ids *ids*."""
    from volumential.tables.orbits import canonicalize_entries

    stored_ids, stored = table.get_reduced_table_data()
    if np.array_equal(stored_ids, ids):
        return lambda part: stored[part]
    structure = table._get_orbit_structure()
    if structure is None:
        raise ValueError(
            f"the entries of the base table of {table.integral_knl} cannot be "
            "read at another table's representatives")

    def read(part: slice) -> np.ndarray:
        reps, signs = canonicalize_entries(structure, ids[part])
        return signs * table.get_entry_data_for_full_indices(reps)

    return read


def _storage_for(
    base: NearFieldInteractionTable, ids: np.ndarray
) -> np.ndarray | None:
    """*base*'s own array if it holds the entries *ids* and can be written over."""
    stored_ids, stored = base.get_reduced_table_data()
    fits = (stored.dtype == np.float64 and stored.flags["W"]
            and np.array_equal(stored_ids, ids))
    return stored if fits else None


def _base_provenance(table: NearFieldInteractionTable) -> dict[str, Any]:
    prefix = "provenance_"
    found = {key[len(prefix):]: value for key, value in vars(table).items()
             if key.startswith(prefix)}
    return {"method": str(table.build_method), **found}


def assemble_recipe_table(
    recipe: KernelRecipe,
    kernel: Any,
    q_order: int,
    base_tables: (
        Mapping[str, NearFieldInteractionTable]
        | Callable[[str], NearFieldInteractionTable]
    ),
    *,
    source_box_level: int = 0,
    root_extent: float = 1.0,
    kernel_scale_type: str | None = None,
) -> tuple[NearFieldInteractionTable, dict[str, Any]]:
    """Assemble the table of *kernel* from *base_tables* by *recipe*.

    A recipe with one term whose coefficient is 1 or -1 gives plus or minus
    the base table bit for bit; a sum adds rounding errors only.

    :arg kernel: the kernel *recipe* is for (:func:`find_recipe`).
    :arg base_tables: a built ``float64`` table for each name in
        :attr:`KernelRecipe.base_tables`, of the same order and box width.  Or
        a function that returns one, called term by term: each table is
        dropped, and the first one's storage reused, before the next is asked
        for, so the function must hand over a table nobody else reads.
    :arg kernel_scale_type: the table's ``kernel_type``, its scaling class.
    :returns: the table, whose ``build_method`` is ``"ExternalAssembly"``,
        and its provenance: ``method`` is ``"recipe"``, and term *i* adds its
        base, coefficient and the base table's own provenance under
        ``base{i}_``.
    """
    from volumential.tables.table import (
        EXTERNAL_TABLE_BUILD_METHOD,
        NearFieldInteractionTable,
    )

    q, dim = int(q_order), recipe.dim
    level = int(source_box_level)
    extent = float(root_extent) * 0.5**level
    options: dict[str, Any] = {
        "quad_order": q,
        "dim": dim,
        "kernel_type": kernel_scale_type,
        "sumpy_kernel": kernel,
        "derive_kernel_func": False,
        "source_box_extent": extent,
        "dtype": np.float64,
        "progress_bar": False,
        "symmetry_source_direction": recipe.source_direction,
    }
    table = NearFieldInteractionTable(**options)
    if dim == 2:
        # the mode integrals every other builder stores in 2D
        table.build_normalizer_table()
        setattr(table, "has_normalizers", True)  # noqa: B010

    ids = np.asarray(table._get_invariant_entry_ids(), dtype=np.int64)
    if ids.size > 1 and not np.all(ids[:-1] < ids[1:]):
        ids = np.sort(ids)
    n_q = np.int64(table.n_q_points)
    moments = _mode_integrals(q, dim, extent)

    def read_moments(part: slice) -> np.ndarray:
        return moments[(ids[part] // n_q) % n_q]

    def take_base(name: str) -> NearFieldInteractionTable:
        base = (base_tables[name] if isinstance(base_tables, Mapping)
                else base_tables(name))
        if (int(base.dim), int(base.quad_order)) != (dim, q) or not np.isclose(
                float(base.source_box_extent), extent, rtol=1e-13, atol=0.0):
            raise ValueError(
                f"the base table {name!r} is for dim={base.dim}, "
                f"q={base.quad_order}, box width {float(base.source_box_extent):g}; "
                f"the recipe needs dim={dim}, q={q}, box width {extent:g}")
        return base

    values: np.ndarray | None = None
    provenance: dict[str, Any] = {
        "method": "recipe",
        "generator_revision": RECIPE_REVISION,
        "recipe": recipe.name,
        "q_order": q,
        "n_representatives": int(ids.size),
        "terms": recipe.expression,
        **{f"parameter_{name}": value for name, value in recipe.parameters},
    }
    for i, term in enumerate(recipe.terms):
        if term.base == MOMENT_BASE:
            read, source = read_moments, {"method": "exact-moments"}
        else:
            base = take_base(term.base)
            read, source = _table_reader(base, ids), _base_provenance(base)
            if values is None and not isinstance(base_tables, Mapping):
                values = _storage_for(base, ids)
            del base
        if values is None:
            values = np.empty(ids.size)
        for start in range(0, ids.size, _CHUNK_ENTRIES):
            part = slice(start, start + _CHUNK_ENTRIES)
            chunk = term.coefficient * read(part)
            if i == 0:
                values[part] = chunk  # not added to zero, which loses a -0.0
            else:
                values[part] += chunk
        del read
        provenance[f"base{i}_kernel_type"] = term.base
        provenance[f"base{i}_coefficient"] = float(term.coefficient)
        provenance.update({f"base{i}_{key}": val for key, val in source.items()})
    if values is None:
        values = np.zeros(ids.size)
    if not np.all(np.isfinite(values)):
        raise ValueError(
            f"the recipe {recipe.name!r} gives non-finite entries at q = {q}")

    table.set_reduced_table_data(ids, values)
    table.build_method = EXTERNAL_TABLE_BUILD_METHOD
    # attributes a manager-built table carries as well
    setattr(table, "source_box_level", level)  # noqa: B010
    setattr(table, "kernel_type_cached", kernel_scale_type)  # noqa: B010
    for key, val in provenance.items():
        setattr(table, f"provenance_{key}", val)
    table.is_built = True
    return table, provenance


def build_recipe_table(
    kernel: Any,
    q_order: int,
    *,
    source_direction: Any = None,
    kernel_arguments: Mapping[str, float] | None = None,
    source_box_level: int = 0,
    root_extent: float = 1.0,
    config: IdentityBuildConfig | None = None,
) -> tuple[NearFieldInteractionTable, dict[str, Any]]:
    """Build the table of *kernel* by its recipe, without a table cache.

    The base tables are built by
    :func:`~volumential.tables.identity.layout.build_identity_table` with
    *config* and discarded, one at a time.

    :arg source_direction: as for :func:`find_recipe`, as is
        *kernel_arguments*.
    :returns: as :func:`assemble_recipe_table`.
    :raises NotImplementedError: if *kernel* has no recipe, or the order is
        above a base's limit.
    """
    from volumential.tables.identity import build_identity_table

    recipe = find_recipe(
        kernel, source_direction=source_direction, kernel_arguments=kernel_arguments)
    if recipe is None:
        raise NotImplementedError(
            f"no recipe for {kernel} with source direction {source_direction!r} "
            f"and arguments {dict(kernel_arguments or {})!r}")

    def build_base(name: str) -> NearFieldInteractionTable:
        return build_identity_table(
            recipe.dim, name, q_order, source_box_level=source_box_level,
            root_extent=root_extent, config=config,
        )[0]

    return assemble_recipe_table(
        recipe, kernel, q_order, build_base,
        source_box_level=source_box_level, root_extent=root_extent,
        kernel_scale_type="const" if recipe.name == "constant" else None,
    )


# }}}
