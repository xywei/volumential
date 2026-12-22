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

from collections.abc import Callable, Mapping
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
    """

    name: str
    dim: int
    terms: tuple[RecipeTerm, ...]
    source_direction: tuple[float, ...] | None = None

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
            if np.any(vec.imag):
                return None
            vec = vec.real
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


# {{{ recipes


def _target_derivative(family: str, axis: int) -> str:
    return f"{family}-{_TARGET_DERIVATIVE_SUFFIXES[axis]}"


def _source_derivative(kernel: Any, direction: Any) -> KernelRecipe | None:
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
    kernel: Any, direction: Any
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


def _biot_savart(kernel: Any, direction: Any) -> KernelRecipe | None:
    from volumential.kernels.free_space import _Component

    if direction is not None or type(kernel) is not _Component or kernel.dim != 3:
        return None
    for component, terms in _biot_savart_components():
        if kernel == component:
            return KernelRecipe("biot-savart", 3, terms)
    return None


def _constant(kernel: Any, direction: Any) -> KernelRecipe | None:
    from volumential.kernels.free_space import ConstantKernel

    if (direction is not None or type(kernel) is not ConstantKernel
            or kernel.dim not in (1, 2, 3)):
        return None
    return KernelRecipe("constant", int(kernel.dim), (RecipeTerm(1.0, MOMENT_BASE),))


_RECIPE_FINDERS: tuple[Callable[[Any, Any], KernelRecipe | None], ...] = (
    _source_derivative,
    _directional_source_derivative,
    _biot_savart,
    _constant,
)


def find_recipe(kernel: Any, *, source_direction: Any = None) -> KernelRecipe | None:
    """The recipe for the :mod:`sumpy` *kernel*, or *None* if there is none.

    A kernel matches only as the exact kernel the recipe is for: a subclass,
    another scaling or a further wrapper does not.

    :arg source_direction: the constant source direction of a directional
        source derivative; such a kernel has no recipe without one, nor for
        the zero vector, nor for a direction that the table's symmetry test
        takes for a more symmetric one (components that differ from each
        other, or from zero, by a relative 1e-14 to about 1e-5).
    """
    for finder in _RECIPE_FINDERS:
        recipe = finder(kernel, source_direction)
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


def _base_provenance(table: NearFieldInteractionTable) -> dict[str, Any]:
    prefix = "provenance_"
    found = {key[len(prefix):]: value for key, value in vars(table).items()
             if key.startswith(prefix)}
    return {"method": str(table.build_method), **found}


def assemble_recipe_table(
    recipe: KernelRecipe,
    kernel: Any,
    q_order: int,
    base_tables: Mapping[str, NearFieldInteractionTable],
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
        :attr:`KernelRecipe.base_tables`, of the same order and box width.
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

    for name in recipe.base_tables:
        base = base_tables[name]
        if (int(base.dim), int(base.quad_order)) != (dim, q) or not np.isclose(
                float(base.source_box_extent), extent, rtol=1e-13, atol=0.0):
            raise ValueError(
                f"the base table {name!r} is for dim={base.dim}, "
                f"q={base.quad_order}, box width {float(base.source_box_extent):g}; "
                f"the recipe needs dim={dim}, q={q}, box width {extent:g}")

    ids = np.sort(np.asarray(table._get_invariant_entry_ids(), dtype=np.int64))
    n_q = np.int64(table.n_q_points)
    moments = _mode_integrals(q, dim, extent)

    def read_moments(part: slice) -> np.ndarray:
        return moments[(ids[part] // n_q) % n_q]

    values = np.zeros(ids.size)
    provenance: dict[str, Any] = {
        "method": "recipe",
        "generator_revision": RECIPE_REVISION,
        "recipe": recipe.name,
        "q_order": q,
        "n_representatives": int(ids.size),
        "terms": recipe.expression,
    }
    for i, term in enumerate(recipe.terms):
        if term.base == MOMENT_BASE:
            read, source = read_moments, {"method": "exact-moments"}
        else:
            base = base_tables[term.base]
            read, source = _table_reader(base, ids), _base_provenance(base)
        for start in range(0, ids.size, _CHUNK_ENTRIES):
            part = slice(start, start + _CHUNK_ENTRIES)
            chunk = term.coefficient * read(part)
            if i == 0:
                values[part] = chunk  # not added to zero, which loses a -0.0
            else:
                values[part] += chunk
        provenance[f"base{i}_kernel_type"] = term.base
        provenance[f"base{i}_coefficient"] = float(term.coefficient)
        provenance.update({f"base{i}_{key}": val for key, val in source.items()})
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
    source_box_level: int = 0,
    root_extent: float = 1.0,
    config: IdentityBuildConfig | None = None,
) -> tuple[NearFieldInteractionTable, dict[str, Any]]:
    """Build the table of *kernel* by its recipe, without a table cache.

    The base tables are built by
    :func:`~volumential.tables.identity.layout.build_identity_table` with
    *config* and discarded.

    :returns: as :func:`assemble_recipe_table`.
    :raises NotImplementedError: if *kernel* has no recipe, or the order is
        above a base's limit.
    """
    from volumential.tables.identity import build_identity_table

    recipe = find_recipe(kernel, source_direction=source_direction)
    if recipe is None:
        raise NotImplementedError(
            f"no recipe for {kernel} with source direction {source_direction!r}")
    bases = {
        name: build_identity_table(
            recipe.dim, name, q_order, source_box_level=source_box_level,
            root_extent=root_extent, config=config,
        )[0]
        for name in recipe.base_tables
    }
    return assemble_recipe_table(
        recipe, kernel, q_order, bases,
        source_box_level=source_box_level, root_extent=root_extent,
        kernel_scale_type="const" if recipe.name == "constant" else None,
    )


# }}}
