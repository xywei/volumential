# SPDX-License-Identifier: MIT
"""Near-field tables assembled as linear combinations of base kernel tables."""

from __future__ import annotations

import math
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
    "MOMENT_BASE", "RECIPE_REVISION", "KernelRecipe", "RecipeTerm",
    "assemble_recipe_table", "build_recipe_table", "find_recipe",
    "kernel_arguments_from_options", "ordered_tensor_component",
    "recipe_argument_names", "source_direction_argument_names",
    "source_direction_from_options",
]
#: Recipe format revision.
RECIPE_REVISION: int = 1
#: Sentinel base name representing the constant-kernel box-moment term.
MOMENT_BASE: str = "Constant"
_CHUNK_ENTRIES: int = 1 << 20
_SUMPY_TENSORS = (
    ("Stokeslet", "stokeslet", 2, False),
    ("Elasticity", "kelvin-displacement", 2, True),
    ("Stresslet", "stresslet", 3, False),
    ("ElasticityStress", "kelvin-stress", 3, True),
)


@dataclass(frozen=True)
class RecipeTerm:
    """One term of a recipe: *coefficient* times the table of *base*."""

    coefficient: float
    base: str


@dataclass(frozen=True)
class KernelRecipe:
    """A kernel's table as a linear combination of base tables."""

    name: str
    dim: int
    terms: tuple[RecipeTerm, ...]
    source_direction: tuple[float, ...] | None = None
    parameters: tuple[tuple[str, float], ...] = ()

    @property
    def base_tables(self) -> tuple[str, ...]:
        """Names of the bases that need a table, all but :data:`MOMENT_BASE`."""
        return tuple(
            dict.fromkeys(t.base for t in self.terms if t.base != MOMENT_BASE)
        )

    @property
    def expression(self) -> str:
        """The combination as text, such as ``"-1.0*Laplace-Dx"``."""
        return " + ".join(f"{t.coefficient!r}*{t.base}" for t in self.terms) or "0"


@dataclass(frozen=True)
class _TensorInfo:
    family: str
    dim: int
    axes: tuple[int, ...]
    argument_names: tuple[str, ...] = ()
    values: tuple[float, ...] | None = None
    sign: int = 1
    cubic: int = 0
    deriv_axis: int | None = None


def _deriv_family(kernel: Any, wrapper: type) -> str | None:
    import sumpy.kernel as sk

    return (
        {sk.LaplaceKernel: "Laplace", sk.BiharmonicKernel: "Biharmonic"}.get(
            type(kernel.inner_kernel)
        )
        if type(kernel) is wrapper and kernel.dim in (2, 3) else None
    )


def source_direction_argument_names(kernel: Any) -> tuple[str, ...]:
    """Kernel arguments giving *kernel*'s source direction, or ``()``."""
    from sumpy.kernel import DirectionalSourceDerivative

    if _deriv_family(kernel, DirectionalSourceDerivative) is None:
        return ()
    n = str(kernel.dir_vec_name)
    return (n, *(f"{n}{ax}" for ax in range(kernel.dim)))


def _as_direction(value: Any, dim: int) -> tuple[float, ...] | None:
    try:
        v = np.asarray(value)
        if v.size != dim or (np.iscomplexobj(v) and np.any(np.imag(v))):
            return None
        v = np.real(v).astype(np.float64).ravel()
    except (TypeError, ValueError):
        return None
    return tuple(v.tolist()) if np.all(np.isfinite(v)) else None


def source_direction_from_options(
    kernel: Any, options: Mapping[str, Any]
) -> tuple[float, ...] | None:
    """Constant source direction a table request gives for *kernel*."""
    if not (names := source_direction_argument_names(kernel)):
        return None
    given: list[Any] = [
        v for v in (options.get("symmetry_source_direction"),) if v is not None
    ]
    for src in (options, options.get("kernel_extra_kwargs") or {}):
        if (v0 := src.get(names[0])) is not None:
            given.append(v0)
        comps = [src.get(n) for n in names[1:]]
        if any(v is not None for v in comps):
            if any(v is None for v in comps):
                return None
            given.append([
                v.item() if isinstance(v, np.ndarray) and v.size == 1 else v
                for v in comps
            ])
    dirs = {_as_direction(v, kernel.dim) for v in given}
    return dirs.pop() if len(dirs) == 1 else None


def _sumpy_component_class(name: str) -> type | None:
    import sumpy.kernel as sk

    cls = vars(sk).get(f"{name}ComponentKernel") or vars(sk).get(f"{name}Kernel")
    return cls if isinstance(cls, type) else None


@lru_cache(maxsize=64)
def _sumpy_stress_constants(
    kernel_class: type, dim: int, axes: tuple[int, int, int]
) -> tuple[int, int] | None:
    from volumential.tables.table import sumpy_kernel_to_lambda

    knl = kernel_class(dim, *axes)
    p = np.array([[0.7, -0.4, 0.55], [-0.35, -0.8, 0.6], [0.5, 0.9, 0.25]])[:, :dim]
    r, (i, j, k) = np.sqrt(np.sum(p**2, axis=1)), axes
    lin = ((j == k) * p[:, i] + (i == k) * p[:, j] - (i == j) * p[:, k]) / r**dim
    cube = np.prod(p[:, list(axes)], axis=1) / r ** (dim + 2)
    fits = set(product((1, -1), {dim, 3}))
    for nu in (0.3, 0.125):
        pv = {knl.viscosity_mu_name: 1.75, knl.poisson_ratio_name: nu}
        fn = sumpy_kernel_to_lambda(knl, parameter_values=pv)
        got = [float(fn(*x)) for x in p]
        sc = 1.0 / (4.0 * (dim - 1) * math.pi * (1.0 - nu))
        fits = {
            (s, c) for s, c in fits if np.allclose(
                got, s * sc * ((1.0 - 2.0 * nu) * lin + c * cube), rtol=1e-12, atol=0
            )
        }
    return fits.pop() if len(fits) == 1 else None


def _match_tensor(kernel: Any, *, allow_deriv: bool = True) -> _TensorInfo | None:
    import sumpy.kernel as sk

    import volumential.kernels.free_space as fs

    if allow_deriv and (
        sgn := {sk.AxisTargetDerivative: 1, sk.AxisSourceDerivative: -1}.get(
            type(kernel)
        )
    ) is not None:
        inn = _match_tensor(kernel.inner_kernel, allow_deriv=False)
        if not (inn and len(inn.axes) == 2 and kernel.axis in range(inn.dim)):
            return None
        return _TensorInfo(
            inn.family, inn.dim, inn.axes, inn.argument_names,
            inn.values, sign=sgn, deriv_axis=int(kernel.axis),
        )
    for s_name, fam, rank, has_nu in _SUMPY_TENSORS:
        cls = _sumpy_component_class(s_name)
        if cls is None or type(kernel) is not cls:
            continue
        dim = kernel.dim
        ax = (kernel.icomp, kernel.jcomp) + ((kernel.kcomp,) if rank == 3 else ())
        nms = (kernel.viscosity_mu_name,) + (
            (kernel.poisson_ratio_name,) if has_nu else ()
        )
        if (
            dim not in (2, 3) or any(a not in range(dim) for a in ax)
            or len(set(nms)) < len(nms) or kernel != cls(dim, *ax, *nms)
        ):
            return None
        dim, iax, an = int(dim), tuple(map(int, ax)), tuple(map(str, nms))
        if rank == 2 or fam == "stresslet":
            return _TensorInfo(
                fam, dim, iax, an, None if rank == 2 else (0.5,),
                cubic=0 if rank == 2 else dim,
            )
        if (cs := _sumpy_stress_constants(cls, dim, (iax[0], iax[1], iax[2]))):
            return _TensorInfo(fam, dim, iax, an, sign=cs[0], cubic=cs[1])
        return None
    if (consts := fs.displacement_component_constants(kernel)) is not None:
        fam = "stokeslet" if len(consts) == 1 else "kelvin-displacement"
        return _TensorInfo(fam, int(kernel.dim), kernel.tensor_axes, values=consts)
    if fs._is_component(kernel, 3):
        dim, ax = int(kernel.dim), kernel.tensor_axes
        if kernel == fs.stokes_stress(dim, *ax):
            return _TensorInfo("stresslet", dim, ax, values=(0.5,), cubic=dim)
        if (kc := fs.kelvin_stress_constants(kernel)) is not None:
            return _TensorInfo(
                "kelvin-stress", dim, ax, values=((1.0 - kc[0]) / 2.0,), cubic=dim
            )
    return None


def _biharmonic_deriv(kernel: Any) -> tuple[int, int, tuple[int, ...]] | None:
    import sumpy.kernel as sk

    signs = {sk.AxisTargetDerivative: 1, sk.AxisSourceDerivative: -1}
    sgn, axes, inn = 1, [], kernel
    while type(inn) in signs:
        sgn, axes, inn = sgn * signs[type(inn)], [*axes, inn.axis], inn.inner_kernel
    if (
        type(inn) is not sk.BiharmonicKernel or inn.dim not in (2, 3)
        or len(axes) not in (2, 3) or any(a not in range(inn.dim) for a in axes)
    ):
        return None
    return int(inn.dim), sgn, tuple(map(int, axes))


def ordered_tensor_component(kernel: Any) -> Any:
    """Return the symmetric-equivalent component of *kernel* with ordered axes."""
    if (info := _match_tensor(kernel)) is not None:
        if info.deriv_axis is not None:
            inn = ordered_tensor_component(kernel.inner_kernel)
            return kernel if inn is kernel.inner_kernel else type(kernel)(
                kernel.axis, inn
            )
        ax = (
            tuple(sorted(info.axes)) if len(info.axes) == 2
            or info.family == "stresslet"
            else (min(info.axes[:2]), max(info.axes[:2]), info.axes[2])
        )
        if ax == info.axes:
            return kernel
        if info.argument_names:
            return type(kernel)(info.dim, *ax, *info.argument_names)
        import volumential.kernels.free_space as fs

        if len(ax) == 2:
            return fs.displacement_component(info.dim, *ax, *(info.values or ()))
        return (
            fs.stokes_stress(info.dim, *ax) if info.family == "stresslet"
            else fs.swap_stress_axes(kernel, ax)
        )
    if (bd := _biharmonic_deriv(kernel)) is not None:
        import sumpy.kernel as sk

        def _mk(seq: Any) -> Any:
            return reduce(
                lambda k, a: sk.AxisTargetDerivative(a, k),
                reversed(seq), sk.BiharmonicKernel(bd[0]),
            )

        return _mk(sorted(bd[2])) if kernel == _mk(bd[2]) else kernel
    return kernel


def recipe_argument_names(kernel: Any) -> tuple[str, ...]:
    """Kernel argument names accounted for by a recipe for *kernel*."""
    info = _match_tensor(kernel)
    return (
        info.argument_names if info and info.argument_names
        else source_direction_argument_names(kernel)
    )


def kernel_arguments_from_options(
    kernel: Any, options: Mapping[str, Any]
) -> dict[str, float]:
    """Extract real scalar material constants for *kernel* from *options*."""
    from volumential.tables.windowed_rke import scalar_kernel_parameter

    extra, info = options.get("kernel_extra_kwargs") or {}, _match_tensor(kernel)
    if not isinstance(extra, Mapping) or info is None:
        return {}
    return {
        n: v for n in info.argument_names
        if len(g := {
            scalar_kernel_parameter(s[n]) for s in (options, extra)
            if s.get(n) is not None
        }) == 1 and isinstance(v := g.pop(), float)
    }


def find_recipe(
    kernel: Any, *, source_direction: Any = None,
    kernel_arguments: Mapping[str, float] | None = None,
) -> KernelRecipe | None:
    """Return the :class:`KernelRecipe` for *kernel*, or *None* if unsupported."""
    import sumpy.kernel as sk

    import volumential.kernels.free_space as fs

    if source_direction is not None:
        fam = _deriv_family(kernel, sk.DirectionalSourceDerivative)
        vec = _as_direction(source_direction, kernel.dim) if fam else None
        if fam is None or vec is None or not any(vec):
            return None
        va = np.asarray(vec)
        tol = 1.0e-14 * float(np.max(np.abs(va)))
        if any(
            float(np.max(np.abs(img - t))) > tol and np.allclose(img, t)
            for sgn in product((-1.0, 1.0), repeat=va.size)
            for perm in permutations(range(va.size))
            for img in ((va * np.asarray(sgn))[list(perm)],)
            for t in (va, -va)
        ):
            return None
        terms = tuple(
            RecipeTerm(-n, f"{fam}-D{'xyz'[ax]}") for ax, n in enumerate(vec) if n
        )
        return KernelRecipe(
            f"{fam.lower()}-directional-source-derivative",
            int(kernel.dim), terms, source_direction=vec,
        )
    args = kernel_arguments or {}
    if (fam := _deriv_family(kernel, sk.AxisSourceDerivative)) is not None:
        return (
            KernelRecipe(
                f"{fam.lower()}-source-derivative", int(kernel.dim),
                (RecipeTerm(-1.0, f"{fam}-D{'xyz'[kernel.axis]}"),),
            )
            if kernel.axis in range(kernel.dim) else None
        )
    if type(kernel) is fs._Component and kernel.dim == 3:
        for i, j in product(range(3), repeat=2):
            if kernel == fs.biot_savart(i, j):
                ax, s = fs._cross_axis(i, j)
                bt = (RecipeTerm(-float(s), f"Laplace-D{'xyz'[ax]}"),) if s else ()
                return KernelRecipe("biot-savart", 3, bt)
    if (info := _match_tensor(kernel)) is not None:
        if len(info.axes) == 2:
            vals = (
                info.values if info.values is not None
                else tuple(float(args[n]) for n in info.argument_names)
                if all(n in args for n in info.argument_names) else None
            )
            if vals is None:
                return None
            mu, nu = vals if len(vals) == 2 else (vals[0], 0.5)
            if not (math.isfinite(mu) and math.isfinite(nu)) or mu == 0 or nu == 1:
                return None
            a, (i, j) = 1.0 / (2.0 * (1.0 - nu)), info.axes
            ax, sgn = info.deriv_axis, info.sign
            ax_b = (i, j) if ax is None else (i, j, ax)
            bn = "Biharmonic-D" + "".join("xyz"[c] for c in sorted(ax_b))
            tl = [RecipeTerm(-sgn * a / mu, bn)]
            if i == j:
                lap = "Laplace" if ax is None else f"Laplace-D{'xyz'[ax]}"
                tl.append(RecipeTerm(-sgn / mu, lap))
                if ax is None and info.dim == 2:
                    tl.append(RecipeTerm(a / (8.0 * math.pi * mu), MOMENT_BASE))
            rname = (
                info.family if ax is None
                else f"{info.family}-{'target' if sgn > 0 else 'source'}-derivative"
            )
            prms: Any = tuple(zip(("mu", "nu"), vals, strict=False))
        else:
            nu = info.values[0] if info.values else args.get(info.argument_names[1])
            if nu is None or not math.isfinite(nu) or nu == 1.0:
                return None
            a, dim, sgn = 1.0 / (2.0 * (1.0 - nu)), info.dim, info.sign
            tc = a * info.cubic / dim
            mx, pr = (
                (1.0, 2.0 * a * nu) if info.cubic == dim
                else (tc + a * (1.0 - 2.0 * nu), tc - a * (1.0 - 2.0 * nu))
            )
            i, j, k = info.axes
            grad = dict.fromkeys(range(dim), 0.0)
            for o1, o2, gx, wt in ((i, j, k, pr), (i, k, j, mx), (j, k, i, mx)):
                if o1 == o2:
                    grad[gx] -= sgn * wt
            bn = "Biharmonic-D" + "".join("xyz"[c] for c in sorted(info.axes))
            tl = [RecipeTerm(-2.0 * sgn * tc, bn)] + [
                RecipeTerm(wt, f"Laplace-D{'xyz'[gx]}")
                for gx, wt in grad.items() if wt
            ]
            rname = info.family
            prms = () if info.family == "stresslet" else (("nu", float(nu)),)
        return KernelRecipe(rname, info.dim, tuple(tl), parameters=prms) if all(
            math.isfinite(t.coefficient) and t.coefficient for t in tl
        ) else None
    if (bd := _biharmonic_deriv(kernel)) is not None:
        bn_s = "Biharmonic-D" + "".join("xyz"[a] for a in sorted(bd[2]))
        return KernelRecipe(
            "biharmonic-derivative", bd[0], (RecipeTerm(float(bd[1]), bn_s),)
        )
    if type(kernel) is fs.ConstantKernel and kernel.dim in (1, 2, 3):
        return KernelRecipe(
            "constant", int(kernel.dim), (RecipeTerm(1.0, MOMENT_BASE),)
        )
    return None


def assemble_recipe_table(
    recipe: KernelRecipe, kernel: Any, q_order: int,
    base_tables: (
        Mapping[str, NearFieldInteractionTable]
        | Callable[[str], NearFieldInteractionTable]
    ),
    *, source_box_level: int = 0, root_extent: float = 1.0,
    kernel_scale_type: str | None = None,
) -> tuple[NearFieldInteractionTable, dict[str, Any]]:
    """Assemble the near-field table of *kernel* from *base_tables* by *recipe*."""
    from volumential.tables.orbits import canonicalize_entries
    from volumential.tables.table import (
        EXTERNAL_TABLE_BUILD_METHOD,
        NearFieldInteractionTable,
    )

    q, dim, lvl = int(q_order), recipe.dim, int(source_box_level)
    ext = float(root_extent) * 0.5**lvl
    tbl = NearFieldInteractionTable(
        quad_order=q, dim=dim, kernel_type=kernel_scale_type, sumpy_kernel=kernel,
        derive_kernel_func=False, source_box_extent=ext, dtype=np.float64,
        progress_bar=False, symmetry_source_direction=recipe.source_direction,
    )
    if dim == 2:
        tbl.build_normalizer_table()
        setattr(tbl, "has_normalizers", True)  # noqa: B010
    ids, n_q = (
        np.sort(np.asarray(tbl._get_invariant_entry_ids(), dtype=np.int64)),
        np.int64(tbl.n_q_points),
    )
    gl_w = np.polynomial.legendre.leggauss(q)[1]
    moments = reduce(np.multiply.outer, [0.5 * ext * gl_w] * dim).ravel()

    def _reader(t: NearFieldInteractionTable) -> Callable[[slice], np.ndarray]:
        si, st = t.get_reduced_table_data()
        if np.array_equal(si, ids):
            return lambda p: st[p]
        if (struct := t._get_orbit_structure()) is None:
            raise ValueError(f"base {t.integral_knl} cannot be read at new ids")
        return lambda p: (
            (cs := canonicalize_entries(struct, ids[p]))[1]
            * t.get_entry_data_for_full_indices(cs[0])
        )

    values: np.ndarray | None = None
    prov: dict[str, Any] = {
        "method": "recipe", "generator_revision": RECIPE_REVISION,
        "recipe": recipe.name, "q_order": q, "n_representatives": int(ids.size),
        "terms": recipe.expression,
        **{f"parameter_{n}": v for n, v in recipe.parameters},
    }

    def _read_mom(p: slice) -> np.ndarray:
        return moments[(ids[p] // n_q) % n_q]

    for i, term in enumerate(recipe.terms):
        if term.base == MOMENT_BASE:
            read: Callable[[slice], np.ndarray] = _read_mom
            src: dict[str, Any] = {"method": "exact-moments"}
        else:
            is_map = isinstance(base_tables, Mapping)
            base = base_tables[term.base] if is_map else base_tables(term.base)
            be = float(base.source_box_extent)
            if (int(base.dim), int(base.quad_order)) != (dim, q) or not np.isclose(
                be, ext, rtol=1e-13, atol=0.0
            ):
                raise ValueError(
                    f"base {term.base!r} is dim={base.dim}, q={base.quad_order}, "
                    f"box width {be:g}; need dim={dim}, q={q}, box width {ext:g}"
                )
            read = _reader(base)
            src = {
                "method": str(base.build_method),
                **{k[11:]: v for k, v in vars(base).items()
                   if k.startswith("provenance_")},
            }
            if values is None and not is_map:
                si, sa = base.get_reduced_table_data()
                if sa.dtype == np.float64 and sa.flags["W"] and np.array_equal(
                    si, ids
                ):
                    values = sa
            del base
        values = np.empty(ids.size) if values is None else values
        for lo in range(0, ids.size, _CHUNK_ENTRIES):
            part = slice(lo, lo + _CHUNK_ENTRIES)
            chunk = term.coefficient * read(part)
            values[part] = chunk if i == 0 else values[part] + chunk
        del read
        prov.update({
            f"base{i}_kernel_type": term.base,
            f"base{i}_coefficient": float(term.coefficient),
            **{f"base{i}_{k}": v for k, v in src.items()},
        })
    values = np.zeros(ids.size) if values is None else values
    if not np.all(np.isfinite(values)):
        raise ValueError(f"recipe {recipe.name!r} gives non-finite entries")
    tbl.set_reduced_table_data(ids, values)
    tbl.build_method, tbl.is_built = EXTERNAL_TABLE_BUILD_METHOD, True
    for k, v in (
        ("source_box_level", lvl), ("kernel_type_cached", kernel_scale_type),
        *((f"provenance_{k}", v) for k, v in prov.items()),
    ):
        setattr(tbl, k, v)
    return tbl, prov


def build_recipe_table(
    kernel: Any, q_order: int, *, source_direction: Any = None,
    kernel_arguments: Mapping[str, float] | None = None,
    source_box_level: int = 0, root_extent: float = 1.0,
    config: IdentityBuildConfig | None = None,
) -> tuple[NearFieldInteractionTable, dict[str, Any]]:
    """Build the table of *kernel* by its recipe using identity base tables."""
    from volumential.tables.identity import build_identity_table

    rcp = find_recipe(
        kernel, source_direction=source_direction, kernel_arguments=kernel_arguments
    )
    if rcp is None:
        raise NotImplementedError(f"no recipe for {kernel}")
    return assemble_recipe_table(
        rcp, kernel, q_order,
        lambda name: build_identity_table(
            rcp.dim, name, q_order, source_box_level=source_box_level,
            root_extent=root_extent, config=config,
        )[0],
        source_box_level=source_box_level, root_extent=root_extent,
        kernel_scale_type="const" if rcp.name == "constant" else None,
    )
