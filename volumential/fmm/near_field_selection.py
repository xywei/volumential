# SPDX-License-Identifier: MIT
"""Near-field (List 1) methods and the choice between them.

The near field of a volume potential can be computed in several ways that differ
in speed, memory and in what they ask of the density. This module lists them
and picks one:

* :data:`NEAR_FIELD_REGISTRY` has one :class:`NearFieldMethodSpec` per method:
  where it runs (:class:`NearFieldCapability`), whether it needs a resolved
  density, and what it stores.
* :func:`select_near_field_method` returns a :class:`NearFieldChoice` with the
  method, the reason in words, and why each other method was not taken.

One method serves the whole near field of a problem. The PDE-conforming tables
are accurate only for the sum over all neighbours of a box, so they are never
mixed with another method neighbour by neighbour.

Two solvers take the option ``near_field``. ``"uniform"`` is
:class:`~volumential.fmm.fast_native_fmm.FastNativeVolumeFMM`, compiled C on
uniform 3D grids. ``"wrangler"`` stands for the wranglers of
:func:`~volumential.fmm.driver.make_volume_fmm_wrangler`, on uniform and
adaptive trees.

A density is *resolved* when polynomials of the given order on each box represent
it to the accuracy that is wanted, with the density taken as zero outside the
domain. Noise at the nodes is not resolved, and neither is a density that
jumps inside a box or at the edge of the domain.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Any, Literal, cast, get_args

from volumential.fmm.engine_selection import (
    ExecutionTarget,
    KernelFamily,
    _normalize_target,
    normalize_kernel_family,
)


#: Names of the near-field methods.
NearFieldMethod = Literal["folded_pde", "pde", "folded_svd", "svd", "sog", "plain"]

#: Values of the option ``near_field``.
NearFieldOption = Literal[
    "auto", "folded_pde", "pde", "folded_svd", "svd", "sog", "plain"
]

#: Solvers that take the option.
NearFieldSolver = Literal["uniform", "wrangler"]

#: What is known about the density, see the module documentation.
DensityKind = Literal["resolved", "any"]

#: Compiled C or OpenCL.
NearFieldExecution = Literal["c", "opencl"]

#: Number types of the near field.
NearFieldDtype = Literal["fp64", "fp32", "fp16", "complex128", "complex64"]

_ALL_KERNELS: tuple[KernelFamily, ...] = get_args(KernelFamily)
_COMPRESSED_KERNELS: tuple[KernelFamily, ...] = (
    "laplace",
    "yukawa",
    "helmholtz",
    "biharmonic",
    "stokes",
    "navier",
)


#: Kernel classes that the PDE-conforming engine takes as members of a family.
#: The names of the vector kernels end in ``Kernel`` or ``ComponentKernel``,
#: depending on the version of :mod:`sumpy`.
_EXTRA_KERNEL_CLASSES: dict[str, KernelFamily] = {
    f"{name}{suffix}": family
    for name, family in cast(
        "dict[str, KernelFamily]",
        {
            "Elasticity": "navier",
            "Brinkmanlet": "stokes",
            "Stokeslet": "stokes",
            "Stresslet": "stokes",
        },
    ).items()
    for suffix in ("Kernel", "ComponentKernel")
}


def _kernel_family(kernel: Any) -> KernelFamily:
    if not isinstance(kernel, str):
        base = (
            kernel.get_base_kernel()
            if hasattr(kernel, "get_base_kernel")
            else kernel
        )
        family = _EXTRA_KERNEL_CLASSES.get(type(base).__name__)
        if family is not None:
            return family
        try:
            return normalize_kernel_family(kernel)
        except ValueError:
            # Any other kernel object: the full table serves it.
            if hasattr(kernel, "get_base_kernel"):
                return "custom"
            raise
    return normalize_kernel_family(kernel)


class NearFieldUnsupportedError(ValueError):
    """The near-field method that was asked for cannot serve this problem."""


def refuse_near_field_method(
    method: NearFieldMethod, reason: str, supported: Sequence[NearFieldMethod]
) -> NearFieldUnsupportedError:
    """Return the error for a named *method* that turns out not to work.

    :arg supported: The methods that remain.
    """
    names = ", ".join(repr(name) for name in supported) or "none"
    return NearFieldUnsupportedError(
        f"near_field={method!r} is not supported for this problem: {reason}. "
        f"Supported here: {names}."
    )


@dataclass(frozen=True)
class NearFieldCapability:
    """Where one solver can use a method.

    :arg solver: ``"uniform"`` or ``"wrangler"``.
    :arg note: Limits that depend on more than these fields.
    :arg executions: Compiled C, OpenCL or both.
    :arg min_quad_order: The smallest quadrature order.
    """

    solver: NearFieldSolver
    kernels: tuple[KernelFamily, ...]
    dims: tuple[int, ...]
    adaptive: bool
    targets: tuple[ExecutionTarget, ...]
    dtypes: tuple[NearFieldDtype, ...]
    note: str = ""
    executions: tuple[NearFieldExecution, ...] = ("c", "opencl")
    min_quad_order: int = 1


@dataclass(frozen=True)
class NearFieldMethodSpec:
    """One near-field method.

    :arg module: Module that owns the method.
    :arg entry_point: Class or function to read about it.
    :arg folded: Whether mirrored neighbours share products
        (:mod:`volumential.fmm.list1_fold`).
    :arg needs_resolved_density: Whether the method is accurate only for
        resolved densities.
    :arg storage: What is kept in memory, in words.
    """

    name: NearFieldMethod
    module: str
    entry_point: str
    folded: bool
    needs_resolved_density: bool
    storage: str
    summary: str
    capabilities: tuple[NearFieldCapability, ...]

    def capability(self, solver: NearFieldSolver) -> NearFieldCapability | None:
        """Return where *solver* can use this method, ``None`` if nowhere."""
        return next((c for c in self.capabilities if c.solver == solver), None)


@dataclass(frozen=True)
class NearFieldEstimate:
    """Estimated memory of a method, before anything is built.

    :arg table_bytes: Matrices or factors of the method.
    :arg work_bytes: Copies and work arrays next to them.
    """

    table_bytes: int
    work_bytes: int

    @property
    def total_bytes(self) -> int:
        """Sum of both parts."""
        return self.table_bytes + self.work_bytes


@dataclass(frozen=True)
class NearFieldAlternative:
    """A method that was not taken.

    :arg supported: Whether an explicit request for it would be accepted.
    :arg reason: Why it was not taken.
    """

    method: NearFieldMethod
    supported: bool
    reason: str
    estimate: NearFieldEstimate | None = None


@dataclass(frozen=True)
class NearFieldChoice:
    """Outcome of :func:`select_near_field_method`.

    :arg method: The method to use.
    :arg requested: The value of the option ``near_field``.
    :arg tol: The tolerance that the selection was given. The wranglers do not
        give theirs, since none of their methods uses it.
    :arg rationale: Why this method, in words.
    :arg alternatives: The other methods, each with a reason.
    :arg config_hints: Keyword arguments that select the method in the solver.
    """

    method: NearFieldMethod
    requested: NearFieldOption
    solver: NearFieldSolver
    kernel_family: KernelFamily
    dim: int
    quad_order: int
    tol: float
    adaptive: bool
    target: ExecutionTarget
    execution: NearFieldExecution
    density: DensityKind
    rationale: str
    alternatives: tuple[NearFieldAlternative, ...]
    estimate: NearFieldEstimate | None = None
    config_hints: dict[str, Any] = field(default_factory=dict)

    @property
    def supported_methods(self) -> tuple[NearFieldMethod, ...]:
        """All methods that an explicit request would accept here."""
        names = {self.method} | {a.method for a in self.alternatives if a.supported}
        return tuple(name for name in NEAR_FIELD_REGISTRY if name in names)


#: Note for the tables that are integrated from a mixture of Gaussians.
_LARGE_KAPPA_NOTE = (
    "for the Yukawa kernel the build fails or needs gigabytes from about "
    "kappa * box size = 20 on; use 'sog' there"
)


def _uniform(**kwargs: Any) -> NearFieldCapability:
    return NearFieldCapability(
        solver="uniform",
        kernels=("laplace", "yukawa"),
        dims=(3,),
        adaptive=False,
        targets=("cpu",),
        dtypes=("fp64",),
        executions=("c",),
        min_quad_order=2,
        **kwargs,
    )


#: All near-field methods, one entry per method.
NEAR_FIELD_REGISTRY: dict[NearFieldMethod, NearFieldMethodSpec] = {
    "folded_pde": NearFieldMethodSpec(
        name="folded_pde",
        module="volumential.fmm.list1_fold",
        entry_point="List1FoldPlan",
        folded=True,
        needs_resolved_density=True,
        storage="compressed matrices, folded copies of them, work arrays",
        summary=(
            "PDE-conforming tables; mirrored neighbours share one matrix product."
        ),
        capabilities=(
            _uniform(note=_LARGE_KAPPA_NOTE),
            NearFieldCapability(
                solver="wrangler",
                kernels=_COMPRESSED_KERNELS,
                dims=(2, 3),
                adaptive=True,
                targets=("cpu", "gpu"),
                dtypes=("fp64", "fp32", "complex128", "complex64"),
                note="not timed on a GPU; needs orbit-resident tables",
                min_quad_order=2,
            ),
        ),
    ),
    "pde": NearFieldMethodSpec(
        name="pde",
        module="volumential.fmm.pde_conforming",
        entry_point="PDEConformingConfig",
        folded=False,
        needs_resolved_density=True,
        storage="compressed matrices",
        summary="PDE-conforming tables, one matrix product per neighbour.",
        capabilities=(
            _uniform(note=_LARGE_KAPPA_NOTE),
            NearFieldCapability(
                solver="wrangler",
                kernels=_COMPRESSED_KERNELS,
                dims=(2, 3),
                adaptive=True,
                targets=("cpu", "gpu"),
                dtypes=("fp64", "fp32", "fp16", "complex128", "complex64"),
                min_quad_order=2,
            ),
        ),
    ),
    "folded_svd": NearFieldMethodSpec(
        name="folded_svd",
        module="volumential.fmm.list1_factored_table",
        entry_point="List1FactoredTable",
        folded=True,
        needs_resolved_density=False,
        storage="low-rank factors, folded copies of the matrices, work arrays",
        summary=(
            "Tables cut to low rank at rounding level; mirrored neighbours share "
            "one matrix product."
        ),
        capabilities=(_uniform(note=_LARGE_KAPPA_NOTE),),
    ),
    "svd": NearFieldMethodSpec(
        name="svd",
        module="volumential.fmm.list1_factored_table",
        entry_point="List1FactoredTable",
        folded=False,
        needs_resolved_density=False,
        storage="low-rank factors",
        summary=(
            "Tables cut to low rank at rounding level, one product per neighbour."
        ),
        capabilities=(_uniform(note=_LARGE_KAPPA_NOTE),),
    ),
    "sog": NearFieldMethodSpec(
        name="sog",
        module="volumential.fmm.list1_sog_table",
        entry_point="List1SOGTable",
        folded=False,
        needs_resolved_density=False,
        storage="one-dimensional factors, less than 0.1 MB, and work arrays",
        summary=(
            "Sum of Gaussians with one-dimensional factors, no 3D matrices. The "
            "error follows the tolerance down to about 1e-12."
        ),
        capabilities=(
            _uniform(
                note="also builds for Yukawa kernels with a large kappa * box "
                "size, where the other tables fail"
            ),
            NearFieldCapability(
                solver="wrangler",
                kernels=("laplace", "yukawa", "helmholtz"),
                dims=(2, 3),
                adaptive=True,
                targets=("cpu",),
                dtypes=("fp64", "complex128"),
                executions=("c",),
                min_quad_order=2,
                note=(
                    "2:1-graded adaptive trees via "
                    "List1SOGTable.apply_adaptive_tree and FastSOGList1Engine"
                ),
            ),
        ),
    ),
    "plain": NearFieldMethodSpec(
        name="plain",
        module="volumential.tables.table",
        entry_point="NearFieldInteractionTable",
        folded=False,
        needs_resolved_density=False,
        storage="the near-field table that the caller passes in",
        summary="The full near-field table, one matrix per kind of neighbour.",
        capabilities=(
            NearFieldCapability(
                solver="wrangler",
                kernels=_ALL_KERNELS,
                dims=(1, 2, 3),
                adaptive=True,
                targets=("cpu", "gpu"),
                dtypes=("fp64", "fp32", "fp16", "complex128", "complex64"),
                note="no fp16 tables; with fp16 the wrangler works in fp32",
            ),
        ),
    ),
}


def validate_near_field(value: Any) -> NearFieldOption:
    """Return *value* if it is a value of the option ``near_field``, else raise."""
    if isinstance(value, str) and value in get_args(NearFieldOption):
        return cast("NearFieldOption", value)
    names = ", ".join(repr(v) for v in get_args(NearFieldOption))
    raise ValueError(f"near_field must be one of {names}; got {value!r}")


def validate_density_kind(value: Any) -> DensityKind:
    """Return *value* if it is ``"resolved"`` or ``"any"``, else raise."""
    if isinstance(value, str) and value in get_args(DensityKind):
        return cast("DensityKind", value)
    raise ValueError(f"density must be 'resolved' or 'any', got {value!r}")


# {{{ memory estimates


def _parity_counts(quad_order: int) -> tuple[list[int], list[int], list[int]]:
    """Count modes by parity class: active and muted source modes, and nodes.

    A Chebyshev mode is muted if it has degree 4 or more on every axis. The
    third list has the even and odd parts of functions on the nodes.
    """
    q = quad_order
    # By number of odd axes; the first entry counts even degrees.
    all_1d = (q + 1) // 2, q // 2
    muted_1d = max(0, (q + 1) // 2 - 2), max(0, q // 2 - 2)
    odd = [mask.bit_count() for mask in range(8)]
    nodes = [all_1d[0] ** (3 - n) * all_1d[1] ** n for n in odd]
    muted = [muted_1d[0] ** (3 - n) * muted_1d[1] ** n for n in odd]
    active = [a - m for a, m in zip(nodes, muted, strict=True)]
    return active, muted, nodes


def _low_rank_sum(quad_order: int, n_src: int) -> int:
    """Return an upper bound for the sum of the three ranks of ``"svd"``.

    The two terms bound the ranks measured at orders 2 to 12 for the Laplace
    kernel and the Yukawa kernel up to ``kappa * box size = 5``.
    """
    q = quad_order
    return min(3 * n_src, max(130 * q - 280, math.ceil(8.9 * q * q)))


def estimate_near_field_memory(
    method: NearFieldMethod,
    *,
    quad_order: int,
    n_boxes: int,
    tol: float = 1.0e-9,
    n_threads: int = 1,
) -> NearFieldEstimate:
    """Estimate the memory of *method* in the uniform 3D solver.

    This counts all arrays that the table and the solver keep for the near field
    of a real kernel, from the sizes of the modes and of the grid, and adds a
    margin. The estimate is an upper bound for what
    ``solver.near_field_report()`` counts after a solve, as long as solvers of
    other grid sizes do not share the table. The result of a solve and other
    arrays that live only during it are not counted, except the two arrays of
    the sum of Gaussians. Arrays that live only during the build and the
    process-wide caches of the build are not counted either.

    :raises ValueError: for ``"plain"``, which the uniform solver does not have.
    """
    q = int(quad_order)
    n_q = q**3
    if method == "sog":
        n_terms = 24 + 2.0 * q + 3.5 * max(0.0, -math.log10(tol))
        return NearFieldEstimate(
            table_bytes=int(16 * n_terms * q * q) + 4096,
            work_bytes=16 * n_boxes * n_q,
        )
    if method not in ("pde", "folded_pde", "svd", "folded_svd"):
        raise ValueError(f"no memory estimate for near-field method {method!r}")
    from volumential.fmm.list1_factored_table import (
        _default_harm_deg_3d,
        _solid_harmonic_axis_parities_3d,
    )

    active, muted, nodes = _parity_counts(q)
    m_src = sum(active)
    n_oct = ((q + 1) // 2) ** 3
    table = 2 * q * q + sum(a * m for a, m in zip(active, muted, strict=True))
    # Index and sign arrays of the apply, in bytes.
    small = 8 * (17 * m_src + 11 * n_q)
    if method in ("pde", "folded_pde"):
        par = _solid_harmonic_axis_parities_3d(_default_harm_deg_3d(q))
        targets = [min(par.count(k), nodes[k]) for k in range(8)]
        m_tgt = sum(targets)
        table += 3 * m_src * m_tgt + n_oct * (m_tgt + n_q)
        table += sum(a * t + 5 * t * t for a, t in zip(active, targets, strict=True))
        small += 8 * 10 * m_tgt
    else:
        targets = nodes
        m_tgt = n_q
        half = (q + 1) // 2
        table += _low_rank_sum(q, m_src) * (m_src + n_q)
        table += half * (half + 1) * (half + 2) // 6 * n_q
        # The 48 symmetries of the box and the 26 neighbours permute the nodes.
        small += 8 * (48 + 1 + 26) * n_q
    if method in ("pde", "svd"):
        work = 8 * n_boxes * (m_src + m_tgt)
        work += 4 * 26 * n_q if method == "svd" else 0
    else:
        from volumential.fmm.list1_fold import fold_plan_bytes

        groups = [0, *range(1, 8)] if method == "folded_pde" else [*range(1, 8)]
        work = fold_plan_bytes(
            active, targets, groups, n_boxes=n_boxes, n_threads=n_threads
        )
        if method == "folded_svd":
            # The own box has a plan on all modes, and the nodes have an index.
            work += 8 * n_boxes * n_q + fold_plan_bytes(
                nodes, targets, [0], n_boxes=n_boxes, n_threads=n_threads
            )
            work += 8 * (8 * n_oct + 2 * n_q) + 4 * 26 * n_q
        work += work // 20
    return NearFieldEstimate(
        table_bytes=int(1.02 * (8 * table + small)) + 4096,
        work_bytes=int(work) + 4096,
    )


# }}}


# {{{ the choice


def _unsupported_reason(
    spec: NearFieldMethodSpec,
    *,
    solver: NearFieldSolver,
    family: KernelFamily,
    dim: int,
    adaptive: bool,
    target: ExecutionTarget,
    execution: NearFieldExecution,
    quad_order: int,
    dtype: NearFieldDtype,
    density: DensityKind,
) -> str | None:
    """Return why *spec* cannot serve the problem, ``None`` if it can."""
    cap = spec.capability(solver)
    if cap is None:
        if solver == "wrangler":
            return "only the uniform solver has it, which does not take trees"
        return "only the wranglers have it"
    if adaptive and not cap.adaptive:
        return "it does not run on adaptive trees"
    if dim not in cap.dims:
        return f"it does not run in {dim}D"
    if family not in cap.kernels:
        return f"it does not support the kernel family {family!r}"
    if target not in cap.targets:
        return f"it does not run on a {target.upper()} in this solver"
    if execution not in cap.executions:
        names = " or ".join(repr(name) for name in cap.executions)
        return f"this solver needs execution={names}, and {execution!r} was given"
    if quad_order < cap.min_quad_order:
        return f"it needs quadrature order {cap.min_quad_order} or more"
    if dtype not in cap.dtypes:
        return f"it does not support {dtype}"
    if density == "any" and spec.needs_resolved_density:
        return "it needs a resolved density, and density='any' was given"
    if spec.folded and solver == "uniform":
        from volumential.fmm.list1_fold import native_c_available

        if not native_c_available():
            return "it needs a working C99 compiler"
    return None


#: Threads from which the sum of Gaussians was measured to be faster than the
#: unfolded tables, whose matrix products gain less from threads.
_SOG_MIN_THREADS: int = 4


def _uniform_order(
    *, quad_order: int, n_boxes: int, n_threads: int
) -> tuple[list[NearFieldMethod], str]:
    """Return the methods of the uniform solver, the fastest first, and why.

    The order is that of the measured near-field times (see the user guide).
    """
    from volumential.fmm.list1_fold import auto_folds_uniform_grid

    if not auto_folds_uniform_grid(quad_order=quad_order, n_boxes=n_boxes):
        return ["pde", "svd", "folded_pde", "folded_svd", "sog"], (
            "folding is not the default at order 2 and on very small grids, where "
            "a solve takes about a millisecond with either method"
        )
    why = "it is the first of the usual order of the timings that is allowed here"
    if n_threads >= _SOG_MIN_THREADS:
        return ["folded_pde", "folded_svd", "sog", "pde", "svd"], why
    return ["folded_pde", "folded_svd", "pde", "sog", "svd"], why


def _wrangler_order(
    *,
    dim: int,
    quad_order: int,
    execution: NearFieldExecution,
    dtype: NearFieldDtype,
) -> tuple[list[NearFieldMethod], str]:
    """Return the methods of the wranglers in the order of the default, and why."""
    min_order = 4 if dim == 3 else 3
    if quad_order < min_order:
        return ["plain", "pde", "folded_pde", "sog"], (
            f"below order {min_order} in {dim}D the compressed tables can be less "
            "accurate than the plain ones"
        )
    if execution == "c" and dim == 3 and dtype != "fp16":
        return ["folded_pde", "pde", "plain", "sog"], (
            "compressed tables, and with compiled C in 3D sharing products between "
            "mirrored neighbours was measured to be faster"
        )
    if dim == 3:
        why = (
            "it does not read fp16 tables"
            if dtype == "fp16"
            else "it is timed with compiled C only"
        )
        return ["pde", "folded_pde", "plain", "sog"], (
            f"compressed tables; folding is not the default here because {why}"
        )
    return ["pde", "folded_pde", "plain", "sog"], (
        "compressed tables; folding is not timed in 2D"
    )


def _megabytes(n_bytes: int) -> str:
    return f"{n_bytes / 1e6:.3g} MB"


def select_near_field_method(
    kernel: Any = "laplace",
    *,
    quad_order: int,
    dim: int = 3,
    tol: float = 1.0e-9,
    adaptive: bool = False,
    target: str = "cpu",
    execution: NearFieldExecution | None = None,
    dtype: NearFieldDtype = "fp64",
    density: DensityKind = "resolved",
    n_boxes: int = 512,
    n_threads: int = 1,
    max_memory_bytes: int | None = None,
    solver: NearFieldSolver | None = None,
    near_field: NearFieldOption = "auto",
) -> NearFieldChoice:
    """Choose the near-field method for a problem and say why.

    :arg kernel: Kernel family name or kernel object, as for
        :func:`~volumential.fmm.engine_selection.select_far_field_engine`.
    :arg quad_order: Quadrature order per box axis.
    :arg tol: Tolerance of the solver. ``"sog"`` is built for it, and the error
        of the other methods does not depend on it.
    :arg adaptive: Whether the tree is adaptive.
    :arg target: ``"cpu"`` or ``"gpu"``.
    :arg execution: ``"c"`` or ``"opencl"``; the default is compiled C on a CPU.
        The uniform solver has compiled C only.
        The wranglers use OpenCL on a CPU too, unless ``backend="loopty-c"`` is
        in their PDE-conforming configuration.
    :arg density: ``"resolved"``, or ``"any"`` if nothing is known about the
        density. ``"any"`` rules the PDE-conforming tables out.
    :arg n_boxes: Number of leaf boxes, used on uniform grids.
    :arg n_threads: Number of threads, on uniform grids.
    :arg max_memory_bytes: Limit for tables, copies and work arrays, held against
        :func:`estimate_near_field_memory`. Only the uniform solver has
        estimates.
    :arg solver: ``"uniform"`` or ``"wrangler"``. The default is the uniform
        solver where it can run, else the wranglers.
    :arg near_field: ``"auto"``, or a method, which is then checked and never
        replaced by another one.
    :raises NearFieldUnsupportedError: if the requested method cannot serve the
        problem, or if no method can. The message names the methods that can.
    """
    if isinstance(dim, bool) or not isinstance(dim, int) or dim not in (1, 2, 3):
        raise ValueError(f"dim must be 1, 2, or 3, got {dim!r}")
    if (
        isinstance(quad_order, bool)
        or int(quad_order) != quad_order
        or quad_order < 1
    ):
        raise ValueError(f"quad_order must be an integer >= 1, got {quad_order!r}")
    q = int(quad_order)
    tol_val = float(tol)
    if not math.isfinite(tol_val) or not (0.0 < tol_val < 1.0):
        raise ValueError(f"tol must lie in (0, 1), got {tol!r}")
    requested = validate_near_field(near_field)
    density = validate_density_kind(density)
    if dtype not in get_args(NearFieldDtype):
        raise ValueError(
            f"dtype must be one of {get_args(NearFieldDtype)}, got {dtype!r}"
        )
    family = _kernel_family(kernel)
    where = _normalize_target(target)
    if execution is None:
        execution = "c" if where == "cpu" else "opencl"
    if execution not in get_args(NearFieldExecution):
        raise ValueError(f"execution must be 'c' or 'opencl', got {execution!r}")
    if where == "gpu" and execution == "c":
        raise ValueError("execution='c' does not run on a GPU")
    adaptive = bool(adaptive)
    if solver is None:
        fits = (
            not adaptive
            and dim == 3
            and q >= 2
            and family in ("laplace", "yukawa")
            and where == "cpu"
            and execution == "c"
            and dtype == "fp64"
        )
        solver = "uniform" if fits else "wrangler"
    elif solver not in get_args(NearFieldSolver):
        raise ValueError(f"solver must be 'uniform' or 'wrangler', got {solver!r}")
    if solver == "uniform" and q < 2:
        raise ValueError(f"the uniform solver needs quad_order >= 2, got {q}")
    if max_memory_bytes is not None:
        if solver != "uniform":
            raise ValueError(
                "max_memory_bytes needs the uniform solver; on other trees the "
                "memory depends on the tree and is not estimated"
            )
        if not max_memory_bytes > 0:
            raise ValueError(
                f"max_memory_bytes must be positive, got {max_memory_bytes!r}"
            )

    reasons: dict[NearFieldMethod, str | None] = {
        name: _unsupported_reason(
            spec,
            solver=solver,
            family=family,
            dim=dim,
            adaptive=adaptive,
            target=where,
            execution=execution,
            quad_order=q,
            dtype=dtype,
            density=density,
        )
        for name, spec in NEAR_FIELD_REGISTRY.items()
    }
    estimates: dict[NearFieldMethod, NearFieldEstimate] = {}
    order: list[NearFieldMethod]
    if solver == "wrangler":
        order, why = _wrangler_order(
            dim=dim, quad_order=q, execution=execution, dtype=dtype
        )
    else:
        order, why = _uniform_order(
            quad_order=q, n_boxes=n_boxes, n_threads=n_threads
        )
        for name in order:
            estimates[name] = estimate_near_field_memory(
                name, quad_order=q, n_boxes=n_boxes, tol=tol_val, n_threads=n_threads
            )
            total = estimates[name].total_bytes
            if (
                reasons[name] is None
                and max_memory_bytes is not None
                and total > max_memory_bytes
            ):
                reasons[name] = (
                    f"it needs about {_megabytes(total)}, more than the limit of "
                    f"{_megabytes(max_memory_bytes)}"
                )
    supported = [name for name in NEAR_FIELD_REGISTRY if reasons[name] is None]

    where_text = "uniform solver" if solver == "uniform" else "wranglers"
    tree = "adaptive tree, " if adaptive else ""
    problem = f"{dim}D {family}, order {q}, {tree}{where.upper()}, {where_text}"
    names = ", ".join(repr(n) for n in supported) or "none"
    if requested != "auto" and reasons[requested] is not None:
        raise NearFieldUnsupportedError(
            f"near_field={requested!r} is not supported for {problem}: "
            f"{reasons[requested]}. Supported here: {names}."
        )
    if not supported:
        raise NearFieldUnsupportedError(
            f"no near-field method supports {problem}: "
            + "; ".join(f"{name}: {why}" for name, why in reasons.items())
        )

    method: NearFieldMethod
    if requested != "auto":
        method = cast("NearFieldMethod", requested)
        why = "it was asked for"
    else:
        method = next(name for name in order if reasons[name] is None)
        passed_over = [
            f"{name!r} ({reasons[name]})" for name in order[: order.index(method)]
        ]
        if passed_over:
            if solver == "wrangler":
                why = "it is the first of the usual order that can serve the problem"
            why += "; ruled out: " + ", ".join(passed_over)
    slower = "it is later in the order of the timings" if solver == "uniform" else ""
    alternatives = tuple(
        NearFieldAlternative(
            method=name,
            supported=reasons[name] is None,
            reason=reasons[name]
            or (
                "another method was asked for"
                if requested != "auto"
                else slower or "it is not the default here"
            ),
            estimate=estimates.get(name),
        )
        for name in NEAR_FIELD_REGISTRY
        if name != method
    )
    hints: dict[str, Any] = {"near_field": method}
    if solver == "wrangler" and execution == "c" and method in ("pde", "folded_pde"):
        hints["pde_conforming"] = {"backend": "loopty-c"}
    return NearFieldChoice(
        method=method,
        requested=requested,
        solver=solver,
        kernel_family=family,
        dim=dim,
        quad_order=q,
        tol=tol_val,
        adaptive=adaptive,
        target=where,
        execution=execution,
        density=density,
        rationale=f"{method!r} for {problem}: {why}.",
        alternatives=alternatives,
        estimate=estimates.get(method),
        config_hints=hints,
    )


# }}}


def format_near_field_table() -> str:
    """Return :data:`NEAR_FIELD_REGISTRY` as a Markdown table."""
    lines = [
        "| Method | Uniform solver | Wranglers | Density | Stores |",
        "| --- | --- | --- | --- | --- |",
    ]
    for spec in NEAR_FIELD_REGISTRY.values():
        cells = []
        for solver in get_args(NearFieldSolver):
            cap = spec.capability(solver)
            if cap is None:
                cells.append("no")
                continue
            dims = "/".join(f"{d}D" for d in cap.dims)
            trees = "all trees" if cap.adaptive else "uniform"
            cells.append(f"{dims}, {trees}, {' and '.join(cap.targets)}")
        density = "resolved" if spec.needs_resolved_density else "any"
        row = [f"`{spec.name}`", *cells, density, spec.storage]
        lines.append(f"| {' | '.join(row)} |")
    return "\n".join(lines)


__all__ = [
    "NEAR_FIELD_REGISTRY",
    "DensityKind",
    "NearFieldAlternative",
    "NearFieldCapability",
    "NearFieldChoice",
    "NearFieldDtype",
    "NearFieldEstimate",
    "NearFieldExecution",
    "NearFieldMethod",
    "NearFieldMethodSpec",
    "NearFieldOption",
    "NearFieldSolver",
    "NearFieldUnsupportedError",
    "estimate_near_field_memory",
    "format_near_field_table",
    "refuse_near_field_method",
    "select_near_field_method",
    "validate_density_kind",
    "validate_near_field",
]
