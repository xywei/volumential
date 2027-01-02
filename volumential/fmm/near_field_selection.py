# SPDX-License-Identifier: MIT
"""Near-field (List 1) methods and deterministic selection between them."""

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
#: What is known about the density.
DensityKind = Literal["resolved", "any"]
#: Compiled C or OpenCL.
NearFieldExecution = Literal["c", "opencl"]
#: Number types of the near field.
NearFieldDtype = Literal["fp64", "fp32", "fp16", "complex128", "complex64"]

_ALL_KERNELS: tuple[KernelFamily, ...] = get_args(KernelFamily)
_COMPRESSED_KERNELS: tuple[KernelFamily, ...] = (
    "laplace", "yukawa", "helmholtz", "biharmonic", "stokes", "navier",
)
_DT_NO_FP16: tuple[NearFieldDtype, ...] = ("fp64", "fp32", "complex128", "complex64")
_DT_ALL: tuple[NearFieldDtype, ...] = (
    "fp64", "fp32", "fp16", "complex128", "complex64",
)
_LARGE_KAPPA_NOTE = (
    "for the Yukawa kernel the build fails or needs gigabytes from about "
    "kappa * box size = 20 on; use 'sog' there"
)
_SOG_MIN_THREADS: int = 4


def _kernel_family(kernel: Any) -> KernelFamily:
    try:
        return normalize_kernel_family(kernel)
    except ValueError:
        if not isinstance(kernel, str) and hasattr(kernel, "get_base_kernel"):
            return "custom"
        raise


class NearFieldUnsupportedError(ValueError):
    """The near-field method that was asked for cannot serve this problem."""


def refuse_near_field_method(
    method: NearFieldMethod, reason: str, supported: Sequence[NearFieldMethod]
) -> NearFieldUnsupportedError:
    """Return the error for a named *method* that cannot serve a problem."""
    names = ", ".join(repr(name) for name in supported) or "none"
    return NearFieldUnsupportedError(
        f"near_field={method!r} is not supported for this problem: {reason}. "
        f"Supported here: {names}."
    )


@dataclass(frozen=True)
class NearFieldCapability:
    """Where one solver can use a near-field method."""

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
    """Specification of one near-field method."""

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
    """Estimated memory of a method before anything is built."""

    table_bytes: int
    work_bytes: int

    @property
    def total_bytes(self) -> int:
        """Sum of table and work bytes."""
        return self.table_bytes + self.work_bytes


@dataclass(frozen=True)
class NearFieldAlternative:
    """A near-field method that was not chosen, with its reason."""

    method: NearFieldMethod
    supported: bool
    reason: str
    estimate: NearFieldEstimate | None = None


@dataclass(frozen=True)
class NearFieldChoice:
    """Outcome of :func:`select_near_field_method`."""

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


def _uniform_cap(note: str = _LARGE_KAPPA_NOTE) -> NearFieldCapability:
    return NearFieldCapability(
        "uniform", ("laplace", "yukawa"), (3,), False, ("cpu",), ("fp64",),
        note, ("c",), 2,
    )


def _wrangler_cap(
    kernels: tuple[KernelFamily, ...], dims: tuple[int, ...],
    dtypes: tuple[NearFieldDtype, ...], *, note: str = "", min_q: int = 2,
) -> NearFieldCapability:
    return NearFieldCapability(
        "wrangler", kernels, dims, True, ("cpu", "gpu"), dtypes, note,
        ("c", "opencl"), min_q,
    )


_SPEC_ROWS: tuple[tuple[Any, ...], ...] = (
    ("folded_pde", "volumential.fmm.list1_fold", "List1FoldPlan", True, True,
     "compressed matrices, folded copies of them, work arrays",
     "PDE-conforming tables; mirrored neighbours share one matrix product.",
     (_uniform_cap(), _wrangler_cap(
         _COMPRESSED_KERNELS, (2, 3), _DT_NO_FP16,
         note="not timed on a GPU; needs orbit-resident tables",
     ))),
    ("pde", "volumential.fmm.pde_conforming", "PDEConformingConfig", False, True,
     "compressed matrices",
     "PDE-conforming tables, one matrix product per neighbour.",
     (_uniform_cap(), _wrangler_cap(_COMPRESSED_KERNELS, (2, 3), _DT_ALL))),
    ("folded_svd", "volumential.fmm.list1_factored_table", "List1FactoredTable",
     True, False, "low-rank factors, folded copies of the matrices, work arrays",
     "Tables cut to low rank at rounding level; mirrored neighbours share "
     "one matrix product.", (_uniform_cap(),)),
    ("svd", "volumential.fmm.list1_factored_table", "List1FactoredTable",
     False, False, "low-rank factors",
     "Tables cut to low rank at rounding level, one product per neighbour.",
     (_uniform_cap(),)),
    ("sog", "volumential.fmm.list1_sog_table", "List1SOGTable", False, False,
     "one-dimensional factors, less than 0.1 MB, and work arrays",
     "Sum of Gaussians with one-dimensional factors, no 3D matrices. The "
     "error follows the tolerance down to about 1e-12.",
     (_uniform_cap(
         "adaptive trees are not supported; also builds for Yukawa "
         "kernels with a large kappa * box size, where the other tables fail"
     ),)),
    ("plain", "volumential.tables.table", "NearFieldInteractionTable", False, False,
     "the near-field table that the caller passes in",
     "The full near-field table, one matrix per kind of neighbour.",
     (_wrangler_cap(
         _ALL_KERNELS, (1, 2, 3), _DT_ALL,
         note="no fp16 tables; with fp16 the wrangler works in fp32", min_q=1,
     ),)),
)
#: All near-field methods, one entry per method.
NEAR_FIELD_REGISTRY: dict[NearFieldMethod, NearFieldMethodSpec] = {
    row[0]: NearFieldMethodSpec(*row) for row in _SPEC_ROWS
}


def _validate_literal(name: str, value: Any, allowed: tuple[str, ...]) -> str:
    if isinstance(value, str) and value in allowed:
        return value
    opts = ", ".join(repr(v) for v in allowed)
    raise ValueError(f"{name} must be one of {opts}; got {value!r}")


def validate_near_field(value: Any) -> NearFieldOption:
    """Return *value* if it is a value of the option ``near_field``, else raise."""
    return cast("NearFieldOption", _validate_literal(
        "near_field", value, get_args(NearFieldOption)
    ))


def validate_density_kind(value: Any) -> DensityKind:
    """Return *value* if it is ``'resolved'`` or ``'any'``, else raise."""
    return cast("DensityKind", _validate_literal(
        "density", value, get_args(DensityKind)
    ))


def _parity_counts(quad_order: int) -> tuple[list[int], list[int], list[int]]:
    q = quad_order
    all_1d = (q + 1) // 2, q // 2
    muted_1d = max(0, all_1d[0] - 2), max(0, all_1d[1] - 2)
    odd = [mask.bit_count() for mask in range(8)]
    nodes = [all_1d[0] ** (3 - n) * all_1d[1] ** n for n in odd]
    muted = [muted_1d[0] ** (3 - n) * muted_1d[1] ** n for n in odd]
    return [a - m for a, m in zip(nodes, muted, strict=True)], muted, nodes


def estimate_near_field_memory(
    method: NearFieldMethod, *, quad_order: int, n_boxes: int,
    tol: float = 1.0e-9, n_threads: int = 1,
) -> NearFieldEstimate:
    """Estimate the memory of *method* in the uniform 3D solver."""
    q = int(quad_order)
    n_q = q**3
    if method == "sog":
        n_terms = 24 + 2.0 * q + 3.5 * max(0.0, -math.log10(tol))
        return NearFieldEstimate(
            int(16 * n_terms * q * q) + 4096, 16 * n_boxes * n_q
        )
    if method not in ("pde", "folded_pde", "svd", "folded_svd"):
        raise ValueError(f"no memory estimate for near-field method {method!r}")
    from volumential.fmm.list1_factored_table import (
        _default_harm_deg_3d,
        _solid_harmonic_axis_parities_3d,
    )

    active, muted, nodes = _parity_counts(q)
    m_src, half = sum(active), (q + 1) // 2
    n_oct = half**3
    table = 2 * q * q + sum(a * m for a, m in zip(active, muted, strict=True))
    small = 8 * (17 * m_src + 11 * n_q)
    if method in ("pde", "folded_pde"):
        par = _solid_harmonic_axis_parities_3d(_default_harm_deg_3d(q))
        targets = [min(par.count(k), nodes[k]) for k in range(8)]
        m_tgt = sum(targets)
        table += 3 * m_src * m_tgt + n_oct * (m_tgt + n_q)
        table += sum(a * t + 5 * t * t for a, t in zip(active, targets, strict=True))
        small += 8 * 10 * m_tgt
    else:
        targets, m_tgt = nodes, n_q
        rank_sum = min(3 * m_src, max(130 * q - 280, math.ceil(8.9 * q * q)))
        table += rank_sum * (m_src + n_q) + half * (half + 1) * (half + 2) // 6 * n_q
        small += 8 * 75 * n_q
    if method in ("pde", "svd"):
        work = 8 * n_boxes * (m_src + m_tgt) + (104 * n_q if method == "svd" else 0)
    else:
        from volumential.fmm.list1_fold import fold_plan_bytes

        grps = list(range(0 if method == "folded_pde" else 1, 8))
        work = fold_plan_bytes(
            active, targets, grps, n_boxes=n_boxes, n_threads=n_threads
        )
        if method == "folded_svd":
            work += 8 * n_boxes * n_q + fold_plan_bytes(
                nodes, targets, [0], n_boxes=n_boxes, n_threads=n_threads
            )
            work += 8 * (8 * n_oct + 2 * n_q) + 104 * n_q
        work += work // 20
    return NearFieldEstimate(
        int(1.02 * (8 * table + small)) + 4096, int(work) + 4096
    )


def _unsupported_reason(
    spec: NearFieldMethodSpec, *, solver: NearFieldSolver, family: KernelFamily,
    dim: int, adaptive: bool, target: ExecutionTarget, execution: NearFieldExecution,
    quad_order: int, dtype: NearFieldDtype, density: DensityKind,
) -> str | None:
    cap = spec.capability(solver)
    if cap is None:
        return (
            "only the uniform solver has it, which does not take trees"
            if solver == "wrangler" else "only the wranglers have it"
        )
    ex_names = " or ".join(repr(n) for n in cap.executions)
    checks = (
        (adaptive and not cap.adaptive, "it does not run on adaptive trees"),
        (dim not in cap.dims, f"it does not run in {dim}D"),
        (family not in cap.kernels,
         f"it does not support the kernel family {family!r}"),
        (target not in cap.targets,
         f"it does not run on a {target.upper()} in this solver"),
        (execution not in cap.executions,
         f"this solver needs execution={ex_names}, and {execution!r} was given"),
        (quad_order < cap.min_quad_order,
         f"it needs quadrature order {cap.min_quad_order} or more"),
        (dtype not in cap.dtypes, f"it does not support {dtype}"),
        (density == "any" and spec.needs_resolved_density,
         "it needs a resolved density, and density='any' was given"),
    )
    for bad, msg in checks:
        if bad:
            return msg
    if spec.folded and solver == "uniform":
        from volumential.fmm.list1_fold import native_c_available

        if not native_c_available():
            return "it needs a working C99 compiler"
    return None


def _method_order(
    solver: NearFieldSolver, *, dim: int, quad_order: int,
    execution: NearFieldExecution, dtype: NearFieldDtype,
    n_boxes: int, n_threads: int,
) -> tuple[list[NearFieldMethod], str]:
    if solver == "uniform":
        from volumential.fmm.list1_fold import auto_folds_uniform_grid

        if not auto_folds_uniform_grid(quad_order=quad_order, n_boxes=n_boxes):
            return ["pde", "svd", "folded_pde", "folded_svd", "sog"], (
                "folding is not the default at order 2 and on very small grids, "
                "where a solve takes about a millisecond with either method"
            )
        why = (
            "it is the first of the usual order of the timings that is allowed here"
        )
        return (
            ["folded_pde", "folded_svd", "sog", "pde", "svd"]
            if n_threads >= _SOG_MIN_THREADS
            else ["folded_pde", "folded_svd", "pde", "sog", "svd"]
        ), why
    min_q = 4 if dim == 3 else 3
    if quad_order < min_q:
        return ["plain", "pde", "folded_pde"], (
            f"below order {min_q} in {dim}D the compressed tables can be less "
            "accurate than the plain ones"
        )
    if execution == "c" and dim == 3 and dtype != "fp16":
        return ["folded_pde", "pde", "plain"], (
            "compressed tables, and with compiled C in 3D sharing products between "
            "mirrored neighbours was measured to be faster"
        )
    tail = (
        ("it does not read fp16 tables" if dtype == "fp16"
         else "it is timed with compiled C only")
        if dim == 3 else "folding is not timed in 2D"
    )
    return ["pde", "folded_pde", "plain"], (
        f"compressed tables; folding is not the default here because {tail}"
        if dim == 3 else f"compressed tables; {tail}"
    )


def select_near_field_method(
    kernel: Any = "laplace", *, quad_order: int, dim: int = 3, tol: float = 1.0e-9,
    adaptive: bool = False, target: str = "cpu",
    execution: NearFieldExecution | None = None, dtype: NearFieldDtype = "fp64",
    density: DensityKind = "resolved", n_boxes: int = 512, n_threads: int = 1,
    max_memory_bytes: int | None = None, solver: NearFieldSolver | None = None,
    near_field: NearFieldOption = "auto",
) -> NearFieldChoice:
    """Choose the near-field method for a problem and explain the choice."""
    if isinstance(dim, bool) or not isinstance(dim, int) or dim not in (1, 2, 3):
        raise ValueError(f"dim must be 1, 2, or 3, got {dim!r}")
    if (
        isinstance(quad_order, bool)
        or int(quad_order) != quad_order or quad_order < 1
    ):
        raise ValueError(f"quad_order must be an integer >= 1, got {quad_order!r}")
    q, tol_val = int(quad_order), float(tol)
    if not math.isfinite(tol_val) or not (0.0 < tol_val < 1.0):
        raise ValueError(f"tol must lie in (0, 1), got {tol!r}")
    requested = validate_near_field(near_field)
    density = validate_density_kind(density)
    _validate_literal("dtype", dtype, get_args(NearFieldDtype))
    family, where = _kernel_family(kernel), _normalize_target(target)
    adaptive = bool(adaptive)
    ex = ("c" if where == "cpu" else "opencl") if execution is None else execution
    _validate_literal("execution", ex, get_args(NearFieldExecution))
    execution = cast("NearFieldExecution", ex)
    if where == "gpu" and execution == "c":
        raise ValueError("execution='c' does not run on a GPU")
    if solver is None:
        fits = (
            not adaptive and dim == 3 and q >= 2 and family in ("laplace", "yukawa")
            and where == "cpu" and execution == "c" and dtype == "fp64"
        )
        solver = "uniform" if fits else "wrangler"
    else:
        _validate_literal("solver", solver, get_args(NearFieldSolver))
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
            spec, solver=solver, family=family, dim=dim, adaptive=adaptive,
            target=where, execution=execution, quad_order=q, dtype=dtype,
            density=density,
        )
        for name, spec in NEAR_FIELD_REGISTRY.items()
    }
    order, why = _method_order(
        solver, dim=dim, quad_order=q, execution=execution, dtype=dtype,
        n_boxes=n_boxes, n_threads=n_threads,
    )
    estimates: dict[NearFieldMethod, NearFieldEstimate] = {}
    if solver == "uniform":
        for name in order:
            est = estimate_near_field_memory(
                name, quad_order=q, n_boxes=n_boxes, tol=tol_val,
                n_threads=n_threads,
            )
            estimates[name] = est
            if (
                reasons[name] is None
                and max_memory_bytes is not None
                and est.total_bytes > max_memory_bytes
            ):
                reasons[name] = (
                    f"it needs about {est.total_bytes / 1e6:.3g} MB, more than the "
                    f"limit of {max_memory_bytes / 1e6:.3g} MB"
                )

    supported = [n for n in NEAR_FIELD_REGISTRY if reasons[n] is None]
    where_txt = "uniform solver" if solver == "uniform" else "wranglers"
    tree_txt = "adaptive tree, " if adaptive else ""
    problem = f"{dim}D {family}, order {q}, {tree_txt}{where.upper()}, {where_txt}"
    names = ", ".join(repr(n) for n in supported) or "none"
    if requested != "auto" and reasons[requested] is not None:
        raise NearFieldUnsupportedError(
            f"near_field={requested!r} is not supported for {problem}: "
            f"{reasons[requested]}. Supported here: {names}."
        )
    if not supported:
        raise NearFieldUnsupportedError(
            f"no near-field method supports {problem}: "
            + "; ".join(f"{n}: {r}" for n, r in reasons.items())
        )
    method: NearFieldMethod
    if requested != "auto":
        method = cast("NearFieldMethod", requested)
        why = "it was asked for"
    else:
        method = next(n for n in order if reasons[n] is None)
        passed = [f"{n!r} ({reasons[n]})" for n in order[: order.index(method)]]
        if passed:
            if solver == "wrangler":
                why = "it is the first of the usual order that can serve the problem"
            why += "; ruled out: " + ", ".join(passed)
    fallback_msg = (
        "another method was asked for" if requested != "auto"
        else ("it is later in the order of the timings" if solver == "uniform"
              else "it is not the default here")
    )
    alts = tuple(
        NearFieldAlternative(
            n, reasons[n] is None, reasons[n] or fallback_msg, estimates.get(n)
        )
        for n in NEAR_FIELD_REGISTRY if n != method
    )
    hints: dict[str, Any] = {"near_field": method}
    if solver == "wrangler" and execution == "c" and method in ("pde", "folded_pde"):
        hints["pde_conforming"] = {"backend": "loopty-c"}
    return NearFieldChoice(
        method, requested, solver, family, dim, q, tol_val, adaptive, where,
        execution, density, f"{method!r} for {problem}: {why}.", alts,
        estimates.get(method), hints,
    )


def format_near_field_table() -> str:
    """Return :data:`NEAR_FIELD_REGISTRY` as a Markdown table."""
    lines = [
        "| Method | Uniform solver | Wranglers | Density | Stores |",
        "| --- | --- | --- | --- | --- |",
    ]
    for s in NEAR_FIELD_REGISTRY.values():
        cells = [
            "no" if (c := s.capability(sv)) is None else (
                f"{'/'.join(f'{d}D' for d in c.dims)}, "
                f"{'all trees' if c.adaptive else 'uniform'}, "
                f"{' and '.join(c.targets)}"
            )
            for sv in get_args(NearFieldSolver)
        ]
        dens = "resolved" if s.needs_resolved_density else "any"
        lines.append(f"| `{s.name}` | {' | '.join([*cells, dens, s.storage])} |")
    return "\n".join(lines)


__all__ = [
    "NEAR_FIELD_REGISTRY", "DensityKind", "NearFieldAlternative",
    "NearFieldCapability", "NearFieldChoice", "NearFieldDtype",
    "NearFieldEstimate", "NearFieldExecution", "NearFieldMethod",
    "NearFieldMethodSpec", "NearFieldOption", "NearFieldSolver",
    "NearFieldUnsupportedError", "estimate_near_field_memory",
    "format_near_field_table", "refuse_near_field_method",
    "select_near_field_method", "validate_density_kind", "validate_near_field",
]
