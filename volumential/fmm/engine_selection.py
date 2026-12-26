# SPDX-License-Identifier: MIT
"""Deterministic far-field engine selection and consolidation registry.

Volumential includes multiple far-field FMM and multilevel kernel-splitting
engines spanning static elliptic PDEs, screened potentials, oscillatory wave
equations, vector systems, and arbitrary symbolic kernels.  Rather than
requiring users to guess among overlapping prototypes, this module defines:

* :data:`ENGINE_REGISTRY` — the canonical inventory of every far-field engine
  in :mod:`volumential.fmm` and :mod:`volumential.dmk`, together with its
  maturity status (``"production"``, ``"experimental"``, or ``"legacy"``),
  supported kernels, dimensions, execution targets, and fallback path.
* :class:`EngineSpec` and :class:`EngineChoice` — immutable metadata records
  describing each registered engine and the outcome of a selection query.
* :func:`select_far_field_engine` — a deterministic rule mapping
  ``(kernel, dim, tol, kh, adaptive, target)`` to **one** canonical recommended
  engine, its mathematical rationale, recommended configuration hints, and an
  explicit loop-free fallback chain.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any, Literal


#: Lifecycle maturity tier of a registered far-field engine.
EngineStatus = Literal["production", "experimental", "legacy"]

#: Target execution device class.
ExecutionTarget = Literal["cpu", "gpu"]

#: Normalized frequency or screening regime (:math:`kH` or :math:`\kappa H`).
FrequencyRegime = Literal[
    "static",
    "low",
    "intermediate",
    "wideband",
    "high",
    "screened_moderate",
    "screened_strong",
]

#: Canonical kernel families recognized by :func:`select_far_field_engine`.
KernelFamily = Literal[
    "laplace",
    "yukawa",
    "helmholtz",
    "biharmonic",
    "stokes",
    "navier",
    "maxwell",
    "polyharmonic",
    "convection_diffusion",
    "anisotropic_elliptic",
    "custom",
]

#: Canonical far-field engine identifiers registered in :data:`ENGINE_REGISTRY`.
EngineName = Literal[
    "exp_m2l",
    "taylor_m2l",
    "orthonormal_pde_m2l",
    "box_dmk",
    "dmk",
    "wideband_clenshaw",
    "directional_parabolic",
    "pyfmmlib",
    "sumpy",
    "flatiron_fmm",
]

#: Maximum dimensionless :math:`kH` treated as low-frequency sub-wavelength.
LOW_FREQ_KH_MAX: float = 1.0

#: Dimensionless :math:`kH` crossover to wideband Clenshaw :math:`T_L` M2L.
WIDEBAND_KH_SWITCH: float = 4.0

#: Dimensionless :math:`kH` threshold for the deep high-frequency regime.
HIGH_FREQ_KH_MIN: float = 16.0

#: Dimensionless :math:`\kappa H` threshold for moderate Yukawa screening.
YUKAWA_MODERATE_KH_MIN: float = 1.0

#: Dimensionless :math:`\kappa H` threshold for strongly screened directional Yukawa.
YUKAWA_STRONG_KH_MIN: float = 8.0

#: Tolerance threshold at or below which unconditionally well-conditioned
#: orthonormal Legendre PDE bases (:math:`\kappa_2(Q) = 1`) are preferred.
HIGH_ACCURACY_TOL_THRESHOLD: float = 1.0e-10

_STRICTLY_STATIC_KERNELS: frozenset[KernelFamily] = frozenset(
    {"laplace", "biharmonic", "stokes", "polyharmonic"}
)

_OSCILLATORY_KERNELS: frozenset[KernelFamily] = frozenset({"helmholtz", "maxwell"})

_KERNEL_ALIASES: dict[str, KernelFamily] = {
    "laplace": "laplace",
    "laplacian": "laplace",
    "poisson": "laplace",
    "harmonic": "laplace",
    "yukawa": "yukawa",
    "screened_laplace": "yukawa",
    "screened_poisson": "yukawa",
    "modified_helmholtz": "yukawa",
    "helmholtz": "helmholtz",
    "biharmonic": "biharmonic",
    "stokes": "stokes",
    "stokeslet": "stokes",
    "stresslet": "stokes",
    "brinkman": "stokes",
    "brinkmanlet": "stokes",
    "navier": "navier",
    "navier_cauchy": "navier",
    "elasticity": "navier",
    "linear_elasticity": "navier",
    "elastodynamics": "navier",
    "maxwell": "maxwell",
    "polyharmonic": "polyharmonic",
    "screened_biharmonic": "polyharmonic",
    "modified_biharmonic": "polyharmonic",
    "multi_helmholtz": "polyharmonic",
    "convection_diffusion": "convection_diffusion",
    "advection_diffusion": "convection_diffusion",
    "anisotropic": "anisotropic_elliptic",
    "anisotropic_elliptic": "anisotropic_elliptic",
    "custom": "custom",
    "generic": "custom",
    "arbitrary": "custom",
    "symbolic": "custom",
}

_SUMPY_CLASS_TO_FAMILY: dict[str, KernelFamily] = {
    "LaplaceKernel": "laplace",
    "YukawaKernel": "yukawa",
    "HelmholtzKernel": "helmholtz",
    "BiharmonicKernel": "biharmonic",
    "StokesletKernel": "stokes",
    "StressletKernel": "stokes",
    "NavierCauchyKernel": "navier",
    "LaplaceDMKKernel": "laplace",
    "YukawaDMKKernel": "yukawa",
    "HelmholtzDMKKernel": "helmholtz",
    "StokesDMKKernel": "stokes",
    "MaxwellDMKKernel": "maxwell",
}


@dataclass(frozen=True)
class EngineSpec:
    """Static registry specification for a far-field engine in Volumential.

    :ivar name: Canonical engine identifier (key in :data:`ENGINE_REGISTRY`).
    :ivar module: Importable Python module owning the engine.
    :ivar entry_point: Primary public class or factory function name.
    :ivar status: Maturity tier (``"production"``, ``"experimental"``, or
        ``"legacy"``).
    :ivar supported_dims: Spatial dimensions supported by this engine.
    :ivar supported_kernels: Kernel families handled by this engine.
    :ivar supported_targets: Execution device classes (``"cpu"``, ``"gpu"``).
    :ivar supports_adaptive: Whether 2:1-balanced adaptive trees are supported.
    :ivar requires_list1_table: Whether volume potentials require a precomputed
        List 1 near-field table (``False`` for table-free Box-DMK).
    :ivar frequency_regimes: Dimensionless frequency/screening regimes handled.
    :ivar summary: Concise mathematical description of the algorithm.
    :ivar default_fallback: Default fallback engine identifier, or ``None``.
    """

    name: EngineName
    module: str
    entry_point: str
    status: EngineStatus
    supported_dims: tuple[int, ...]
    supported_kernels: tuple[KernelFamily, ...]
    supported_targets: tuple[ExecutionTarget, ...]
    supports_adaptive: bool
    requires_list1_table: bool
    frequency_regimes: tuple[FrequencyRegime, ...]
    summary: str
    default_fallback: EngineName | None = None


@dataclass(frozen=True)
class EngineChoice:
    r"""Deterministic recommendation returned by :func:`select_far_field_engine`.

    :ivar engine: Canonical recommended engine identifier.
    :ivar module: Importable Python module owning the recommended engine.
    :ivar entry_point: Recommended class or factory function in :attr:`module`.
    :ivar status: Maturity tier of :attr:`engine`.
    :ivar kernel_family: Normalized kernel family from the query.
    :ivar dim: Spatial dimension from the query.
    :ivar tol: Target relative accuracy tolerance from the query.
    :ivar kh: Dimensionless electrical or screening box size
        (:math:`kH` or :math:`\kappa H`).
    :ivar frequency_regime: Classified dimensionless frequency/screening regime.
    :ivar target: Normalized execution target (``"cpu"`` or ``"gpu"``).
    :ivar adaptive: Whether 2:1-balanced adaptive tree support was requested.
    :ivar rationale: Mathematical and algorithmic justification for the choice.
    :ivar fallback: Immediate fallback engine identifier, or ``None``.
    :ivar fallback_chain: Ordered, loop-free fallback chain of engine names.
    :ivar config_hints: Suggested keyword arguments for configuring the engine.
    """

    engine: EngineName
    module: str
    entry_point: str
    status: EngineStatus
    kernel_family: KernelFamily
    dim: int
    tol: float
    kh: float
    frequency_regime: FrequencyRegime
    target: ExecutionTarget
    adaptive: bool
    rationale: str
    fallback: EngineName | None
    fallback_chain: tuple[EngineName, ...]
    config_hints: dict[str, Any] = field(default_factory=dict)


#: Canonical registry of all far-field engines in Volumential.
ENGINE_REGISTRY: dict[EngineName, EngineSpec] = {
    "exp_m2l": EngineSpec(
        name="exp_m2l",
        module="volumential.fmm.exp_m2l",
        entry_point="make_exp_m2l_solver",
        status="production",
        supported_dims=(3,),
        supported_kernels=("laplace", "yukawa"),
        supported_targets=("cpu", "gpu"),
        supports_adaptive=True,
        requires_list1_table=True,
        frequency_regimes=("static", "low", "screened_moderate"),
        summary=(
            "3D real spherical-harmonic 6-cone diagonal exponential M2L "
            "(Greengard-Rokhlin / CGR99 merge-and-shift) with Wave-14d PDE "
            "recurrences, B3 butterfly / O(p^3) RSR M2M/L2L, PDE-conforming "
            "or O(q^4) factored List 1, and Native-C/OpenCL execution."
        ),
        default_fallback="taylor_m2l",
    ),
    "taylor_m2l": EngineSpec(
        name="taylor_m2l",
        module="volumential.fmm.taylor_m2l",
        entry_point="make_taylor_m2l_solver",
        status="production",
        supported_dims=(1, 2, 3),
        supported_kernels=(
            "laplace",
            "yukawa",
            "helmholtz",
            "biharmonic",
            "stokes",
            "navier",
            "custom",
        ),
        supported_targets=("cpu", "gpu"),
        supports_adaptive=True,
        requires_list1_table=True,
        frequency_regimes=("static", "low", "screened_moderate"),
        summary=(
            "Dimension-generic (1D/2D/3D) symbolic PDE-compressed Cartesian "
            "Taylor 2d-cone FMM with Wave-14d PDE recurrences, register-"
            "resident monomial_exp M2L and universal parity-blocked SVD M2L, "
            "2^d-orthant Walsh-Hadamard M2M/L2L, PDE-conforming or O(q^4) "
            "factored List 1, and cached adaptive List-3/List-4."
        ),
        default_fallback="orthonormal_pde_m2l",
    ),
    "orthonormal_pde_m2l": EngineSpec(
        name="orthonormal_pde_m2l",
        module="volumential.fmm.taylor_m2l",
        entry_point="make_taylor_m2l_solver",
        status="production",
        supported_dims=(1, 2, 3),
        supported_kernels=(
            "laplace",
            "yukawa",
            "helmholtz",
            "biharmonic",
            "stokes",
            "navier",
            "polyharmonic",
            "convection_diffusion",
            "anisotropic_elliptic",
            "custom",
        ),
        supported_targets=("cpu", "gpu"),
        supports_adaptive=True,
        requires_list1_table=True,
        frequency_regimes=(
            "static",
            "low",
            "intermediate",
            "screened_moderate",
            "screened_strong",
        ),
        summary=(
            "Unconditionally well-conditioned (kappa_2(Q) = 1) orthonormal "
            "Legendre PDE nullspace basis with spherical-Bessel / 2-shell "
            "collocation M2L (TaylorM2L basis='legendre' / pde_recurrence) "
            "for high accuracy, intermediate kH, and general constant-coefficient "
            "PDEs."
        ),
        default_fallback="taylor_m2l",
    ),
    "box_dmk": EngineSpec(
        name="box_dmk",
        module="volumential.dmk.box_dmk",
        entry_point="make_box_dmk_solver",
        status="production",
        supported_dims=(2, 3),
        supported_kernels=("laplace", "yukawa"),
        supported_targets=("cpu", "gpu"),
        supports_adaptive=True,
        requires_list1_table=False,
        frequency_regimes=("static", "low", "screened_moderate"),
        summary=(
            "Table-free Dual-Space Multilevel Kernel-Splitting (Box-DMK) using "
            "separable Sum-of-Gaussians List 1 and a heat-semigroup tail "
            "correction, eliminating q^d x q^d Duffy tables completely."
        ),
        default_fallback="taylor_m2l",
    ),
    "dmk": EngineSpec(
        name="dmk",
        module="volumential.dmk.solver",
        entry_point="DMKBoxTreeSolver",
        status="production",
        supported_dims=(2, 3),
        supported_kernels=("laplace", "yukawa", "helmholtz", "stokes", "maxwell"),
        supported_targets=("cpu", "gpu"),
        supports_adaptive=True,
        requires_list1_table=True,
        frequency_regimes=("static", "low", "intermediate", "screened_moderate"),
        summary=(
            "General multi-kernel Dual-Space Multilevel Kernel-Splitting "
            "engine with directional plane-wave colleague sweeps supporting "
            "Laplace, Yukawa, Stokes, low-frequency Helmholtz, and 3D Maxwell."
        ),
        default_fallback="sumpy",
    ),
    "wideband_clenshaw": EngineSpec(
        name="wideband_clenshaw",
        module="volumential.fmm.wideband_fmm",
        entry_point="WidebandFMMEngine",
        status="experimental",
        supported_dims=(2, 3),
        supported_kernels=("helmholtz", "maxwell", "navier"),
        supported_targets=("cpu", "gpu"),
        supports_adaptive=True,
        requires_list1_table=False,
        frequency_regimes=("wideband", "high"),
        summary=(
            "Experimental two-regime wideband FMM combining zero-table "
            "L1-resident Clenshaw T_L M2L, compact pswf0 spherical "
            "interpolation, symbolic polarization compression, and a j_n(kH/2) "
            "crossover to sub-wavelength Legendre levels. On CPU, current "
            "Python per-box loops and unoptimized near-field/memory overhead "
            "make it slower than direct or production paths at moderate N."
        ),
        default_fallback="orthonormal_pde_m2l",
    ),
    "directional_parabolic": EngineSpec(
        name="directional_parabolic",
        module="volumential.fmm.directional_fmm",
        entry_point="ParabolicDirectionalFMMEngine",
        status="experimental",
        supported_dims=(2, 3),
        supported_kernels=("helmholtz", "yukawa"),
        supported_targets=("cpu",),
        supports_adaptive=False,
        requires_list1_table=False,
        frequency_regimes=("high", "screened_strong"),
        summary=(
            "Experimental parabolic directional cone FMM with orthonormal "
            "shifted-PDE Legendre envelopes (O(p^2) modes in 3D) and "
            "level-dependent parabolic cone separation. On CPU, current "
            "Python box-loop and unoptimized near-field overhead limit "
            "end-to-end throughput; use production engines for CPU solves."
        ),
        default_fallback="wideband_clenshaw",
    ),
    "pyfmmlib": EngineSpec(
        name="pyfmmlib",
        module="volumential.fmm.fmmlib",
        entry_point="FPNDFMMLibExpansionWrangler",
        status="legacy",
        supported_dims=(2, 3),
        supported_kernels=("laplace", "helmholtz"),
        supported_targets=("cpu",),
        supports_adaptive=True,
        requires_list1_table=True,
        frequency_regimes=("static", "low", "intermediate", "wideband"),
        summary=(
            "Host Fortran rotation-based M2L wrangler backed by pyfmmlib "
            "(OpenMP build required for multi-core CPU performance; coincident "
            "source/target trees only)."
        ),
        default_fallback="sumpy",
    ),
    "sumpy": EngineSpec(
        name="sumpy",
        module="volumential.fmm.sumpy",
        entry_point="FPNDSumpyExpansionWrangler",
        status="legacy",
        supported_dims=(1, 2, 3),
        supported_kernels=(
            "laplace",
            "yukawa",
            "helmholtz",
            "biharmonic",
            "stokes",
            "navier",
            "maxwell",
            "polyharmonic",
            "convection_diffusion",
            "anisotropic_elliptic",
            "custom",
        ),
        supported_targets=("cpu", "gpu"),
        supports_adaptive=True,
        requires_list1_table=True,
        frequency_regimes=(
            "static",
            "low",
            "intermediate",
            "wideband",
            "high",
            "screened_moderate",
            "screened_strong",
        ),
        summary=(
            "Universal symbolic OpenCL volume-Taylor FFT wrangler via sumpy; "
            "supports arbitrary sumpy kernels, distinct-target traversals, and "
            "pytential interop, at higher cold codegen and M2L table cost."
        ),
        default_fallback=None,
    ),
    "flatiron_fmm": EngineSpec(
        name="flatiron_fmm",
        module="volumential.fmm.flatiron",
        entry_point="make_flatiron_fmm_solver",
        status="legacy",
        supported_dims=(2, 3),
        supported_kernels=("laplace", "helmholtz", "stokes", "biharmonic"),
        supported_targets=("cpu",),
        supports_adaptive=True,
        requires_list1_table=True,
        frequency_regimes=("static", "low", "intermediate", "wideband"),
        summary=(
            "External Flatiron Institute fmm2dpy/fmm3dpy point-FMM bridge "
            "paired with Volumential's fused canonical-orbit List 1 volume "
            "correction; intended for external interoperability and baselines."
        ),
        default_fallback="taylor_m2l",
    ),
}


def normalize_kernel_family(kernel: Any) -> KernelFamily:
    """Normalize a string alias, :mod:`sumpy` kernel, or DMK kernel to a family.

    :arg kernel: Kernel family string (case-insensitive, hyphen/space tolerant),
        :mod:`sumpy` kernel object (including derivative wrappers implementing
        ``get_base_kernel()``), or :mod:`volumential.dmk` kernel object.
    :returns: Canonical :data:`KernelFamily` string.
    :raises ValueError: If *kernel* cannot be mapped to a recognized family.
    """
    if isinstance(kernel, str):
        key = kernel.strip().lower().replace("-", "_").replace(" ", "_")
        family = _KERNEL_ALIASES.get(key)
        if family is None:
            valid = ", ".join(sorted(set(_KERNEL_ALIASES.values())))
            raise ValueError(
                f"Unknown kernel family {kernel!r}; expected one of: {valid}"
            )
        return family

    base = kernel
    if hasattr(base, "get_base_kernel") and callable(base.get_base_kernel):
        base = base.get_base_kernel()

    cls_name = type(base).__name__
    mapped = _SUMPY_CLASS_TO_FAMILY.get(cls_name)
    if mapped is not None:
        return mapped

    # Accept arbitrary sumpy Kernel subclasses as "custom".
    if any(
        c.__name__ == "Kernel" and c.__module__.startswith("sumpy")
        for c in type(base).__mro__
    ):
        return "custom"

    raise ValueError(
        f"Unsupported kernel object {kernel!r} (type {cls_name!r}); pass a "
        "kernel family name string, sumpy kernel, or DMK kernel."
    )


def classify_frequency_regime(
    kernel_family: KernelFamily,
    kh: float = 0.0,
) -> FrequencyRegime:
    r"""Classify the dimensionless frequency or screening regime for *kernel_family*.

    :arg kernel_family: Canonical kernel family name.
    :arg kh: Non-negative dimensionless electrical box size :math:`kH`
        (oscillatory kernels) or screening size :math:`\kappa H` (Yukawa).
    :returns: Canonical :data:`FrequencyRegime` label.
    :raises ValueError: If *kh* is negative, non-finite, or positive for a
        strictly scale-invariant static kernel.
    """
    kh_val = float(kh)
    if not math.isfinite(kh_val) or kh_val < 0.0:
        raise ValueError(f"kh must be finite and >= 0.0, got {kh!r}")

    if kernel_family in _STRICTLY_STATIC_KERNELS:
        if kh_val > 0.0:
            raise ValueError(
                f"Static scale-invariant kernel {kernel_family!r} requires "
                f"kh == 0.0, got {kh!r}"
            )
        return "static"

    if kernel_family == "yukawa":
        if kh_val < YUKAWA_MODERATE_KH_MIN:
            return "low"
        if kh_val < YUKAWA_STRONG_KH_MIN:
            return "screened_moderate"
        return "screened_strong"

    if kernel_family in _OSCILLATORY_KERNELS or (
        kernel_family == "navier" and kh_val > 0.0
    ):
        if kh_val < LOW_FREQ_KH_MAX:
            return "low"
        if kh_val < WIDEBAND_KH_SWITCH:
            return "intermediate"
        if kh_val < HIGH_FREQ_KH_MIN:
            return "wideband"
        return "high"

    # Static Navier elasticity (kh == 0), convection-diffusion, anisotropic, custom.
    if kh_val == 0.0:
        return "static"
    if kh_val < LOW_FREQ_KH_MAX:
        return "low"
    if kh_val < WIDEBAND_KH_SWITCH:
        return "intermediate"
    return "wideband"


def _normalize_target(target: str) -> ExecutionTarget:
    """Validate and normalize *target* to ``"cpu"`` or ``"gpu"``."""
    norm = str(target).strip().lower()
    if norm in ("cpu", "host", "openmp", "loopty-c", "pocl"):
        return "cpu"
    if norm in ("gpu", "cuda", "opencl-gpu", "device"):
        return "gpu"
    raise ValueError(f"Unsupported target {target!r}; expected 'cpu' or 'gpu'.")


def _precision_hint_for_tol(tol: float) -> str:
    """Map target tolerance *tol* to a recommended precision tier hint."""
    if tol >= 1.0e-3:
        return "fp16_mixed"
    if tol >= 1.0e-6:
        return "fp32"
    return "fp64"


def _backend_hint(target: ExecutionTarget) -> str:
    """Return the preferred Loopty execution backend string for *target*."""
    return "loopty-c" if target == "cpu" else "opencl"


def _filter_fallback_chain(
    primary: EngineName,
    candidates: tuple[EngineName, ...],
    *,
    allow_experimental: bool,
) -> tuple[EngineName, ...]:
    """Deduplicate *candidates*, dropping *primary* and disallowed entries."""
    out: list[EngineName] = []
    seen: set[EngineName] = {primary}
    for name in candidates:
        if name in seen:
            continue
        spec = ENGINE_REGISTRY[name]
        if not allow_experimental and spec.status == "experimental":
            continue
        seen.add(name)
        out.append(name)
    return tuple(out)


def _make_choice(
    engine: EngineName,
    *,
    kernel_family: KernelFamily,
    dim: int,
    tol: float,
    kh: float,
    frequency_regime: FrequencyRegime,
    target: ExecutionTarget,
    adaptive: bool,
    rationale: str,
    fallbacks: tuple[EngineName, ...],
    config_hints: dict[str, Any],
    allow_experimental: bool,
) -> EngineChoice:
    """Build a validated :class:`EngineChoice` from :data:`ENGINE_REGISTRY`."""
    spec = ENGINE_REGISTRY[engine]
    chain = _filter_fallback_chain(
        engine, fallbacks, allow_experimental=allow_experimental
    )
    return EngineChoice(
        engine=engine,
        module=spec.module,
        entry_point=spec.entry_point,
        status=spec.status,
        kernel_family=kernel_family,
        dim=dim,
        tol=tol,
        kh=kh,
        frequency_regime=frequency_regime,
        target=target,
        adaptive=adaptive,
        rationale=rationale,
        fallback=chain[0] if chain else None,
        fallback_chain=chain,
        config_hints=config_hints,
    )


def select_far_field_engine(
    kernel: Any,
    dim: int,
    tol: float = 1.0e-9,
    kh: float = 0.0,
    adaptive: bool = False,
    target: str = "cpu",
    *,
    table_free: bool = False,
    allow_experimental: bool = True,
) -> EngineChoice:
    r"""Select the single canonical far-field engine for a given problem regime.

    Consolidates Volumential's far-field engines into one deterministic
    decision rule covering spatial dimension, kernel family, accuracy target,
    dimensionless frequency/screening size :math:`kH` (or :math:`\kappa H`),
    tree adaptivity, and execution target.

    :arg kernel: Kernel family name string (e.g. ``"laplace"``, ``"yukawa"``,
        ``"helmholtz"``, ``"biharmonic"``, ``"stokes"``, ``"navier"``,
        ``"maxwell"``, ``"polyharmonic"``, ``"convection_diffusion"``,
        ``"anisotropic_elliptic"``, ``"custom"``), a :mod:`sumpy` kernel
        instance, or a :mod:`volumential.dmk` kernel instance.
    :arg dim: Spatial dimension (``1``, ``2``, or ``3``).
    :arg tol: Target relative accuracy tolerance in ``(0, 1)`` (default
        ``1e-9``).
    :arg kh: Non-negative dimensionless electrical box size :math:`kH`
        (oscillatory kernels) or screening size :math:`\kappa H` (Yukawa).
    :arg adaptive: Whether 2:1-balanced adaptive tree support is required.
    :arg target: Execution target class: ``"cpu"`` (default) or ``"gpu"``.
    :arg table_free: If ``True``, require a table-free List 1 volume solver
        (:data:`box_dmk`), supported for 2D/3D Laplace and Yukawa.
    :arg allow_experimental: If ``False``, restrict recommendations to
        ``"production"`` and ``"legacy"`` engines only.
    :returns: An immutable :class:`EngineChoice` naming the canonical engine,
        mathematical rationale, configuration hints, and fallback chain.
    :raises ValueError: If any argument is out of range or requests an
        unsupported combination (such as ``maxwell`` in 1D/2D or
        ``table_free=True`` for a kernel without a table-free solver).
    """
    if isinstance(dim, bool) or not isinstance(dim, int) or dim not in (1, 2, 3):
        raise ValueError(f"dim must be 1, 2, or 3, got {dim!r}")

    tol_val = float(tol)
    if not math.isfinite(tol_val) or not (0.0 < tol_val < 1.0):
        raise ValueError(f"tol must be strictly between 0 and 1, got {tol!r}")

    family = normalize_kernel_family(kernel)
    norm_target = _normalize_target(target)
    kh_val = float(kh)
    regime = classify_frequency_regime(family, kh_val)
    adaptive_flag = bool(adaptive)
    backend = _backend_hint(norm_target)
    prec = _precision_hint_for_tol(tol_val)

    if family == "maxwell" and dim != 3:
        raise ValueError(
            f"Maxwell kernels are supported only in dim=3, got dim={dim}"
        )
    if family in ("stokes", "navier") and dim == 1:
        raise ValueError(
            f"Vector PDE family {family!r} requires dim in (2, 3), got dim=1"
        )

    # 1. Explicit table-free volume solver request -> Box-DMK.
    if table_free:
        if dim in (2, 3) and family in ("laplace", "yukawa"):
            fallbacks: tuple[EngineName, ...] = (
                ("exp_m2l", "taylor_m2l", "sumpy")
                if dim == 3
                else ("taylor_m2l", "sumpy")
            )
            return _make_choice(
                "box_dmk",
                kernel_family=family,
                dim=dim,
                tol=tol_val,
                kh=kh_val,
                frequency_regime=regime,
                target=norm_target,
                adaptive=adaptive_flag,
                rationale=(
                    f"Table-free Box-DMK eliminates the q^{dim} x q^{dim} "
                    f"Duffy List 1 table for {dim}D {family} using separable "
                    "Sum-of-Gaussians sweeps and a heat-semigroup tail."
                ),
                fallbacks=fallbacks,
                config_hints={
                    "eps": tol_val,
                    "backend": backend,
                    "precision": prec,
                },
                allow_experimental=allow_experimental,
            )
        raise ValueError(
            f"table_free=True is supported only for 2D/3D laplace and yukawa "
            f"(got kernel={family!r}, dim={dim})."
        )

    # 2. 1D problems -> TaylorM2L (or orthonormal Legendre PDE basis at high tol).
    if dim == 1:
        if tol_val <= HIGH_ACCURACY_TOL_THRESHOLD or regime != "static":
            if (
                family == "yukawa"
                and tol_val > HIGH_ACCURACY_TOL_THRESHOLD
                and kh_val < 1.0
            ):
                return _make_choice(
                    "taylor_m2l",
                    kernel_family=family,
                    dim=1,
                    tol=tol_val,
                    kh=kh_val,
                    frequency_regime=regime,
                    target=norm_target,
                    adaptive=adaptive_flag,
                    rationale=(
                        "1D weakly screened Yukawa uses TaylorM2L with "
                        "register-resident 2-cone monomial_exp M2L and exact "
                        "2-mode PDE compression."
                    ),
                    fallbacks=("orthonormal_pde_m2l", "sumpy"),
                    config_hints={
                        "tol": tol_val,
                        "m2l_mode": "monomial_exp",
                        "basis": "auto",
                        "backend": backend,
                        "precision": prec,
                    },
                    allow_experimental=allow_experimental,
                )
            return _make_choice(
                "orthonormal_pde_m2l",
                kernel_family=family,
                dim=1,
                tol=tol_val,
                kh=kh_val,
                frequency_regime=regime,
                target=norm_target,
                adaptive=adaptive_flag,
                rationale=(
                    f"1D {family} at tol={tol_val:.1e} (regime={regime!r}) "
                    "uses the unconditionally well-conditioned orthonormal "
                    "Legendre PDE basis (kappa_2(Q) = 1) inside TaylorM2L."
                ),
                fallbacks=("taylor_m2l", "sumpy"),
                config_hints={
                    "tol": tol_val,
                    "basis": "legendre",
                    "m2l_mode": "auto",
                    "backend": backend,
                    "precision": "fp64"
                    if tol_val <= HIGH_ACCURACY_TOL_THRESHOLD
                    else prec,
                },
                allow_experimental=allow_experimental,
            )
        return _make_choice(
            "taylor_m2l",
            kernel_family=family,
            dim=1,
            tol=tol_val,
            kh=kh_val,
            frequency_regime=regime,
            target=norm_target,
            adaptive=adaptive_flag,
            rationale=(
                f"1D {family} uses dimension-generic TaylorM2L with 2-cone "
                "dyadic translation and PDE-compressed basis."
            ),
            fallbacks=("orthonormal_pde_m2l", "sumpy"),
            config_hints={
                "tol": tol_val,
                "m2l_mode": "auto",
                "basis": "auto",
                "backend": backend,
                "precision": prec,
            },
            allow_experimental=allow_experimental,
        )

    # 3. Laplace (2D and 3D).
    if family == "laplace":
        if dim == 3:
            return _make_choice(
                "exp_m2l",
                kernel_family=family,
                dim=3,
                tol=tol_val,
                kh=0.0,
                frequency_regime="static",
                target=norm_target,
                adaptive=adaptive_flag,
                rationale=(
                    "3D Laplace uses 6-cone real spherical-harmonic ExpM2L "
                    "with Wave-14d PDE recurrences, CGR99 merge-and-shift, "
                    "B3 butterfly / O(p^3) RSR M2M/L2L, and PDE-conforming "
                    "or O(q^4) factored List 1 (native host traversal on CPU)."
                ),
                fallbacks=("taylor_m2l", "orthonormal_pde_m2l", "box_dmk", "sumpy"),
                config_hints={
                    "tol": tol_val,
                    "backend": backend,
                    "use_merge_shift": True,
                    "pde_conforming": "auto",
                    "list1_strategy": "pde_conforming_or_factored",
                    "traversal_mode": (
                        "implicit_morton" if norm_target == "cpu" else "auto"
                    ),
                    "precision": prec,
                },
                allow_experimental=allow_experimental,
            )
        # 2D Laplace
        if tol_val <= HIGH_ACCURACY_TOL_THRESHOLD:
            return _make_choice(
                "orthonormal_pde_m2l",
                kernel_family=family,
                dim=2,
                tol=tol_val,
                kh=0.0,
                frequency_regime="static",
                target=norm_target,
                adaptive=adaptive_flag,
                rationale=(
                    "2D Laplace at high accuracy (tol <= 1e-10) uses "
                    "orthonormal Legendre PDE basis (kappa_2(Q) = 1) with "
                    "spherical-Bessel 4-cone M2L inside TaylorM2L."
                ),
                fallbacks=("taylor_m2l", "box_dmk", "sumpy"),
                config_hints={
                    "tol": tol_val,
                    "basis": "legendre",
                    "m2l_mode": "monomial_exp",
                    "backend": backend,
                    "pde_conforming": "auto",
                    "precision": "fp64",
                },
                allow_experimental=allow_experimental,
            )
        return _make_choice(
            "taylor_m2l",
            kernel_family=family,
            dim=2,
            tol=tol_val,
            kh=0.0,
            frequency_regime="static",
            target=norm_target,
            adaptive=adaptive_flag,
            rationale=(
                "2D Laplace uses 4-cone TaylorM2L with register-resident "
                "monomial_exp M2L, 2p+1 harmonic compression, and "
                "PDE-conforming List 1."
            ),
            fallbacks=("box_dmk", "orthonormal_pde_m2l", "sumpy"),
            config_hints={
                "tol": tol_val,
                "m2l_mode": "monomial_exp",
                "basis": "auto",
                "backend": backend,
                "pde_conforming": "auto",
                "precision": prec,
            },
            allow_experimental=allow_experimental,
        )

    # 4. Yukawa (2D and 3D).
    if family == "yukawa":
        if (
            regime == "screened_strong"
            and not adaptive_flag
            and norm_target == "cpu"
            and allow_experimental
        ):
            return _make_choice(
                "directional_parabolic",
                kernel_family=family,
                dim=dim,
                tol=tol_val,
                kh=kh_val,
                frequency_regime=regime,
                target=norm_target,
                adaptive=adaptive_flag,
                rationale=(
                    f"{dim}D strongly screened Yukawa (kappa*H={kh_val:g} >= "
                    f"{YUKAWA_STRONG_KH_MIN:g}) on a uniform CPU tree matches "
                    "experimental shifted-PDE parabolic directional cones; "
                    "note current Python box-loop and unoptimized CPU "
                    "near-field overhead (set allow_experimental=False for "
                    "production orthonormal_pde_m2l / Box-DMK)."
                ),
                fallbacks=(
                    (
                        "orthonormal_pde_m2l",
                        "exp_m2l",
                        "taylor_m2l",
                        "box_dmk",
                        "sumpy",
                    )
                    if dim == 3
                    else ("orthonormal_pde_m2l", "taylor_m2l", "box_dmk", "sumpy")
                ),
                config_hints={
                    "kernel_type": "yukawa",
                    "backend": "loopty-c",
                },
                allow_experimental=allow_experimental,
            )
        if tol_val <= HIGH_ACCURACY_TOL_THRESHOLD or kh_val >= WIDEBAND_KH_SWITCH:
            return _make_choice(
                "orthonormal_pde_m2l",
                kernel_family=family,
                dim=dim,
                tol=tol_val,
                kh=kh_val,
                frequency_regime=regime,
                target=norm_target,
                adaptive=adaptive_flag,
                rationale=(
                    f"{dim}D Yukawa at tol={tol_val:.1e}, kappa*H={kh_val:g} "
                    "uses orthonormal Legendre PDE basis (kappa_2(Q) = 1) to "
                    "prevent monomial ill-conditioning at high order or "
                    "moderate-to-strong screening."
                ),
                fallbacks=(
                    ("exp_m2l", "taylor_m2l", "box_dmk", "sumpy")
                    if dim == 3
                    else ("taylor_m2l", "box_dmk", "sumpy")
                ),
                config_hints={
                    "tol": tol_val,
                    "basis": "legendre",
                    "m2l_mode": "monomial_exp",
                    "backend": backend,
                    "pde_conforming": "auto",
                    "precision": "fp64"
                    if tol_val <= HIGH_ACCURACY_TOL_THRESHOLD
                    else prec,
                },
                allow_experimental=allow_experimental,
            )
        if dim == 3:
            return _make_choice(
                "exp_m2l",
                kernel_family=family,
                dim=3,
                tol=tol_val,
                kh=kh_val,
                frequency_regime=regime,
                target=norm_target,
                adaptive=adaptive_flag,
                rationale=(
                    f"3D Yukawa (kappa*H={kh_val:g}) uses 6-cone modified "
                    "spherical-Bessel ExpM2L with CGR99 merge-and-shift and "
                    "PDE-conforming List 1."
                ),
                fallbacks=("taylor_m2l", "orthonormal_pde_m2l", "box_dmk", "sumpy"),
                config_hints={
                    "tol": tol_val,
                    "kernel_type": "yukawa",
                    "backend": backend,
                    "use_merge_shift": True,
                    "pde_conforming": "auto",
                    "precision": prec,
                },
                allow_experimental=allow_experimental,
            )
        return _make_choice(
            "taylor_m2l",
            kernel_family=family,
            dim=2,
            tol=tol_val,
            kh=kh_val,
            frequency_regime=regime,
            target=norm_target,
            adaptive=adaptive_flag,
            rationale=(
                f"2D Yukawa (kappa*H={kh_val:g}) uses 4-cone TaylorM2L with "
                "register-resident monomial_exp M2L and PDE-conforming List 1."
            ),
            fallbacks=("box_dmk", "orthonormal_pde_m2l", "sumpy"),
            config_hints={
                "tol": tol_val,
                "kernel_type": "yukawa",
                "m2l_mode": "monomial_exp",
                "basis": "auto",
                "backend": backend,
                "pde_conforming": "auto",
                "precision": prec,
            },
            allow_experimental=allow_experimental,
        )

    # 5. Helmholtz (2D and 3D).
    if family == "helmholtz":
        if regime in ("wideband", "high"):
            if allow_experimental:
                hf_fallbacks: tuple[EngineName, ...] = (
                    (
                        "directional_parabolic",
                        "orthonormal_pde_m2l",
                        "pyfmmlib",
                        "sumpy",
                    )
                    if (norm_target == "cpu" and not adaptive_flag)
                    else ("orthonormal_pde_m2l", "pyfmmlib", "sumpy")
                    if norm_target == "cpu"
                    else ("orthonormal_pde_m2l", "sumpy")
                )
                return _make_choice(
                    "wideband_clenshaw",
                    kernel_family=family,
                    dim=dim,
                    tol=tol_val,
                    kh=kh_val,
                    frequency_regime=regime,
                    target=norm_target,
                    adaptive=adaptive_flag,
                    rationale=(
                        f"{dim}D oscillatory Helmholtz with kH={kh_val:g} >= "
                        f"{WIDEBAND_KH_SWITCH:g} enters the super-wavelength "
                        "regime; WidebandFMMEngine (experimental) uses zero-table "
                        "L1-resident Clenshaw T_L M2L with a j_n(kH/2) bridge to "
                        "sub-wavelength Legendre levels"
                        + (
                            " (caution: CPU currently incurs Python per-box loop "
                            "and memory overhead; set allow_experimental=False for "
                            "production/legacy CPU paths)."
                            if norm_target == "cpu"
                            else "."
                        )
                    ),
                    fallbacks=hf_fallbacks,
                    config_hints={
                        "tol": tol_val,
                        "kh_switch": WIDEBAND_KH_SWITCH,
                        "m2l_mode": "clenshaw",
                        "backend": backend,
                    },
                    allow_experimental=allow_experimental,
                )
            # Non-experimental fallback for wideband/high-frequency Helmholtz.
            if norm_target == "cpu" and kh_val >= 8.0:
                return _make_choice(
                    "pyfmmlib",
                    kernel_family=family,
                    dim=dim,
                    tol=tol_val,
                    kh=kh_val,
                    frequency_regime=regime,
                    target=norm_target,
                    adaptive=adaptive_flag,
                    rationale=(
                        f"{dim}D high-frequency Helmholtz (kH={kh_val:g}) with "
                        "allow_experimental=False routes on CPU to OpenMP "
                        "pyfmmlib rotation M2L (coincident trees; requires "
                        "OpenMP pyfmmlib build)."
                    ),
                    fallbacks=("orthonormal_pde_m2l", "sumpy"),
                    config_hints={"pde_conforming": "auto"},
                    allow_experimental=False,
                )
            return _make_choice(
                "orthonormal_pde_m2l",
                kernel_family=family,
                dim=dim,
                tol=tol_val,
                kh=kh_val,
                frequency_regime=regime,
                target=norm_target,
                adaptive=adaptive_flag,
                rationale=(
                    f"{dim}D Helmholtz (kH={kh_val:g}) with "
                    "allow_experimental=False uses resonance-free 2-shell "
                    "collocation in the orthonormal Legendre PDE basis "
                    "(kappa_2(Q) = 1)."
                ),
                fallbacks=(
                    ("pyfmmlib", "sumpy") if norm_target == "cpu" else ("sumpy",)
                ),
                config_hints={
                    "tol": tol_val,
                    "basis": "legendre",
                    "m2l_mode": "svd",
                    "backend": backend,
                    "precision": "fp64",
                },
                allow_experimental=False,
            )

        if regime == "intermediate" or tol_val <= HIGH_ACCURACY_TOL_THRESHOLD:
            return _make_choice(
                "orthonormal_pde_m2l",
                kernel_family=family,
                dim=dim,
                tol=tol_val,
                kh=kh_val,
                frequency_regime=regime,
                target=norm_target,
                adaptive=adaptive_flag,
                rationale=(
                    f"{dim}D Helmholtz in the {regime} regime (kH={kh_val:g}, "
                    f"tol={tol_val:.1e}) uses orthonormal Legendre PDE basis "
                    "with resonance-free 2-shell collocation and parity-blocked "
                    "SVD M2L (kappa_2(Q) = 1)."
                ),
                fallbacks=(
                    ("pyfmmlib", "dmk", "sumpy")
                    if norm_target == "cpu"
                    else ("dmk", "sumpy")
                ),
                config_hints={
                    "tol": tol_val,
                    "basis": "legendre",
                    "m2l_mode": "svd",
                    "backend": backend,
                    "precision": "fp64"
                    if tol_val <= HIGH_ACCURACY_TOL_THRESHOLD
                    else prec,
                },
                allow_experimental=allow_experimental,
            )

        # Low-frequency Helmholtz (kh < 1.0, tol > 1e-10)
        return _make_choice(
            "taylor_m2l",
            kernel_family=family,
            dim=dim,
            tol=tol_val,
            kh=kh_val,
            frequency_regime=regime,
            target=norm_target,
            adaptive=adaptive_flag,
            rationale=(
                f"{dim}D low-frequency Helmholtz (kH={kh_val:g} < 1.0) uses "
                "TaylorM2L (m2l_mode='auto') avoiding sumpy's symbolic codegen "
                "overhead while compressing the Helmholtz PDE nullspace."
            ),
            fallbacks=(
                ("orthonormal_pde_m2l", "dmk", "pyfmmlib", "sumpy")
                if norm_target == "cpu"
                else ("orthonormal_pde_m2l", "dmk", "sumpy")
            ),
            config_hints={
                "tol": tol_val,
                "kernel_type": "helmholtz",
                "m2l_mode": "auto",
                "basis": "auto",
                "backend": backend,
                "precision": prec,
            },
            allow_experimental=allow_experimental,
        )

    # 6. 3D Maxwell.
    if family == "maxwell":
        if regime in ("wideband", "high") and allow_experimental:
            return _make_choice(
                "wideband_clenshaw",
                kernel_family=family,
                dim=3,
                tol=tol_val,
                kh=kh_val,
                frequency_regime=regime,
                target=norm_target,
                adaptive=adaptive_flag,
                rationale=(
                    f"3D time-harmonic Maxwell at kH={kh_val:g} >= "
                    f"{WIDEBAND_KH_SWITCH:g} uses WidebandFMMEngine with "
                    "2 tangential S^2 signature channels (3x compression) and "
                    "L1-resident Clenshaw T_L M2L."
                ),
                fallbacks=("dmk", "sumpy"),
                config_hints={
                    "tol": tol_val,
                    "kh_switch": WIDEBAND_KH_SWITCH,
                    "m2l_mode": "clenshaw",
                    "backend": backend,
                },
                allow_experimental=allow_experimental,
            )
        return _make_choice(
            "dmk",
            kernel_family=family,
            dim=3,
            tol=tol_val,
            kh=kh_val,
            frequency_regime=regime,
            target=norm_target,
            adaptive=adaptive_flag,
            rationale=(
                f"3D Maxwell (kH={kh_val:g}) uses DMKBoxTreeSolver with "
                "MaxwellDMKKernel's 3x3 electric dyadic plane-wave sweeps."
            ),
            fallbacks=("sumpy",),
            config_hints={
                "eps": tol_val,
                "backend": backend,
                "precision": prec,
            },
            allow_experimental=allow_experimental,
        )

    # 7. Navier elasticity / elastodynamics (2D and 3D).
    if family == "navier":
        if dim == 3 and regime in ("wideband", "high") and allow_experimental:
            return _make_choice(
                "wideband_clenshaw",
                kernel_family=family,
                dim=3,
                tol=tol_val,
                kh=kh_val,
                frequency_regime=regime,
                target=norm_target,
                adaptive=adaptive_flag,
                rationale=(
                    f"3D time-harmonic Navier elastodynamics (kH={kh_val:g} >= "
                    f"{WIDEBAND_KH_SWITCH:g}) uses WidebandFMMEngine with "
                    "symbolic characteristic-variety compression (1 P-wave + "
                    "2 S-wave channels) and L1-resident Clenshaw T_L M2L."
                ),
                fallbacks=("orthonormal_pde_m2l", "sumpy"),
                config_hints={
                    "tol": tol_val,
                    "kh_switch": WIDEBAND_KH_SWITCH,
                    "m2l_mode": "clenshaw",
                    "backend": backend,
                },
                allow_experimental=allow_experimental,
            )
        if tol_val <= HIGH_ACCURACY_TOL_THRESHOLD or regime != "static":
            return _make_choice(
                "orthonormal_pde_m2l",
                kernel_family=family,
                dim=dim,
                tol=tol_val,
                kh=kh_val,
                frequency_regime=regime,
                target=norm_target,
                adaptive=adaptive_flag,
                rationale=(
                    f"{dim}D Navier elasticity ({regime} regime, "
                    f"tol={tol_val:.1e}) uses orthonormal Legendre PDE basis "
                    "(kappa_2(Q) = 1) with parity-blocked SVD M2L."
                ),
                fallbacks=("taylor_m2l", "sumpy"),
                config_hints={
                    "tol": tol_val,
                    "basis": "legendre",
                    "m2l_mode": "svd",
                    "backend": backend,
                    "precision": "fp64"
                    if tol_val <= HIGH_ACCURACY_TOL_THRESHOLD
                    else prec,
                },
                allow_experimental=allow_experimental,
            )
        return _make_choice(
            "taylor_m2l",
            kernel_family=family,
            dim=dim,
            tol=tol_val,
            kh=0.0,
            frequency_regime="static",
            target=norm_target,
            adaptive=adaptive_flag,
            rationale=(
                f"{dim}D static Navier elasticity uses TaylorM2L with "
                "PDE-compressed basis and cached parity-blocked SVD M2L."
            ),
            fallbacks=("orthonormal_pde_m2l", "sumpy"),
            config_hints={
                "tol": tol_val,
                "m2l_mode": "svd",
                "basis": "auto",
                "backend": backend,
                "precision": prec,
            },
            allow_experimental=allow_experimental,
        )

    # 8. Biharmonic and Stokes (2D and 3D).
    if family in ("biharmonic", "stokes"):
        if tol_val <= HIGH_ACCURACY_TOL_THRESHOLD:
            fb: tuple[EngineName, ...] = (
                ("taylor_m2l", "dmk", "sumpy")
                if family == "stokes"
                else ("taylor_m2l", "sumpy")
            )
            return _make_choice(
                "orthonormal_pde_m2l",
                kernel_family=family,
                dim=dim,
                tol=tol_val,
                kh=0.0,
                frequency_regime="static",
                target=norm_target,
                adaptive=adaptive_flag,
                rationale=(
                    f"{dim}D {family} at high accuracy (tol <= 1e-10) uses "
                    "orthonormal Legendre PDE basis (kappa_2(Q) = 1) inside "
                    "TaylorM2L."
                ),
                fallbacks=fb,
                config_hints={
                    "tol": tol_val,
                    "basis": "legendre",
                    "m2l_mode": "monomial_exp"
                    if (family == "biharmonic" and dim == 3)
                    else "svd",
                    "backend": backend,
                    "pde_conforming": "auto",
                    "precision": "fp64",
                },
                allow_experimental=allow_experimental,
            )
        mode = "monomial_exp" if (family == "biharmonic" and dim == 3) else "svd"
        fb_std: tuple[EngineName, ...] = (
            ("dmk", "orthonormal_pde_m2l", "sumpy")
            if family == "stokes"
            else ("orthonormal_pde_m2l", "sumpy")
        )
        return _make_choice(
            "taylor_m2l",
            kernel_family=family,
            dim=dim,
            tol=tol_val,
            kh=0.0,
            frequency_regime="static",
            target=norm_target,
            adaptive=adaptive_flag,
            rationale=(
                f"{dim}D {family} uses TaylorM2L with 4th-order PDE "
                f"compression and m2l_mode={mode!r}"
                + (
                    " (symbolic -d/dlambda lifting)."
                    if mode == "monomial_exp"
                    else " (cached parity-blocked SVD)."
                )
            ),
            fallbacks=fb_std,
            config_hints={
                "tol": tol_val,
                "m2l_mode": mode,
                "basis": "auto",
                "backend": backend,
                "pde_conforming": "auto",
                "precision": prec,
            },
            allow_experimental=allow_experimental,
        )

    # 9. Non-classical constant-coefficient PDEs -> orthonormal_pde_m2l.
    if family in ("polyharmonic", "convection_diffusion", "anisotropic_elliptic"):
        return _make_choice(
            "orthonormal_pde_m2l",
            kernel_family=family,
            dim=dim,
            tol=tol_val,
            kh=kh_val,
            frequency_regime=regime,
            target=norm_target,
            adaptive=adaptive_flag,
            rationale=(
                f"{dim}D {family} uses automatic reflection-parity-blocked "
                "orthonormal Legendre PDE nullspace compression (and "
                "affine-gauge L^2(B^d) recurrence when symmetry applies) "
                "with kappa_2(Q) = 1."
            ),
            fallbacks=("taylor_m2l", "sumpy"),
            config_hints={
                "tol": tol_val,
                "basis": "legendre",
                "m2l_mode": "svd",
                "backend": backend,
                "precision": "fp64"
                if tol_val <= HIGH_ACCURACY_TOL_THRESHOLD
                else prec,
            },
            allow_experimental=allow_experimental,
        )

    # 10. Arbitrary / custom symbolic kernels.
    if tol_val <= HIGH_ACCURACY_TOL_THRESHOLD or regime != "static":
        return _make_choice(
            "orthonormal_pde_m2l",
            kernel_family="custom",
            dim=dim,
            tol=tol_val,
            kh=kh_val,
            frequency_regime=regime,
            target=norm_target,
            adaptive=adaptive_flag,
            rationale=(
                f"{dim}D custom symbolic kernel (tol={tol_val:.1e}, "
                f"regime={regime!r}) uses derivative-free 2-shell collocation "
                "in the orthonormal Legendre basis with sumpy fallback."
            ),
            fallbacks=("taylor_m2l", "sumpy"),
            config_hints={
                "tol": tol_val,
                "basis": "legendre",
                "m2l_mode": "svd",
                "backend": backend,
                "precision": "fp64"
                if tol_val <= HIGH_ACCURACY_TOL_THRESHOLD
                else prec,
            },
            allow_experimental=allow_experimental,
        )
    return _make_choice(
        "taylor_m2l",
        kernel_family="custom",
        dim=dim,
        tol=tol_val,
        kh=kh_val,
        frequency_regime=regime,
        target=norm_target,
        adaptive=adaptive_flag,
        rationale=(
            f"{dim}D custom symbolic kernel uses TaylorM2L universal "
            "m2l_mode='svd' to avoid sumpy symbolic codegen while falling "
            "back to sumpy for distinct-target or pytential workflows."
        ),
        fallbacks=("orthonormal_pde_m2l", "sumpy"),
        config_hints={
            "tol": tol_val,
            "m2l_mode": "svd",
            "basis": "auto",
            "backend": backend,
            "precision": prec,
        },
        allow_experimental=allow_experimental,
    )


def list_engines(
    *,
    status: EngineStatus | None = None,
    dim: int | None = None,
    kernel: Any | None = None,
    target: str | None = None,
) -> tuple[EngineSpec, ...]:
    """Filter and return registered :class:`EngineSpec` entries.

    :arg status: Optional maturity filter (``"production"``,
        ``"experimental"``, or ``"legacy"``).
    :arg dim: Optional spatial dimension filter (``1``, ``2``, or ``3``).
    :arg kernel: Optional kernel family name or kernel object filter.
    :arg target: Optional execution target filter (``"cpu"`` or ``"gpu"``).
    :returns: Tuple of matching :class:`EngineSpec` records in registry order.
    """
    fam = normalize_kernel_family(kernel) if kernel is not None else None
    norm_target = _normalize_target(target) if target is not None else None
    result: list[EngineSpec] = []
    for spec in ENGINE_REGISTRY.values():
        if status is not None and spec.status != status:
            continue
        if dim is not None and dim not in spec.supported_dims:
            continue
        if fam is not None and fam not in spec.supported_kernels:
            continue
        if norm_target is not None and norm_target not in spec.supported_targets:
            continue
        result.append(spec)
    return tuple(result)


def format_engine_table() -> str:
    """Format :data:`ENGINE_REGISTRY` as a concise Markdown summary table.

    :returns: Markdown table listing each registered far-field engine, its
        status, dimensions, targets, adaptive support, and default fallback.
    """
    lines = [
        "| Engine | Status | Dims | Targets | Adaptive | Table-Free | Fallback |",
        "| --- | --- | --- | --- | --- | --- | --- |",
    ]
    for spec in ENGINE_REGISTRY.values():
        dims = "/".join(f"{d}D" for d in spec.supported_dims)
        targets = ", ".join(spec.supported_targets)
        adaptive = "yes" if spec.supports_adaptive else "no"
        table_free = "yes" if not spec.requires_list1_table else "no"
        fb = spec.default_fallback or "none"
        lines.append(
            f"| `{spec.name}` | `{spec.status}` | {dims} | {targets} | "
            f"{adaptive} | {table_free} | `{fb}` |"
        )
    return "\n".join(lines)


__all__ = [
    "ENGINE_REGISTRY",
    "HIGH_ACCURACY_TOL_THRESHOLD",
    "HIGH_FREQ_KH_MIN",
    "LOW_FREQ_KH_MAX",
    "WIDEBAND_KH_SWITCH",
    "YUKAWA_MODERATE_KH_MIN",
    "YUKAWA_STRONG_KH_MIN",
    "EngineChoice",
    "EngineName",
    "EngineSpec",
    "EngineStatus",
    "ExecutionTarget",
    "FrequencyRegime",
    "KernelFamily",
    "classify_frequency_regime",
    "format_engine_table",
    "list_engines",
    "normalize_kernel_family",
    "select_far_field_engine",
]
