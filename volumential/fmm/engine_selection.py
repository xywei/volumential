# SPDX-License-Identifier: MIT
"""Deterministic far-field engine selection and consolidation registry."""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any, Literal, get_args

from volumential._runtime.precision import DEFAULT_PRECISION_POLICY
from volumential.kernels.registry import UnsupportedCapabilityError, resolve_kernel


EngineStatus = Literal["production", "experimental", "legacy"]
ExecutionTarget = Literal["cpu", "gpu"]
FrequencyRegime = Literal[
    "static", "low", "intermediate", "wideband", "high",
    "screened_moderate", "screened_strong",
]
KernelFamily = Literal[
    "laplace", "yukawa", "helmholtz", "biharmonic", "stokes", "navier",
    "maxwell", "polyharmonic", "convection_diffusion", "anisotropic_elliptic",
    "custom",
]
EngineName = Literal[
    "exp_m2l", "taylor_m2l", "orthonormal_pde_m2l", "box_dmk", "dmk",
    "wideband_helmholtz_2d", "wideband_helmholtz_3d",
    "pyfmmlib", "sumpy", "flatiron_fmm",
]

LOW_FREQ_KH_MAX, WIDEBAND_KH_SWITCH, HIGH_FREQ_KH_MIN = 1.0, 4.0, 16.0
YUKAWA_MODERATE_KH_MIN, YUKAWA_STRONG_KH_MIN = 1.0, 8.0
HIGH_ACCURACY_TOL_THRESHOLD: float = 1.0e-10

_ALL_FAMILIES: tuple[KernelFamily, ...] = get_args(KernelFamily)
_ALL_REGIMES: tuple[FrequencyRegime, ...] = get_args(FrequencyRegime)
_STRICTLY_STATIC = frozenset({"laplace", "biharmonic", "stokes", "polyharmonic"})
_OSCILLATORY = frozenset({"helmholtz", "maxwell"})
_NONCLASSICAL = frozenset(
    {"polyharmonic", "convection_diffusion", "anisotropic_elliptic"}
)
_REG_TO_FAM: dict[str, KernelFamily] = {
    "laplace": "laplace", "yukawa": "yukawa", "helmholtz": "helmholtz",
    "biharmonic": "biharmonic", "stokes": "stokes", "elasticity": "navier",
    "maxwell": "maxwell", "anisotropic_diffusion": "anisotropic_elliptic",
}
_EXTRA_ALIASES: dict[str, KernelFamily] = {
    "laplacian": "laplace", "brinkman": "stokes", "brinkmanlet": "stokes",
    "navier_cauchy": "navier", "elastodynamics": "navier",
    **dict.fromkeys(
        ("polyharmonic", "screened_biharmonic", "modified_biharmonic",
         "multi_helmholtz"),
        "polyharmonic",
    ),
    **dict.fromkeys(
        ("convection_diffusion", "advection_diffusion"), "convection_diffusion"
    ),
    "anisotropic_elliptic": "anisotropic_elliptic",
    **dict.fromkeys(("custom", "generic", "arbitrary", "symbolic"), "custom"),
}
_SUMPY_CLS_FAM: tuple[tuple[str, KernelFamily], ...] = (
    ("Laplace", "laplace"), ("Yukawa", "yukawa"), ("Helmholtz", "helmholtz"),
    ("Biharmonic", "biharmonic"), ("Stokeslet", "stokes"),
    ("Stresslet", "stokes"), ("Brinkmanlet", "stokes"),
    ("Elasticity", "navier"), ("NavierCauchy", "navier"),
)
_DMK_CLS_FAM: tuple[tuple[str, KernelFamily], ...] = (
    ("Laplace", "laplace"), ("Yukawa", "yukawa"), ("Helmholtz", "helmholtz"),
    ("Stokes", "stokes"), ("Maxwell", "maxwell"),
)
_CLS_TO_FAM: dict[str, KernelFamily] = {
    **{
        f"{p}{s}": fam
        for p, fam in _SUMPY_CLS_FAM for s in ("Kernel", "ComponentKernel")
    },
    **{f"{p}DMKKernel": fam for p, fam in _DMK_CLS_FAM},
}


@dataclass(frozen=True)
class EngineSpec:
    """Static registry specification for a far-field engine in Volumential."""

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
    """Deterministic recommendation returned by :func:`select_far_field_engine`."""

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


_TK: tuple[KernelFamily, ...] = (
    "laplace", "yukawa", "helmholtz", "biharmonic", "stokes", "navier", "custom",
)
_OK: tuple[KernelFamily, ...] = (
    *_TK[:-1], "polyharmonic", "convection_diffusion",
    "anisotropic_elliptic", "custom",
)
_SM: tuple[FrequencyRegime, ...] = ("static", "low", "screened_moderate")
_OR: tuple[FrequencyRegime, ...] = (
    *_SM[:2], "intermediate", *_SM[2:], "screened_strong",
)
_WB: tuple[FrequencyRegime, ...] = ("low", "intermediate", "wideband", "high")
_OPT: tuple[FrequencyRegime, ...] = ("static", "low", "intermediate", "wideband")
_CG: tuple[ExecutionTarget, ...] = ("cpu", "gpu")
_SPECS: tuple[EngineSpec, ...] = (
    EngineSpec(
        "exp_m2l", "volumential.fmm.exp_m2l", "make_exp_m2l_solver", "production",
        (3,), ("laplace", "yukawa"), _CG, True, True, _SM,
        "3D spherical-harmonic 6-cone diagonal exponential M2L.", "taylor_m2l",
    ),
    EngineSpec(
        "taylor_m2l", "volumential.fmm.taylor_m2l", "make_taylor_m2l_solver",
        "production", (1, 2, 3), _TK, _CG, True, True, _SM,
        "1D/2D/3D PDE-compressed Cartesian Taylor 2d-cone FMM.",
        "orthonormal_pde_m2l",
    ),
    EngineSpec(
        "orthonormal_pde_m2l", "volumential.fmm.taylor_m2l",
        "make_taylor_m2l_solver", "production", (1, 2, 3), _OK, _CG, True, True,
        _OR, "Orthonormal Legendre PDE nullspace basis inside TaylorM2L.",
        "taylor_m2l",
    ),
    EngineSpec(
        "box_dmk", "volumential.dmk.box_dmk", "make_box_dmk_solver", "production",
        (2, 3), ("laplace", "yukawa"), _CG, True, False, _SM,
        "Table-free Box-DMK with separable Sum-of-Gaussians List 1.", "taylor_m2l",
    ),
    EngineSpec(
        "dmk", "volumential.dmk.solver", "DMKBoxTreeSolver", "production",
        (2, 3), ("laplace", "yukawa", "helmholtz", "stokes", "maxwell"), _CG,
        True, True, ("static", "low", "intermediate", "screened_moderate"),
        "Multi-kernel DMK with directional plane-wave sweeps.", "sumpy",
    ),
    EngineSpec(
        "wideband_helmholtz_2d", "volumential.fmm.wideband_helmholtz_2d",
        "WidebandHelmholtz2DFMM", "production", (2,), ("helmholtz",), ("cpu",),
        True, False, _WB, "Compiled C99+OpenMP 2D wideband Helmholtz FMM.",
        "orthonormal_pde_m2l",
    ),
    EngineSpec(
        "wideband_helmholtz_3d", "volumential.fmm.wideband_helmholtz_3d",
        "WidebandHelmholtz3DFMM", "production", (3,), ("helmholtz",), ("cpu",),
        True, False, _WB, "Compiled C99+OpenMP 3D wideband Helmholtz FMM.",
        "orthonormal_pde_m2l",
    ),
    EngineSpec(
        "pyfmmlib", "volumential.fmm.fmmlib", "FPNDFMMLibExpansionWrangler",
        "legacy", (2, 3), ("laplace", "helmholtz"), ("cpu",), True, True, _OPT,
        "Host Fortran pyfmmlib M2L wrangler.", "sumpy",
    ),
    EngineSpec(
        "sumpy", "volumential.fmm.sumpy", "FPNDSumpyExpansionWrangler", "legacy",
        (1, 2, 3), _ALL_FAMILIES, _CG, True, True, _ALL_REGIMES,
        "Universal symbolic OpenCL sumpy wrangler.", None,
    ),
    EngineSpec(
        "flatiron_fmm", "volumential.fmm.flatiron", "make_flatiron_fmm_solver",
        "legacy", (2, 3), ("laplace", "helmholtz", "stokes", "biharmonic"),
        ("cpu",), True, True, _OPT,
        "External Flatiron fmm2dpy/fmm3dpy volume-FMM bridge.", "taylor_m2l",
    ),
)
#: Canonical registry of all far-field engines in Volumential.
ENGINE_REGISTRY: dict[EngineName, EngineSpec] = {s.name: s for s in _SPECS}


def normalize_kernel_family(kernel: Any) -> KernelFamily:
    """Normalize a string alias, :mod:`sumpy` kernel, or DMK kernel to a family."""
    if isinstance(kernel, str):
        key = "_".join(kernel.strip().lower().replace("-", "_").split())
        if key in _EXTRA_ALIASES:
            return _EXTRA_ALIASES[key]
        try:
            return _REG_TO_FAM[resolve_kernel(key).name]
        except UnsupportedCapabilityError:
            valid = ", ".join(sorted(_ALL_FAMILIES))
            raise ValueError(
                f"Unknown kernel family {kernel!r}; expected one of: {valid}"
            ) from None
    get_base = getattr(kernel, "get_base_kernel", None)
    base = get_base() if callable(get_base) else kernel
    cls_name = type(base).__name__
    if cls_name in _CLS_TO_FAM:
        return _CLS_TO_FAM[cls_name]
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
    kernel_family: KernelFamily, kh: float = 0.0
) -> FrequencyRegime:
    """Classify the dimensionless frequency or screening regime."""
    kh_val = float(kh)
    if not math.isfinite(kh_val) or kh_val < 0.0:
        raise ValueError(f"kh must be finite and >= 0.0, got {kh!r}")
    if kernel_family in _STRICTLY_STATIC:
        if kh_val > 0.0:
            raise ValueError(
                f"Static kernel {kernel_family!r} requires kh == 0.0, got {kh!r}"
            )
        return "static"
    if kernel_family == "yukawa":
        return (
            "low" if kh_val < YUKAWA_MODERATE_KH_MIN else (
                "screened_moderate" if kh_val < YUKAWA_STRONG_KH_MIN
                else "screened_strong"
            )
        )
    if kernel_family not in _OSCILLATORY and kh_val == 0.0:
        return "static"
    if kh_val < LOW_FREQ_KH_MAX:
        return "low"
    if kh_val < WIDEBAND_KH_SWITCH:
        return "intermediate"
    if (
        kernel_family in _OSCILLATORY or kernel_family == "navier"
    ) and kh_val >= HIGH_FREQ_KH_MIN:
        return "high"
    return "wideband"


def _normalize_target(target: str) -> ExecutionTarget:
    norm = str(target).strip().lower()
    if norm in ("cpu", "host", "openmp", "loopty-c", "pocl"):
        return "cpu"
    if norm in ("gpu", "cuda", "opencl-gpu", "device"):
        return "gpu"
    raise ValueError(f"Unsupported target {target!r}; expected 'cpu' or 'gpu'.")


def _resolve_policy(
    fam: KernelFamily, dim: int, tol: float, kh: float,
    reg: FrequencyRegime, tgt: ExecutionTarget, table_free: bool,
) -> tuple[EngineName, str, tuple[EngineName, ...], dict[str, Any]]:
    cpu = tgt == "cpu"
    be = "loopty-c" if cpu else "opencl"
    prec = DEFAULT_PRECISION_POLICY.select(tol, precision="auto", has_fp16=True).tier
    hi = tol <= HIGH_ACCURACY_TOL_THRESHOLD
    base: dict[str, Any] = {"tol": tol, "backend": be, "precision": prec}
    ortho = {**base, "basis": "legendre", "precision": "fp64" if hi else prec}
    auto = {**base, "basis": "auto"}
    dmk_h = {"eps": tol, "backend": be, "precision": prec}

    if table_free:
        if dim not in (2, 3) or fam not in ("laplace", "yukawa"):
            raise ValueError(
                f"table_free=True is supported only for 2D/3D laplace/yukawa, "
                f"got {fam!r} {dim}D"
            )
        fb0: tuple[EngineName, ...] = (
            ("exp_m2l", "taylor_m2l", "sumpy") if dim == 3
            else ("taylor_m2l", "sumpy")
        )
        return "box_dmk", f"Table-free Box-DMK for {dim}D {fam}.", fb0, dmk_h
    if dim == 1:
        if fam == "yukawa" and not hi and kh < 1.0:
            return ("taylor_m2l", "1D weakly screened Yukawa via TaylorM2L.",
                    ("orthonormal_pde_m2l", "sumpy"),
                    {**auto, "m2l_mode": "monomial_exp"})
        use_o = hi or reg != "static"
        return (
            ("orthonormal_pde_m2l", f"1D {fam} ({reg}) via Legendre.",
             ("taylor_m2l", "sumpy"), {**ortho, "m2l_mode": "auto"})
            if use_o else
            ("taylor_m2l", f"1D {fam} via 2-cone TaylorM2L.",
             ("orthonormal_pde_m2l", "sumpy"), {**auto, "m2l_mode": "auto"})
        )
    if fam in ("laplace", "yukawa"):
        k_kw = {"kernel_type": "yukawa"} if fam == "yukawa" else {}
        tag = f"Yukawa (kappa*H={kh:g})" if fam == "yukawa" else "Laplace"
        if (fam == "laplace" and dim == 2 and hi) or (
            fam == "yukawa" and (hi or kh >= WIDEBAND_KH_SWITCH)
        ):
            fb: tuple[EngineName, ...] = (
                ("exp_m2l", "taylor_m2l", "box_dmk", "sumpy") if dim == 3
                else ("taylor_m2l", "box_dmk", "sumpy")
            )
            return ("orthonormal_pde_m2l", f"{dim}D {tag} via Legendre PDE.", fb,
                    {**ortho, "m2l_mode": "monomial_exp", "pde_conforming": "auto"})
        if dim == 3:
            ext = (
                {"list1_strategy": "pde_conforming_or_factored",
                 "traversal_mode": "implicit_morton" if cpu else "auto"}
                if fam == "laplace" else {}
            )
            return ("exp_m2l", f"3D {tag} via 6-cone ExpM2L.",
                    ("taylor_m2l", "orthonormal_pde_m2l", "box_dmk", "sumpy"),
                    {**base, **k_kw, "use_merge_shift": True,
                     "pde_conforming": "auto", **ext})
        return ("taylor_m2l", f"2D {tag} via 4-cone TaylorM2L.",
                ("box_dmk", "orthonormal_pde_m2l", "sumpy"),
                {**auto, **k_kw, "m2l_mode": "monomial_exp",
                 "pde_conforming": "auto"})
    if fam == "helmholtz":
        if reg in ("wideband", "high"):
            if cpu:
                wb: EngineName = (
                    "wideband_helmholtz_2d" if dim == 2 else "wideband_helmholtz_3d"
                )
                return (wb, f"{dim}D Helmholtz (kH={kh:g}) on CPU via {wb}.",
                        ("orthonormal_pde_m2l", "pyfmmlib", "sumpy"),
                        {"tol": tol, "use_native_c": True,
                         "normalization": "green"})
            return ("orthonormal_pde_m2l",
                    f"{dim}D Helmholtz (kH={kh:g}) on GPU via Legendre 2-shell.",
                    ("sumpy",), {**ortho, "m2l_mode": "svd", "precision": "fp64"})
        if reg == "intermediate" or hi:
            fbh: tuple[EngineName, ...] = (
                ("pyfmmlib", "dmk", "sumpy") if cpu else ("dmk", "sumpy")
            )
            return ("orthonormal_pde_m2l",
                    f"{dim}D Helmholtz ({reg}) via Legendre 2-shell SVD.",
                    fbh, {**ortho, "m2l_mode": "svd"})
        fbhl: tuple[EngineName, ...] = (
            ("orthonormal_pde_m2l", "dmk", "pyfmmlib", "sumpy") if cpu
            else ("orthonormal_pde_m2l", "dmk", "sumpy")
        )
        return ("taylor_m2l", f"{dim}D low-kH Helmholtz via TaylorM2L.", fbhl,
                {**auto, "kernel_type": "helmholtz", "m2l_mode": "auto"})
    if fam == "maxwell":
        return (
            "dmk", f"3D Maxwell (kH={kh:g}) via DMKBoxTreeSolver.", ("sumpy",), dmk_h
        )
    mode = "monomial_exp" if (fam == "biharmonic" and dim == 3) else "svd"
    ext = {"pde_conforming": "auto"} if fam in ("biharmonic", "stokes") else {}
    if fam in _NONCLASSICAL or hi or reg != "static":
        fbo: tuple[EngineName, ...] = (
            ("taylor_m2l", "dmk", "sumpy") if fam == "stokes"
            else ("taylor_m2l", "sumpy")
        )
        return ("orthonormal_pde_m2l", f"{dim}D {fam} via Legendre PDE.",
                fbo, {**ortho, "m2l_mode": mode, **ext})
    fbt: tuple[EngineName, ...] = (
        ("dmk", "orthonormal_pde_m2l", "sumpy") if fam == "stokes"
        else ("orthonormal_pde_m2l", "sumpy")
    )
    return ("taylor_m2l", f"{dim}D {fam} via TaylorM2L ({mode}).",
            fbt, {**auto, "m2l_mode": mode, **ext})


def select_far_field_engine(
    kernel: Any, dim: int, tol: float = 1.0e-9, kh: float = 0.0,
    adaptive: bool = False, target: str = "cpu",
    *, table_free: bool = False, allow_experimental: bool = True,
) -> EngineChoice:
    """Select the single canonical far-field engine for a given problem regime."""
    if isinstance(dim, bool) or not isinstance(dim, int) or dim not in (1, 2, 3):
        raise ValueError(f"dim must be 1, 2, or 3, got {dim!r}")
    tol_val = float(tol)
    if not math.isfinite(tol_val) or not (0.0 < tol_val < 1.0):
        raise ValueError(f"tol must be strictly between 0 and 1, got {tol!r}")
    family, norm_target, kh_val = (
        normalize_kernel_family(kernel), _normalize_target(target), float(kh)
    )
    regime = classify_frequency_regime(family, kh_val)
    if family == "maxwell" and dim != 3:
        raise ValueError(
            f"Maxwell kernels are supported only in dim=3, got dim={dim}"
        )
    if family in ("stokes", "navier") and dim == 1:
        raise ValueError(
            f"Vector PDE family {family!r} requires dim in (2, 3), got 1"
        )
    engine, why, raw_fb, hints = _resolve_policy(
        family, dim, tol_val, kh_val, regime, norm_target, table_free
    )
    spec = ENGINE_REGISTRY[engine]
    fb_tuple: tuple[EngineName, ...] = tuple(dict.fromkeys(
        n for n in raw_fb
        if n != engine and (
            allow_experimental or ENGINE_REGISTRY[n].status != "experimental"
        )
    ))
    return EngineChoice(
        engine, spec.module, spec.entry_point, spec.status, family, dim, tol_val,
        kh_val, regime, norm_target, bool(adaptive), why,
        fb_tuple[0] if fb_tuple else None, fb_tuple, hints,
    )


def list_engines(
    *, status: EngineStatus | None = None, dim: int | None = None,
    kernel: Any | None = None, target: str | None = None,
) -> tuple[EngineSpec, ...]:
    """Filter and return registered :class:`EngineSpec` entries."""
    fam = normalize_kernel_family(kernel) if kernel is not None else None
    norm_target = _normalize_target(target) if target is not None else None
    return tuple(
        s for s in ENGINE_REGISTRY.values()
        if (status is None or s.status == status)
        and (dim is None or dim in s.supported_dims)
        and (fam is None or fam in s.supported_kernels)
        and (norm_target is None or norm_target in s.supported_targets)
    )


def format_engine_table() -> str:
    """Format :data:`ENGINE_REGISTRY` as a concise Markdown summary table."""
    hdr = [
        "| Engine | Status | Dims | Targets | Adaptive | Table-Free | Fallback |",
        "| --- | --- | --- | --- | --- | --- | --- |",
    ]
    return "\n".join([
        *hdr,
        *(
            f"| `{s.name}` | `{s.status}` | "
            f"{'/'.join(f'{d}D' for d in s.supported_dims)} | "
            f"{', '.join(s.supported_targets)} | "
            f"{'yes' if s.supports_adaptive else 'no'} | "
            f"{'yes' if not s.requires_list1_table else 'no'} | "
            f"`{s.default_fallback or 'none'}` |"
            for s in ENGINE_REGISTRY.values()
        ),
    ])


__all__ = [
    "ENGINE_REGISTRY", "HIGH_ACCURACY_TOL_THRESHOLD", "HIGH_FREQ_KH_MIN",
    "LOW_FREQ_KH_MAX", "WIDEBAND_KH_SWITCH", "YUKAWA_MODERATE_KH_MIN",
    "YUKAWA_STRONG_KH_MIN", "EngineChoice", "EngineName", "EngineSpec",
    "EngineStatus", "ExecutionTarget", "FrequencyRegime", "KernelFamily",
    "classify_frequency_regime", "format_engine_table", "list_engines",
    "normalize_kernel_family", "select_far_field_engine",
]
