# SPDX-License-Identifier: MIT
"""Layer-0 registry of Loopty AOT kernel bundles for :mod:`volumential._native`.

Keeps Layer-0 acyclic: built-in groups reference only Layer-0 kernels from
:mod:`volumential._runtime.tensor_ops`, while higher layers may register
additional kernel groups lazily via :func:`register_aot_kernel_group`.
"""

from __future__ import annotations

import importlib
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np


def _lazy_bundle_callable(
    module_name: str, attr_name: str
) -> Callable[[str], Any]:
    """Resolve a higher-layer AOT builder dynamically to keep Layer 0 acyclic."""

    def _call(target: str) -> Any:
        mod = importlib.import_module(module_name)
        return getattr(mod, attr_name)(target)

    return _call


@dataclass(frozen=True)
class NativeBundleSpec:
    """Declarative specification for one AOT kernel bundle."""

    name: str
    description: str
    build_kernels: Callable[[str], Mapping[str, Any]]
    build_external_modules: Callable[[str], Sequence[Any]] | None = None


def _build_core_kernels(target: str) -> dict[str, Any]:
    """Return Layer-0 checked Loopty schedules for the ``core`` AOT bundle."""
    from loopty import Schedule

    from volumential._runtime.tensor_ops import (
        copy_2d_contiguous_kernel,
        transpose_2d_kernel,
    )

    eff_target = "c" if target in ("c", "native") else target
    specs: dict[str, Any] = {}
    for dt_tag, dt in (("f32", np.float32), ("f64", np.float64)):
        k_copy = copy_2d_contiguous_kernel.specialize(T_any=dt)
        s_copy = Schedule(k_copy, target=eff_target)
        if eff_target == "c":
            s_copy = s_copy.parallel(s_copy.loop("i")).with_host_isa()
        specs[f"volumential_copy_2d_{dt_tag}"] = s_copy

        k_tr = transpose_2d_kernel.specialize(T_mat=dt)
        s_tr = Schedule(k_tr, target=eff_target)
        if eff_target == "c":
            s_tr = s_tr.parallel(s_tr.loop("j")).with_host_isa()
        specs[f"volumential_transpose_2d_{dt_tag}"] = s_tr
    return specs


_REGISTRY: dict[str, NativeBundleSpec] = {
    "core": NativeBundleSpec(
        name="core",
        description=(
            "Layer-0 checked Loopty runtime primitives "
            "(1D permutation and multi-channel gather in FP32/FP64)."
        ),
        build_kernels=_build_core_kernels,
    ),
    "adaptive_fmm": NativeBundleSpec(
        name="adaptive_fmm",
        description=(
            "Adaptive 2D/3D Laplace/Yukawa/Helmholtz FMM Loopty AOT kernels "
            "and external algorithmic tree/FFT helpers."
        ),
        build_kernels=_lazy_bundle_callable(
            "volumential.fmm._adaptive_fmm_kernels",
            "build_adaptive_fmm_aot_kernels",
        ),
        build_external_modules=_lazy_bundle_callable(
            "volumential.fmm._adaptive_fmm_kernels",
            "build_adaptive_fmm_external_modules",
        ),
    ),
    "classical_fmm": NativeBundleSpec(
        name="classical_fmm",
        description=(
            "Classical 2D/3D Laplace/Helmholtz/Yukawa/Stokes/Maxwell/"
            "Biharmonic FMM Loopty AOT kernels and special-function helpers."
        ),
        build_kernels=_lazy_bundle_callable(
            "volumential.fmm._classical_kernels",
            "build_classical_aot_kernels",
        ),
        build_external_modules=_lazy_bundle_callable(
            "volumential.fmm._classical_kernels",
            "build_classical_external_modules",
        ),
    ),
    "pareto_volume": NativeBundleSpec(
        name="pareto_volume",
        description=(
            "Pareto 3D volume SOG List-1, ExpM2L, and Box-DMK dense Loopty "
            "AOT kernels in FP32/FP64."
        ),
        build_kernels=_lazy_bundle_callable(
            "volumential.fmm._pareto_kernels",
            "build_pareto_aot_kernels",
        ),
    ),
}


def register_aot_kernel_group(
    spec: NativeBundleSpec,
    *,
    overwrite: bool = False,
) -> None:
    """Register a named :class:`NativeBundleSpec` for AOT compilation."""
    if not overwrite and spec.name in _REGISTRY:
        raise ValueError(
            f"AOT kernel group {spec.name!r} is already registered; "
            "pass overwrite=True to replace it"
        )
    _REGISTRY[spec.name] = spec


def list_aot_kernel_groups() -> tuple[str, ...]:
    """Return sorted names of all registered AOT kernel bundles."""
    return tuple(sorted(_REGISTRY))


def get_aot_kernel_group(name: str) -> NativeBundleSpec:
    """Return the :class:`NativeBundleSpec` registered under *name*."""
    if name not in _REGISTRY:
        avail = ", ".join(sorted(_REGISTRY))
        raise KeyError(
            f"Unknown AOT kernel bundle {name!r}; available bundles: {avail}"
        )
    return _REGISTRY[name]


__all__ = [
    "NativeBundleSpec",
    "get_aot_kernel_group",
    "list_aot_kernel_groups",
    "register_aot_kernel_group",
]
