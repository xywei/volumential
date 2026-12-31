# SPDX-License-Identifier: MIT
"""Layer-0 registry of Loopty AOT kernel bundles for :mod:`volumential._native`."""

from __future__ import annotations

import importlib
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np


def _lazy(mod: str, attr: str) -> Callable[[str], Any]:
    """Resolve a higher-layer AOT builder lazily to keep Layer 0 acyclic."""
    def _call(target: str) -> Any:
        return getattr(importlib.import_module(mod), attr)(target)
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

    from volumential._runtime import tensor_ops as tops

    eff = "c" if target in ("c", "native") else target
    ops = (("volumential_copy_2d", tops.copy_2d_contiguous_kernel, "T_any", "i"),
           ("volumential_transpose_2d", tops.transpose_2d_kernel, "T_mat", "j"))
    out: dict[str, Any] = {}
    for tag, dt in (("f32", np.float32), ("f64", np.float64)):
        for pfx, knl, tv, lp in ops:
            s = Schedule(knl.specialize(**{tv: dt}), target=eff)
            out[f"{pfx}_{tag}"] = (
                s.parallel(s.loop(lp)).with_host_isa() if eff == "c" else s
            )
    return out

_SPECS: tuple[tuple[str, str, str, str, str | None], ...] = (
    ("adaptive_fmm", "Adaptive 2D/3D FMM AOT kernels and external helpers.",
     "volumential.fmm._adaptive_fmm_kernels", "build_adaptive_fmm_aot_kernels",
     "build_adaptive_fmm_external_modules"),
    ("classical_fmm", "Classical 2D/3D FMM AOT kernels and helpers.",
     "volumential.fmm._classical_kernels", "build_classical_aot_kernels",
     "build_classical_external_modules"),
    ("pareto_volume", "Pareto 3D volume SOG, ExpM2L, and Box-DMK AOT kernels.",
     "volumential.fmm._pareto_kernels", "build_pareto_aot_kernels", None),
)
_REGISTRY: dict[str, NativeBundleSpec] = {
    "core": NativeBundleSpec("core", "Layer-0 primitives.", _build_core_kernels),
    **{n: NativeBundleSpec(n, d, _lazy(m, kf), _lazy(m, ef) if ef else None)
       for n, d, m, kf, ef in _SPECS},
}

def register_aot_kernel_group(
    spec: NativeBundleSpec, *, overwrite: bool = False
) -> None:
    """Register a named :class:`NativeBundleSpec` for AOT compilation."""
    if not overwrite and spec.name in _REGISTRY:
        raise ValueError(f"AOT group {spec.name!r} exists; pass overwrite=True")
    _REGISTRY[spec.name] = spec

def list_aot_kernel_groups() -> tuple[str, ...]:
    """Return sorted names of all registered AOT kernel bundles."""
    return tuple(sorted(_REGISTRY))

def get_aot_kernel_group(name: str) -> NativeBundleSpec:
    """Return the :class:`NativeBundleSpec` registered under *name*."""
    if name not in _REGISTRY:
        raise KeyError(f"Unknown AOT bundle {name!r}; valid: {sorted(_REGISTRY)}")
    return _REGISTRY[name]

__all__ = [
    "NativeBundleSpec", "get_aot_kernel_group", "list_aot_kernel_groups",
    "register_aot_kernel_group",
]
