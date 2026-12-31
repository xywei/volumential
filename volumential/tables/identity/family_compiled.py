# SPDX-License-Identifier: MIT
"""Compiled Loopty kernels and recurrence inputs for the family table builder."""

from __future__ import annotations

import math
from collections.abc import Callable
from functools import cache, lru_cache
from typing import TYPE_CHECKING, Any

import numpy as np

from volumential.tables.identity import family_kernels
from volumential.tables.identity.legendre import (
    accurate_gauss_rule,
    legendre_values,
)


if TYPE_CHECKING:
    from loopty import Schedule


__all__ = [
    "backward_recurrence", "compiled", "kernel_schedule",
    "line_arguments", "weighted_legendre",
]

_FORWARD_GROWTH, _BACKWARD_ERROR = 1e3, 1e-18


def _one_backward_recurrence(kernel: Any) -> Callable[[Schedule], Schedule]:
    return lambda schedule: schedule.contract(kernel.Qb, lambda s, b, i: (b, i))


_SCHEDULES = {
    name: _one_backward_recurrence(getattr(family_kernels, name))
    for name in ("directional_stress_faces", "edge_functions",
                 "radial_offset_faces")
}


def kernel_schedule(name: str) -> Schedule:
    """Return the checked Loopty schedule for kernel *name*."""
    from loopty import Schedule

    return _SCHEDULES.get(name, lambda s: s)(
        Schedule(getattr(family_kernels, name), target="c"))


@cache
def compiled(name: str) -> Any:
    """Compile and cache the Loopty C kernel *name*."""
    k = getattr(family_kernels, name)
    if hasattr(k, "compile_c"):
        return k.compile_c(_SCHEDULES.get(name))
    from volumential._runtime.native_c_backend import compile_native_c_schedule

    return compile_native_c_schedule(kernel_schedule(name))


@lru_cache(maxsize=64)
def backward_recurrence(n: int) -> tuple[np.ndarray, float]:
    """Miller backward-recurrence coefficients for ``Q_b`` and forward switch."""
    lr = math.log(_FORWARD_GROWTH) / (2.0 * (n + 1))
    b = np.arange(n + 1 + math.ceil(-0.5 * math.log(_BACKWARD_ERROR) / lr),
                  dtype=np.float64)
    return np.stack([(2 * b + 3) / (b + 1), (b + 2) / (b + 1)], axis=1), math.exp(lr)


def line_arguments(n: int, faces: int) -> dict[str, Any]:
    """Common line-kernel arguments (Miller table, depth, threshold, ``Qb``)."""
    miller, rho_forward = backward_recurrence(n)
    return {"miller": miller, "D": miller.shape[0] - n, "rho_forward": rho_forward,
            "Qb": np.empty((n + miller.shape[0] + 2, faces))}


@lru_cache(maxsize=1024)
def weighted_legendre(n: int, n_nodes: int) -> tuple[np.ndarray, np.ndarray]:
    """Return Gauss nodes and ``w_s P_b(v_s)`` for ``b < n``."""
    nodes, weights = accurate_gauss_rule(n_nodes)
    return nodes, weights * legendre_values(nodes, n)
