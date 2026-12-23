# SPDX-License-Identifier: MIT
"""The compiled kernels of the kernel-family table builder, and their inputs.

The kernels of :mod:`~volumential.tables.identity.family_kernels` with their
schedules, compiled on first use, and the coefficients of the recurrences and
quadratures they take.
"""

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
    "backward_recurrence",
    "compiled",
    "kernel_schedule",
    "line_arguments",
    "weighted_legendre",
]

#: The backward recurrence for ``Q_b(lambda)`` is used where the forward one
#: would amplify rounding errors by more than this.
_FORWARD_GROWTH = 1e3
#: Relative truncation error of the backward recurrence.
_BACKWARD_ERROR = 1e-18


def _one_backward_recurrence(kernel: Any) -> Callable[[Schedule], Schedule]:
    # each line reads only its own backward recurrence
    return lambda schedule: schedule.contract(kernel.Qb, lambda s, b, i: (b, i))


#: What is done to a kernel's loops and storage, where not left as written.
_SCHEDULES = {
    name: _one_backward_recurrence(getattr(family_kernels, name))
    for name in ("directional_faces", "distance_faces", "edge_functions",
                 "inverse_distance_faces", "line_moments", "offset_faces",
                 "stress_faces")
}


def kernel_schedule(name: str) -> Schedule:
    """The checked schedule of a kernel of the module ``family_kernels``."""
    from loopty import Schedule

    schedule = Schedule(getattr(family_kernels, name), target="c")
    return _SCHEDULES.get(name, lambda s: s)(schedule)


@cache
def compiled(name: str) -> Any:
    """The kernel *name*, ready to call.

    A Loopty with ``Kernel.compile_c`` keeps the check and the build on disk,
    and a later process loads them in a few hundredths of a second.  Older
    ones trace and check in every process, which takes about a second.
    """
    kernel = getattr(family_kernels, name)
    if hasattr(kernel, "compile_c"):
        return kernel.compile_c(_SCHEDULES.get(name))
    from volumential._runtime.native_c_backend import compile_native_c_schedule

    return compile_native_c_schedule(kernel_schedule(name))


@lru_cache(maxsize=64)
def backward_recurrence(n: int) -> tuple[np.ndarray, float]:
    """Coefficients of the recurrence for ``Q_b``, ``b < n + 2``, and its switch.

    The forward recurrence is used for ``rho(lambda)^(2 (n + 1)) <=``
    :data:`_FORWARD_GROWTH`.  Beyond that ``rho`` the backward recurrence gains
    a factor ``rho^2`` per degree, so one depth serves every ``lambda``.
    """
    log_rho = math.log(_FORWARD_GROWTH) / (2.0 * (n + 1))
    depth = n + 1 + math.ceil(-0.5 * math.log(_BACKWARD_ERROR) / log_rho)
    b = np.arange(depth, dtype=np.float64)
    coefficients = np.stack([(2 * b + 3) / (b + 1), (b + 2) / (b + 1)], axis=1)
    return coefficients, math.exp(log_rho)


def line_arguments(n: int, faces: int) -> dict[str, Any]:
    """What every kernel that integrates along lines takes, for ``b < n``.

    :arg faces: the faces of the call.
    """
    miller, rho_forward = backward_recurrence(n)
    return {"miller": miller, "D": miller.shape[0] - n, "rho_forward": rho_forward,
            "Qb": np.empty((n + miller.shape[0] + 2, faces))}


@lru_cache(maxsize=1024)
def weighted_legendre(n: int, n_nodes: int) -> tuple[np.ndarray, np.ndarray]:
    """Gauss nodes, and ``w_s P_b(v_s)`` for ``b < n``."""
    nodes, weights = accurate_gauss_rule(n_nodes)
    return nodes, weights * legendre_values(nodes, n)
