# SPDX-License-Identifier: MIT
"""Configuration dataclass for the Wave-11 Taylor M2L FMM engine."""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any, Literal

from volumential._runtime.native_c_backend import (
    CPUBackend,
    NativeCUnavailableError,
    native_c_available,
    normalize_cpu_backend,
)
from volumential._runtime.precision import PrecisionPolicy
from volumential.fmm.pde_conforming.config import PDEConformingConfig
from volumential.fmm.unequal_lists import check_unequal_lists_route


def _check_choice(name: str, val: Any, allowed: tuple[str, ...]) -> None:
    """Validate that *val* belongs to *allowed* string choices."""
    if val not in allowed:
        opts = ", ".join(repr(x) for x in allowed)
        raise ValueError(f"unknown {name}={val!r}; expected one of {opts}")


def _validate_common_m2l_config(cfg: Any, cls_name: str) -> None:
    """Validate fields shared across ``TaylorM2LConfig`` and ``ExpM2LConfig``."""
    tol_f = float(cfg.tol)
    if not math.isfinite(tol_f) or tol_f <= 0.0 or tol_f > 0.1:
        raise ValueError(f"tol must lie in (0, 0.1], got {cfg.tol!r}")
    if cfg.order is not None and int(cfg.order) < 2:
        raise ValueError(f"order must be >= 2, got {cfg.order!r}")
    _check_choice("transform", cfg.transform, ("auto", "cpu", "gpu"))
    _check_choice(
        "m2m_mode", cfg.m2m_mode, ("auto", "dense_wh", "rotate_shift_rotate")
    )
    check_unequal_lists_route(cfg.unequal_lists)
    if not isinstance(cfg.use_native_c, bool):
        raise TypeError(
            f"use_native_c must be a bool, got {type(cfg.use_native_c).__name__}"
        )
    raw = None if (cfg.use_native_c and cfg.backend == "opencl") else cfg.backend
    resolved = normalize_cpu_backend(raw, use_native_c=cfg.use_native_c)
    object.__setattr__(cfg, "backend", resolved)
    if resolved == "loopty-c" and not native_c_available():
        raise NativeCUnavailableError(
            f"{cls_name}(backend='loopty-c') requires a working C99 "
            "compiler; install gcc/clang or use backend='opencl'."
        )


@dataclass(frozen=True)
class TaylorM2LConfig:
    """Configuration for :class:`TaylorM2LFarFieldEngine`.

    Controls far-field tolerance/order, ``m2l_mode``, ``m2m_mode``, basis,
    precision tier, backend (``'opencl'``/``'loopty-c'``), PDE-conforming
    List-1 acceleration, adaptive List-3/4 routing, and optional custom PDEs.
    """

    tol: float = 1e-9
    order: int | None = None
    m2l_mode: str = "auto"
    precision: str = "auto"
    precision_policy: PrecisionPolicy | None = None
    transform: str = "auto"
    use_merge_shift: bool = True
    pde_conforming: bool | str | PDEConformingConfig | dict | None = "auto"
    traversal_mode: str = "auto"
    list4_upsampling: float | None = None
    kernel_type: str = "laplace"
    kappa: float = 0.0
    helmholtz_k: float = 0.0
    backend: CPUBackend = "opencl"
    use_native_c: bool = False
    basis: str = "auto"
    order_by_level: dict | Sequence[int] | Literal["auto"] | None = None
    pde_terms: dict | None = None
    pde_expr: Any = None
    pde_diff_vars: Sequence[Any] | None = None
    pde_params: dict | None = None
    m2m_mode: str = "auto"
    unequal_lists: str = "auto"

    @property
    def effective_backend(self) -> CPUBackend:
        """Resolved CPU execution backend (``'opencl'`` or ``'loopty-c'``)."""
        return (
            "loopty-c"
            if (self.backend == "loopty-c" or self.use_native_c)
            else "opencl"
        )

    def __post_init__(self) -> None:
        """Validate configuration fields."""
        _validate_common_m2l_config(self, "TaylorM2LConfig")
        _check_choice("m2l_mode", self.m2l_mode, ("auto", "monomial_exp", "svd"))
        _check_choice(
            "basis", self.basis, ("auto", "monomial", "legendre", "recurrence")
        )
        if self.pde_terms is not None and self.pde_expr is not None:
            raise ValueError("Specify at most one of pde_terms or pde_expr")
        obl = self.order_by_level
        if obl is not None and obl != "auto":
            if isinstance(obl, dict):
                items: Any = obl.items()
            elif isinstance(obl, Sequence) and not isinstance(obl, (str, bytes)):
                items = enumerate(obl)
            else:
                raise TypeError(
                    "order_by_level must be None, 'auto', dict[int, int], or "
                    f"Sequence[int], got {type(obl).__name__}"
                )
            for k_i, p_v in items:
                if int(p_v) < 2:
                    raise ValueError(
                        f"order_by_level[{k_i}] must be >= 2, got {p_v!r}"
                    )
