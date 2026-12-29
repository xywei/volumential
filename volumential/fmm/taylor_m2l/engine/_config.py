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
from volumential._runtime.precision import (
    PrecisionPolicy,
)
from volumential.fmm.pde_conforming.config import (
    PDEConformingConfig,
)
from volumential.fmm.unequal_lists import (
    check_unequal_lists_route,
)


@dataclass(frozen=True)
class TaylorM2LConfig:
    """Configuration for :class:`TaylorM2LFarFieldEngine`.

    Parameters
    ----------
    tol:
        Target relative far-field accuracy in ``(0, 0.1]`` (default ``1e-9``).
    order:
        Optional explicit Cartesian Taylor expansion order :math:`p`. When
        ``None``, selected automatically via
        :func:`~volumential.fmm.taylor_m2l.operators.select_taylor_m2l_order`.
    m2l_mode:
        6-cone M2L compression mode: ``"auto"`` (uses ``"monomial_exp"`` for
        Laplace, Yukawa, Biharmonic, and low-to-moderate-frequency 2D/3D
        Helmholtz :math:`k b \\le 6`, and ``"svd"`` for high-frequency
        Helmholtz, Stokeslet, Elasticity, and arbitrary symbolic kernels),
        ``"monomial_exp"``, or ``"svd"``.
    precision:
        Precision tier: ``"auto"``, ``"fp64"``, ``"fp32"``, or
        ``"fp16_mixed"`` (per-box rescaled IEEE-754 binary16 E2E storage with
        FP32 accumulation).
    precision_policy:
        Optional :class:`~volumential._runtime.precision.PrecisionPolicy`.
    transform:
        Loopty schedule target: ``"auto"``, ``"cpu"``, or ``"gpu"``.
    use_merge_shift:
        Enable Cheng--Greengard--Rokhlin (1999) parent-level merge-and-shift
        on ``±z`` (2D merge) and ``±y`` (1D merge) cones in ``monomial_exp``
        mode (default ``True``).
    pde_conforming:
        Wave-9d PDE-conforming List 1 acceleration config: ``"auto"``,
        ``bool``,
        :class:`~volumential.fmm.pde_conforming.config.PDEConformingConfig`,
        or ``dict``.
    traversal_mode:
        Wave-9c native traversal strategy: ``"auto"``, ``"implicit_morton"``,
        ``"dual_tree"``, or ``"explicit_csr"``.
    list4_upsampling:
        List-4 source upsampling factor (``None`` uses default ``1.5``).
    kernel_type:
        Kernel family when ``kernel`` is not supplied: ``"laplace"``,
        ``"yukawa"``, ``"helmholtz"``, ``"biharmonic"``, or ``"stokeslet_ij"``.
    kappa:
        Yukawa screening parameter :math:`\\kappa \\ge 0`.
    helmholtz_k:
        Helmholtz wavenumber :math:`k \\ge 0`.
    backend : str
        CPU execution backend: ``"opencl"`` (default) or ``"loopty-c"``
        (compiled Native-C AVX-512 OpenMP kernels running directly on host
        NumPy arrays with zero PyOpenCL / PoCL dispatch overhead).
    use_native_c:
        Convenience boolean selecting ``backend="loopty-c"`` when ``backend``
        is left at its default.
    basis:
        Local/multipole polynomial basis: ``"auto"`` (uses Wave-14d
        :func:`~volumential.fmm.pde_recurrence.symmetry.select_pde_basis` to
        select ``"recurrence"`` for symmetric 2D/3D PDEs up to :math:`p \\le 36`
        in 3D or any :math:`p` in 2D, falling back to ``"legendre"`` for
        non-symmetric PDEs or :math:`p > 36` in 3D), ``"monomial"``,
        ``"legendre"``, or ``"recurrence"``.
    order_by_level:
        Optional per-level adaptive expansion order specification: ``None``
        (uniform ``order`` across all levels), ``"auto"`` (excess-bandwidth
        level-adaptive order :math:`p(L)`), a ``dict[int, int]`` mapping level
        index to order, or a ``Sequence[int]`` of length ``nlevels``.
    pde_terms:
        Optional physical constant-coefficient linear PDE specification
        mapping derivative multi-index ``beta`` to coefficient ``c_beta``
        (requires ``basis="legendre"`` or ``basis="auto"`` and pairs
        automatically with 2-shell collocation / SVD M2L).
    pde_expr:
        Optional symbolic constant-coefficient PDE expression (SymPy, Pymbolic,
        or :mod:`sumpy` kernel) parsed via
        :func:`~volumential.fmm.taylor_m2l.legendre_basis.parse_symbolic_pde`.
    pde_diff_vars:
        Optional sequence of differentiation variables ``(dx, dy, ...)`` for
        *pde_expr*.
    pde_params:
        Optional mapping of symbolic parameter substitutions for *pde_expr*.
    m2m_mode:
        M2M / L2L translation algorithm: ``"auto"`` (selects :math:`O(p^3)`
        ``"rotate_shift_rotate"`` in 3D ``basis="legendre"`` at high order
        :math:`p \\ge p^*` and :math:`O(p^4)` 8x Walsh--Hadamard ``"dense_wh"``
        at lower orders), ``"dense_wh"``, or ``"rotate_shift_rotate"``.
    unequal_lists:
        How List 3 and List 4 apply their matrices: ``"symmetric"`` (one matrix
        per symmetry class of box positions, see
        :mod:`volumential.fmm.unequal_lists`), ``"stored"`` (one matrix per box
        position), or ``"auto"`` (``"symmetric"`` with ``backend="loopty-c"``,
        else ``"stored"``). ``"planewave"`` raises: it is a route of
        :mod:`volumential.fmm.exp_m2l`.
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
        if self.backend == "loopty-c" or self.use_native_c:
            return "loopty-c"
        return "opencl"

    def __post_init__(self) -> None:
        """Validate configuration fields."""
        tol_f = float(self.tol)
        if not math.isfinite(tol_f) or tol_f <= 0.0 or tol_f > 0.1:
            raise ValueError(f"tol must lie in (0, 0.1], got {self.tol!r}")
        if self.order is not None and int(self.order) < 2:
            raise ValueError(f"order must be >= 2, got {self.order!r}")
        if self.m2l_mode not in ("auto", "monomial_exp", "svd"):
            raise ValueError(
                f"unknown m2l_mode={self.m2l_mode!r}; expected 'auto', "
                f"'monomial_exp', or 'svd'"
            )
        if self.transform not in ("auto", "cpu", "gpu"):
            raise ValueError(
                f"unknown transform={self.transform!r}; expected 'auto', "
                f"'cpu', or 'gpu'"
            )
        if self.basis not in ("auto", "monomial", "legendre", "recurrence"):
            raise ValueError(
                f"unknown basis={self.basis!r}; expected 'auto', 'monomial', "
                f"'legendre', or 'recurrence'"
            )
        if self.m2m_mode not in ("auto", "dense_wh", "rotate_shift_rotate"):
            raise ValueError(
                f"unknown m2m_mode={self.m2m_mode!r}; expected 'auto', "
                f"'dense_wh', or 'rotate_shift_rotate'"
            )
        check_unequal_lists_route(self.unequal_lists)
        if self.pde_terms is not None and self.pde_expr is not None:
            raise ValueError("Specify at most one of pde_terms or pde_expr")
        if self.order_by_level is not None and self.order_by_level != "auto":
            if isinstance(self.order_by_level, dict):
                for lv_k, p_v in self.order_by_level.items():
                    if int(p_v) < 2:
                        raise ValueError(
                            f"order_by_level[{lv_k}] must be >= 2, got {p_v!r}"
                        )
            elif isinstance(self.order_by_level, Sequence) and not isinstance(
                self.order_by_level, (str, bytes)
            ):
                for idx_k, p_v in enumerate(self.order_by_level):
                    if int(p_v) < 2:
                        raise ValueError(
                            f"order_by_level[{idx_k}] must be >= 2, got {p_v!r}"
                        )
            else:
                raise TypeError(
                    "order_by_level must be None, 'auto', dict[int, int], or "
                    f"Sequence[int], got {type(self.order_by_level).__name__}"
                )
        if not isinstance(self.use_native_c, bool):
            raise TypeError(
                "use_native_c must be a bool, "
                f"got {type(self.use_native_c).__name__}"
            )
        resolved = normalize_cpu_backend(
            None
            if (self.use_native_c and self.backend == "opencl")
            else self.backend,
            use_native_c=self.use_native_c,
        )
        object.__setattr__(self, "backend", resolved)
        if resolved == "loopty-c" and not native_c_available():
            raise NativeCUnavailableError(
                "TaylorM2LConfig(backend='loopty-c') requires a working C99 "
                "compiler; install gcc/clang or use backend='opencl'."
            )
