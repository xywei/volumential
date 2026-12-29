# SPDX-License-Identifier: MIT
"""Configuration, result dataclasses, and GL transfer helpers for UnifiedBoxCode."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Literal, cast

import numpy as np

from volumential._runtime.native_c_backend import (
    CPUBackend,
    native_c_available,
)
from volumential.fmm.unified_boxcode.proxy_list1 import (
    VALID_LIST1_MODES,
    List1Mode,
)
from volumential.fmm.unified_boxcode.windows import (
    VALID_KERNEL_KINDS,
    VALID_WINDOW_KINDS,
    KernelKind,
    WindowKind,
)


def _require_pyopencl() -> tuple[Any, Any]:
    """Lazily import ``pyopencl`` and ``pyopencl.array`` for OpenCL ops."""
    try:
        import pyopencl as cl_mod
        import pyopencl.array as cla_mod
    except ImportError as exc:
        raise ImportError(
            "Install volumential[gpu] for OpenCL support "
            "(optional dependency 'pyopencl' is not installed)."
        ) from exc
    return cl_mod, cla_mod


BackendChoice = Literal["auto", "opencl", "loopty-c"]
M2LModeChoice = Literal["auto", "monomial_exp", "svd"]
FarFieldP2MMode = Literal["proxy", "recurrence"]


@dataclass(frozen=True)
class UnifiedBoxCodeConfig:
    """Configuration for :class:`UnifiedBoxCodeSolver`.

    Parameters
    ----------
    dim:
        Spatial dimension (``1``, ``2``, or ``3``).
    tol:
        Target relative :math:`L^2` accuracy tolerance in ``(0, 0.1]``
        (matching :class:`~volumential.fmm.taylor_m2l.engine.TaylorM2LConfig`).
    kernel_type:
        Free-space PDE kernel (``"laplace"``, ``"yukawa"``, or ``"helmholtz"``).
    kappa:
        Yukawa screening parameter :math:`\\mu > 0` (when ``kernel_type="yukawa"``).
    helmholtz_k:
        Helmholtz wavenumber :math:`k > 0` (when ``kernel_type="helmholtz"``).
    window_kind:
        Kernel-splitting window family (``"pswf0"``, ``"kb_i0"``,
        ``"kb_smooth"``, ``"kb_es"``, or ``"gaussian"``).
    list1_mode:
        List-1 strategy (``"auto"``, ``"proxy_windowed"``, or ``"direct_p2p"``).
    backend:
        Execution backend (``"auto"``, ``"opencl"``, or ``"loopty-c"``).
        ``"auto"`` prefers ``"loopty-c"`` when a C compiler is available on CPU.
    m2l_mode:
        ``TaylorM2L`` far-field compressor (``"auto"``, ``"monomial_exp"``, or
        ``"svd"``).
    precision:
        ``TaylorM2L`` far-field precision tier (``"auto"``, ``"fp64"``,
        ``"fp32"``, or ``"fp16_mixed"``).
    transform:
        OpenCL schedule transform hint (``"auto"``, ``"cpu"``, or ``"gpu"``).
    r_cut_ratio:
        Optional override for :math:`r_{\\mathrm{cut}} / h`.
    q_ord:
        Optional override for smooth List-1 proxy Chebyshev order.
    q_far:
        Optional override for far-field Gauss--Legendre proxy order.
    level:
        Optional fixed uniform tree refinement level (:math:`2^{\\mathrm{level}}`
        boxes per axis).  If ``None``, chosen automatically from point count and
        ``target_leaf_density``.
    target_leaf_density:
        Target average points per leaf box when ``level is None``.
    sub_div:
        Sub-cell subdivision factor per cutoff radius :math:`r_{\\mathrm{cut}}`.
    exclude_self:
        Whether to exclude the diagonal :math:`j = i` term when sources equal
        targets (standard for point potentials and punctured layer quadrature).
    far_field_p2m_mode:
        Far-field ``P2M`` / ``L2P`` path: ``"proxy"`` (default Chebyshev-to-GL
        box-proxy grid) or ``"recurrence"`` (Wave-14d AVX-512 :math:`O(p^2)`
        scattered-point solid/circular-harmonic ``P2M`` / ``L2P`` directly
        feeding :class:`~volumential.fmm.taylor_m2l.engine.TaylorM2LFarFieldEngine`
        without proxy-grid anterpolation or interpolation).
    """

    dim: int = 3
    tol: float = 1e-6
    kernel_type: KernelKind = "laplace"
    kappa: float = 0.0
    helmholtz_k: float = 0.0
    window_kind: WindowKind = "pswf0"
    list1_mode: List1Mode = "auto"
    backend: BackendChoice = "auto"
    m2l_mode: M2LModeChoice = "auto"
    precision: Literal["auto", "fp64", "fp32", "fp16_mixed"] = "auto"
    transform: str = "auto"
    r_cut_ratio: float | None = None
    q_ord: int | None = None
    q_far: int | None = None
    level: int | None = None
    target_leaf_density: int = 64
    sub_div: int = 2
    exclude_self: bool = True
    far_field_p2m_mode: FarFieldP2MMode = "proxy"

    def __post_init__(self) -> None:
        if self.dim not in (1, 2, 3):
            raise ValueError(f"dim must be in (1, 2, 3), got {self.dim!r}")
        if self.tol <= 0.0 or self.tol > 0.1:
            raise ValueError(f"tol must lie in (0, 0.1], got {self.tol!r}")
        if self.r_cut_ratio is not None and not (0.0 < self.r_cut_ratio <= 1.0):
            raise ValueError(
                f"r_cut_ratio must lie in (0, 1], got {self.r_cut_ratio!r}"
            )
        if not self.exclude_self and self.dim != 1:
            raise ValueError(
                "exclude_self=False is only defined for finite self-kernels "
                "(dim=1); 2D/3D point kernels are singular at r=0"
            )
        if self.kernel_type not in VALID_KERNEL_KINDS:
            raise ValueError(f"Unsupported kernel_type={self.kernel_type!r}")
        if self.window_kind not in VALID_WINDOW_KINDS:
            raise ValueError(f"Unsupported window_kind={self.window_kind!r}")
        if self.list1_mode not in VALID_LIST1_MODES:
            raise ValueError(f"Unsupported list1_mode={self.list1_mode!r}")
        if self.backend not in ("auto", "opencl", "loopty-c"):
            raise ValueError(f"Unsupported backend={self.backend!r}")
        if self.far_field_p2m_mode not in ("proxy", "recurrence"):
            raise ValueError(
                f"Unsupported far_field_p2m_mode={self.far_field_p2m_mode!r}; "
                f"expected 'proxy' or 'recurrence'"
            )
        if self.far_field_p2m_mode == "recurrence" and self.dim not in (2, 3):
            raise ValueError(
                "far_field_p2m_mode='recurrence' requires dim in (2, 3), "
                f"got dim={self.dim}"
            )
        if self.kernel_type == "yukawa" and self.kappa <= 0.0:
            raise ValueError("kappa must be positive for kernel_type='yukawa'")
        if self.kernel_type == "helmholtz" and self.helmholtz_k <= 0.0:
            raise ValueError(
                "helmholtz_k must be positive for kernel_type='helmholtz'"
            )

    @property
    def kernel_param(self) -> float:
        """Return active PDE parameter (``kappa``, ``helmholtz_k``, or ``0.0``)."""
        if self.kernel_type == "yukawa":
            return float(self.kappa)
        if self.kernel_type == "helmholtz":
            return float(self.helmholtz_k)
        return 0.0

    @property
    def effective_backend(self) -> CPUBackend:
        """Resolve ``"auto"`` to ``"loopty-c"`` when available, else ``"opencl"``."""
        if self.backend == "auto":
            return "loopty-c" if native_c_available() else "opencl"
        return cast(CPUBackend, self.backend)


@dataclass(frozen=True)
class UnifiedBoxCodeResult:
    """Result container returned by :class:`UnifiedBoxCodeSolver`.

    Parameters
    ----------
    potential:
        Evaluated potential array matching the input point or node ordering.
    list1_mode_used:
        Resolved List-1 strategy (``"proxy_windowed"`` or ``"direct_p2p"``).
    backend_used:
        Resolved execution backend (``"loopty-c"`` or ``"opencl"``).
    timing_ms:
        Per-stage wall-clock timings in milliseconds.
    metrics:
        Diagnostic metadata (tree level, leaf count, average leaf density,
        proxy orders, cutoff ratio, and Horner polynomial accuracy).
    """

    potential: np.ndarray
    list1_mode_used: Literal["proxy_windowed", "direct_p2p"]
    backend_used: CPUBackend
    timing_ms: dict[str, float]
    metrics: dict[str, Any]


def _cheb_to_gl_transfer_matrix(
    xi_gl_leaf: np.ndarray, dim: int, q_far: int
) -> tuple[np.ndarray, np.ndarray]:
    """Build exact ``(n_q_far, n_q_far)`` transfer matrix matching leaf GL order.

    Returns ``(M_c2g, full_modes)`` where ``M_c2g @ Q_cheb = Q_gl`` maps
    tensor-product Chebyshev moments to Gauss--Legendre proxy charges.
    """
    n_q = len(xi_gl_leaf)
    grids = np.meshgrid(*([np.arange(q_far)] * dim), indexing="ij")
    full_modes = np.stack([g.ravel() for g in grids], axis=-1).astype(np.int32)

    v_axes = []
    for a in range(dim):
        x = xi_gl_leaf[:, a]
        va = np.empty((n_q, q_far), dtype=np.float64)
        va[:, 0] = 1.0
        if q_far > 1:
            va[:, 1] = x
        for k in range(2, q_far):
            va[:, k] = 2.0 * x * va[:, k - 1] - va[:, k - 2]
        v_axes.append(va)

    v_nd = v_axes[0][:, full_modes[:, 0]].copy()
    for a in range(1, dim):
        v_nd *= v_axes[a][:, full_modes[:, a]]
    return np.ascontiguousarray(np.linalg.inv(v_nd).T, dtype=np.float64), full_modes
