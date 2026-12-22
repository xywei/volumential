# SPDX-License-Identifier: MIT
"""Configuration and PDE kernel parsing for PDE-conforming leaf acceleration."""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Any, Literal

import numpy as np

from volumential._runtime.precision import (
    VALID_PRECISION_MODES,
    PrecisionPolicy,
)

#: Valid traversal modes accepted by :class:`PDEConformingConfig`.
_VALID_TRAVERSAL_MODES: frozenset[str] = frozenset(
    {"boxtree", "auto", "implicit_morton", "dual_tree", "explicit_csr"}
)


def _validate_nonneg_int(val: Any, name: str, *, allow_none: bool = False) -> None:
    if allow_none and val is None:
        return
    if isinstance(val, bool) or not isinstance(val, (int, np.integer)):
        kind = "an int or None" if allow_none else "a non-negative int"
        raise TypeError(f"{name} must be {kind}, got {type(val).__name__}")
    if int(val) < 0:
        raise ValueError(f"{name} must be non-negative, got {val!r}")


def _validate_float_range(
    val: Any,
    name: str,
    *,
    allow_none: bool = False,
    upper: float | None = None,
    upper_inclusive: bool = False,
) -> None:
    if allow_none and val is None:
        return
    if isinstance(val, (bool, np.bool_)) or not isinstance(val, (int, float, np.integer, np.floating)):
        raise TypeError(f"{name} must be a float, got {type(val).__name__}")
    f = float(val)
    too_high = upper is not None and (f > upper if upper_inclusive else f >= upper)
    if not math.isfinite(f) or f <= 0.0 or too_high:
        raise ValueError(f"{name} out of valid range, got {val!r}")


@dataclass(frozen=True)
class PDEConformingConfig:
    """Configuration for PDE-conforming volume-FMM leaf-stage acceleration.

    :arg enabled: Master toggle for PDE-conforming leaf acceleration.
    :arg source_truncation: Chebyshev modal truncation on source boxes:
        ``"max"`` (full :math:`q^d` tensor box), ``"euclidean"`` (spherical
        ``sum(m_i^2) <= (q-1)^2``), or ``"total"`` (simplex ``sum(m_i) <= q-1``).
    :arg harm_deg: Degree :math:`p` of the undifferentiated
        ``LinearPDEConformingVolumeTaylorLocalExpansion`` target space
        :math:`\\mathcal{H}_p`. ``None`` selects the tested default.
    :arg strip_muted: Strip exact zero-boundary muted bubbles before List 1.
    :arg fuse_l2p: Fuse L2P into the same :math:`\\mathcal{H}_p` vector as List 1.
    :arg truncate_l2p: Drop local-expansion modes outside :math:`\\mathcal{H}_p`.
    :arg reuse_encoded_src: Reuse P2M Chebyshev source modes in List 1.
    :arg verify_reuse_encoded_src: Verify cached source modes match List 1 input.
    :arg fallback_on_unsupported: Fall back to standard path if unsupported.
    :arg transform: Loopty schedule target: ``"auto"``, ``"cpu"``, or ``"gpu"``.
    :arg list1_stream_threshold_bytes: Host-stream List 1 tables above this size.
    :arg list1_svd_tol: Relative truncation tolerance for Wave-8a orbit SVD, or ``None``.
    :arg list1_svd_rank_ratio: Max low-rank-to-dense ratio to accept SVD compression.
    :arg precision: Leaf precision policy (``"fp64"``, ``"fp32"``, ``"fp16"``,
        ``"fp16_mixed"``, ``"mixed"``, ``"auto"``).
    :arg precision_tol: Target accuracy tolerance for ``precision="auto"``.
    :arg precision_policy: Optional :class:`~volumential._runtime.precision.PrecisionPolicy`
        overriding auto thresholds and dynamic-range fallback bounds.
    :arg return_work_dtype: Keep outputs in narrow work dtype for ``fp32``/``fp16``.
    :arg list1_stream_gemm_threshold_bytes: L2 cache threshold for streamed GEMM path.
    :arg traversal_mode: Traversal strategy for List 1 setup: ``"boxtree"``
        (default, backwards-compatible), ``"auto"``, ``"implicit_morton"``,
        ``"dual_tree"``, or ``"explicit_csr"``.
    :arg orbit_resident_tables: Keep only compact canonical :math:`B_d` (or
        :math:`\\mathbb{Z}_2^d`) orbit tables resident on device instead of
        expanding all interaction cases (up to 139 in 3D). ``"auto"`` enables
        orbit-resident tables automatically in 3D when adaptive/multi-level
        trees exceed 27 unique cases; ``True`` forces orbit-resident tables in
        2D and 3D; ``False`` always expands per-case tables.
    """

    enabled: bool = True
    source_truncation: str = "max"
    harm_deg: int | None = None
    strip_muted: bool = True
    fuse_l2p: bool = True
    truncate_l2p: bool = False
    reuse_encoded_src: bool = True
    verify_reuse_encoded_src: bool = True
    fallback_on_unsupported: bool = True
    transform: str = "auto"
    list1_stream_threshold_bytes: int = 128 * 1024 * 1024
    list1_svd_tol: float | None = 1e-12
    list1_svd_rank_ratio: float = 0.65
    precision: str = "fp64"
    precision_tol: float | None = None
    precision_policy: PrecisionPolicy | None = None
    return_work_dtype: bool = False
    list1_stream_gemm_threshold_bytes: int = 16 * 1024 * 1024
    traversal_mode: Literal[
        "boxtree", "auto", "implicit_morton", "dual_tree", "explicit_csr"
    ] = "boxtree"
    orbit_resident_tables: bool | Literal["auto"] = "auto"

    def __post_init__(self) -> None:
        """Validate configuration fields."""
        if self.source_truncation not in ("max", "euclidean", "total"):
            raise ValueError(
                f"unknown source_truncation={self.source_truncation!r}; expected 'max', 'euclidean', or 'total'"
            )
        if self.transform not in ("auto", "cpu", "gpu"):
            raise ValueError(f"unknown transform={self.transform!r}; expected 'auto', 'cpu', or 'gpu'")
        _validate_nonneg_int(self.harm_deg, "harm_deg", allow_none=True)
        _validate_nonneg_int(self.list1_stream_threshold_bytes, "list1_stream_threshold_bytes")
        _validate_float_range(self.list1_svd_tol, "list1_svd_tol", allow_none=True, upper=1.0)
        _validate_float_range(self.list1_svd_rank_ratio, "list1_svd_rank_ratio", upper=1.0, upper_inclusive=True)
        if not isinstance(self.precision, str) or self.precision not in VALID_PRECISION_MODES:
            raise ValueError(
                f"unknown precision={self.precision!r}; expected one of {sorted(VALID_PRECISION_MODES)}"
            )
        _validate_float_range(self.precision_tol, "precision_tol", allow_none=True)
        if self.precision_policy is not None and not isinstance(
            self.precision_policy, PrecisionPolicy
        ):
            raise TypeError(
                f"precision_policy must be a PrecisionPolicy or None, "
                f"got {type(self.precision_policy).__name__}"
            )
        if not isinstance(self.return_work_dtype, bool):
            raise TypeError(f"return_work_dtype must be a bool, got {type(self.return_work_dtype).__name__}")
        _validate_nonneg_int(self.list1_stream_gemm_threshold_bytes, "list1_stream_gemm_threshold_bytes")
        if (
            not isinstance(self.traversal_mode, str)
            or self.traversal_mode not in _VALID_TRAVERSAL_MODES
        ):
            raise ValueError(
                f"unknown traversal_mode={self.traversal_mode!r}; expected one of "
                f"{sorted(_VALID_TRAVERSAL_MODES)}"
            )
        if (
            not isinstance(self.orbit_resident_tables, bool)
            and self.orbit_resident_tables != "auto"
        ):
            raise ValueError(
                f"orbit_resident_tables must be a bool or 'auto', got {self.orbit_resident_tables!r}"
            )


def normalize_pde_conforming_config(
    value: bool | str | PDEConformingConfig | dict[str, Any] | None,
) -> PDEConformingConfig | None:
    """Coerce ``bool | "auto" | PDEConformingConfig | dict | None`` to a config or ``None``."""
    if value is None or value is False:
        return None
    if value is True or value == "auto":
        return PDEConformingConfig()
    if isinstance(value, PDEConformingConfig):
        return value if value.enabled else None
    if isinstance(value, dict):
        cfg = PDEConformingConfig(**value)
        return cfg if cfg.enabled else None
    if isinstance(value, str):
        raise ValueError(
            f"unknown pde_conforming={value!r}; expected 'auto', bool, PDEConformingConfig, dict, or None"
        )
    raise TypeError(
        f"pde_conforming must be 'auto', a bool, PDEConformingConfig, dict, or None; got {type(value).__name__}"
    )


@dataclass(frozen=True)
class _ParsedPDEKernel:
    """Unwrapped axis-derivative descriptor for a supported PDE kernel."""

    kernel: Any
    base_kernel: Any
    pde_kind: str
    pde_order: int
    base_power: int
    dim: int
    sigma: float | complex
    param_names: tuple[str, ...]
    tensor_comps: tuple[int, ...]
    mu: float | complex | None
    nu: float | complex | None
    tgt_axes: tuple[int, ...]
    src_axes: tuple[int, ...]
    total_deriv_alpha: tuple[int, ...]
    deriv_sign: float

    @property
    def param_name(self) -> str | None:
        """Primary scalar PDE parameter name, if any."""
        return self.param_names[0] if self.param_names else None

    @property
    def tgt_deriv_order(self) -> int:
        """Number of target axis derivatives applied to the base kernel."""
        return len(self.tgt_axes)

    @property
    def src_deriv_order(self) -> int:
        """Number of source axis derivatives applied to the base kernel."""
        return len(self.src_axes)

    @property
    def total_deriv_order(self) -> int:
        """Total number of target plus source axis derivatives."""
        return len(self.tgt_axes) + len(self.src_axes)

    @property
    def base_parity_flip(self) -> int:
        """Axis parity flip bitmask induced by tensor kernel components."""
        mask = 0
        for comp in self.tensor_comps:
            mask ^= 1 << comp
        return mask

    @property
    def tgt_parity_flip(self) -> int:
        """Axis parity flip bitmask induced by target axis derivatives."""
        mask = 0
        for ax in self.tgt_axes:
            mask ^= 1 << ax
        return mask

    @property
    def total_parity_flip(self) -> int:
        """Axis parity flip bitmask induced by all axis derivatives."""
        mask = 0
        for ax, deg in enumerate(self.total_deriv_alpha):
            if deg & 1:
                mask ^= 1 << ax
        return mask

    @property
    def up_parity_flip(self) -> int:
        """Combined parity flip bitmask for local particular solution columns."""
        return self.base_parity_flip ^ self.total_parity_flip


def _as_scalar_param(val: Any) -> float | complex | None:
    """Convert a scalar kernel parameter to ``float | complex``, else ``None``."""
    if isinstance(val, (bool, np.bool_)):
        return None
    if isinstance(val, (int, float, np.integer, np.floating)):
        v = float(val)
        return v if math.isfinite(v) else None
    if isinstance(val, (complex, np.complexfloating)):
        c = complex(val)
        if not (math.isfinite(c.real) and math.isfinite(c.imag)):
            return None
        return float(c.real) if c.imag == 0.0 else c
    if isinstance(val, np.ndarray) and val.ndim == 0:
        return _as_scalar_param(val.item())
    return None


def _get_param(
    kkw: dict[str, Any], name: str, *, real_only: bool = False, forbidden: float | None = None
) -> float | complex | None:
    if name not in kkw:
        return None
    val = _as_scalar_param(kkw[name])
    if val is None or (real_only and isinstance(val, complex)):
        return None
    if forbidden is not None and val == forbidden:
        return None
    return val


def _parse_pde_kernel(
    knl: Any, kernel_extra_kwargs: dict[str, Any]
) -> _ParsedPDEKernel | None:
    """Parse *knl* as an axis-derivative wrapper around a supported Sumpy PDE kernel."""
    from sumpy.kernel import (
        AxisSourceDerivative,
        AxisTargetDerivative,
        BiharmonicKernel,
        BrinkmanletKernel,
        ElasticityKernel,
        HelmholtzKernel,
        LaplaceKernel,
        StokesletKernel,
        StressletKernel,
        YukawaKernel,
    )

    tgt_axes: list[int] = []
    src_axes: list[int] = []
    cur = knl
    while isinstance(cur, (AxisTargetDerivative, AxisSourceDerivative)):
        (tgt_axes if isinstance(cur, AxisTargetDerivative) else src_axes).append(int(cur.axis))
        cur = cur.inner_kernel

    dim = int(getattr(cur, "dim", 0))
    if dim not in (2, 3):
        return None

    sigma: float | complex = 0.0
    param_names: tuple[str, ...] = ()
    tensor_comps: tuple[int, ...] = ()
    mu_val: float | complex | None = None
    nu_val: float | complex | None = None
    cls = type(cur)

    if cls is LaplaceKernel:
        pde_kind, pde_order, base_power = "laplace", 2, 2
    elif cls is HelmholtzKernel:
        k_name = str(cur.helmholtz_k_name)
        k_val = _get_param(kernel_extra_kwargs, k_name)
        if k_val is None:
            return None
        pde_kind, pde_order, base_power, sigma, param_names = "helmholtz", 2, 2, -(k_val * k_val), (k_name,)
    elif cls is YukawaKernel:
        lam_name = str(cur.yukawa_lambda_name)
        lam_val = _get_param(kernel_extra_kwargs, lam_name)
        if lam_val is None:
            return None
        pde_kind, pde_order, base_power, sigma, param_names = "yukawa", 2, 2, lam_val * lam_val, (lam_name,)
    elif cls is BiharmonicKernel:
        pde_kind, pde_order, base_power = "biharmonic", 4, 4
    elif cls is StokesletKernel:
        mu_name = str(cur.viscosity_mu_name)
        mu_val = _get_param(kernel_extra_kwargs, mu_name, real_only=True, forbidden=0.0)
        if mu_val is None:
            return None
        pde_kind, pde_order, base_power, param_names = "stokeslet", 4, 2, (mu_name,)
        tensor_comps = (int(cur.icomp), int(cur.jcomp))
    elif cls is ElasticityKernel:
        mu_name, nu_name = str(cur.viscosity_mu_name), str(cur.poisson_ratio_name)
        mu_val = _get_param(kernel_extra_kwargs, mu_name, real_only=True, forbidden=0.0)
        nu_val = _get_param(kernel_extra_kwargs, nu_name, real_only=True, forbidden=1.0)
        if mu_val is None or nu_val is None:
            return None
        pde_kind, pde_order, base_power, param_names = "elasticity", 4, 2, (mu_name, nu_name)
        tensor_comps = (int(cur.icomp), int(cur.jcomp))
    elif cls is StressletKernel:
        mu_name = str(cur.viscosity_mu_name)
        if mu_name in kernel_extra_kwargs:
            mu_val = _get_param(kernel_extra_kwargs, mu_name, real_only=True)
            if mu_val is None:
                return None
            param_names = (mu_name,)
        elif any(getattr(a, "name", None) == mu_name for a in cur.get_args()):
            return None
        pde_kind, pde_order, base_power = "stresslet", 4, 1
        tensor_comps = (int(cur.icomp), int(cur.jcomp), int(cur.kcomp))
    elif cls is BrinkmanletKernel:
        mu_name, k_name = str(cur.viscosity_mu_name), str(cur.darcy_impermeability_name)
        mu_val = _get_param(kernel_extra_kwargs, mu_name, real_only=True, forbidden=0.0)
        k_val = _get_param(kernel_extra_kwargs, k_name, real_only=True, forbidden=0.0)
        if mu_val is None or k_val is None:
            return None
        pde_kind, pde_order, base_power, sigma, param_names = "brinkmanlet", 4, 2, k_val * k_val, (mu_name, k_name)
        tensor_comps = (int(cur.icomp), int(cur.jcomp))
    else:
        return None

    if any(c < 0 or c >= dim for c in tensor_comps):
        return None

    # The square of a purely imaginary parameter is real; the bases then work in
    # real arithmetic.
    if isinstance(sigma, complex) and sigma.imag == 0.0:
        sigma = sigma.real

    alpha = [0] * dim
    for ax in (*tgt_axes, *src_axes):
        alpha[ax] += 1

    return _ParsedPDEKernel(
        kernel=knl,
        base_kernel=cur,
        pde_kind=pde_kind,
        pde_order=pde_order,
        base_power=base_power,
        dim=dim,
        sigma=sigma,
        param_names=param_names,
        tensor_comps=tensor_comps,
        mu=mu_val,
        nu=nu_val,
        tgt_axes=tuple(tgt_axes),
        src_axes=tuple(src_axes),
        total_deriv_alpha=tuple(alpha),
        deriv_sign=(-1.0) ** len(src_axes),
    )


__all__ = [
    "PDEConformingConfig",
    "normalize_pde_conforming_config",
]
